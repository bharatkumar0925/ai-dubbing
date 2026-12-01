"""
Multi-language AI dubbing:
  separate vocals/music -> diarize + word-level transcription (on clean vocals)
  -> smart chunking at pauses/sentences/speaker changes -> snap to real speech
  -> LLM translation (Ollama, translation.py) -> gender-aware Kokoro TTS
  -> anchored, silence-aware timing + loudness matching -> mix.

Extra installs:
    pip install requests librosa "misaki[ja]"
    (Hindi/Japanese TTS also need espeak-ng installed on Windows for Kokoro's fallback G2P)
Translation needs a running Ollama server with the model pulled:
    ollama pull gemma4:e4b
"""
import gc
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

try:
    from faster_whisper import BatchedInferencePipeline  # faster-whisper >= 1.1
except ImportError:
    BatchedInferencePipeline = None

# Adjust import to your installed Kokoro package (`KPipeline` from `kokoro` or `KokoroPipeline` from `pykokoro`)
from kokoro import KPipeline

from translation import translate_texts  # LLM translation via Ollama (translation.py)

try:
    from hf_token import token as _get_token
    _FILE_TOKEN = _get_token()
except Exception:
    _FILE_TOKEN = ""

# ==============================================================================
# EASY CONFIG
# ==============================================================================
INPUT_PATH = r"C:\Users\BHARAT\Desktop\podcast.mp4"
OUTPUT_PATH = r"C:\Users\BHARAT\Desktop\output.mp4"
START_SEC: Optional[float] = 0
END_SEC: Optional[float] = 20                 # None = till end
AUDIO_STREAM = 0

HF_TOKEN = os.environ.get("HF_TOKEN") or _FILE_TOKEN

# --- Language -----------------------------------------------------------------
TARGET_LANG = "hi"                            # dub language: "en", "en-gb", "hi", "ja"
SOURCE_LANG: Optional[str] = None             # None = auto-detect
# Whisper always TRANSCRIBES in the original language (that is what gives accurate word timings);
# the LLM does the translation for every target language, English included.
OLLAMA_MODEL = "gemma4:e4b"
OLLAMA_URL = "http://localhost:11434"
LLM_TEMPERATURE = 0.4                         # lower = more consistent translations

# --- Voices -------------------------------------------------------------------
# Per language: 2 female (main, side) + 2 male (main, side). Japanese Kokoro only ships one male voice.
LANGS: Dict[str, dict] = {
    "en":    {"kokoro": "a", "voices": {"female": ["af_heart", "af_bella"],   "male": ["am_adam", "am_michael"]}},
    "en-gb": {"kokoro": "b", "voices": {"female": ["bf_emma", "bf_isabella"], "male": ["bm_george", "bm_lewis"]}},
    "hi":    {"kokoro": "h", "voices": {"female": ["hf_alpha", "hf_beta"],    "male": ["hm_omega", "hm_psi"]}},
    "ja":    {"kokoro": "j", "voices": {"female": ["jf_alpha", "jf_nezumi"],  "male": ["jm_kumo", "jm_kumo"]}},
}
SPEAKER_GENDER: Dict[str, str] = {}           # manual override, e.g. {"SPEAKER_01": "male"}
SPEAKER_VOICES: Dict[str, str] = {}           # manual override, e.g. {"SPEAKER_00": "af_bella"}
GENDER_F0_SPLIT = 165.0                       # median pitch (Hz): above = female, below = male
GENDER_SAMPLE_SEC = 40

# --- Diarization / ASR ---------------------------------------------------------
NUM_SPEAKERS: Optional[int] = None            # set if known (e.g. 2) for better diarization
MAX_SPEAKERS: Optional[int] = None
WHISPER_MODEL = "large-v3"
WHISPER_BATCH = 4                             # lower if you hit OOM
USE_VOCALS_FOR_ASR = True                     # diarize/transcribe the isolated vocals (no music hallucinations)

# --- Smart chunking (word timestamps -> dubbing lines) ------------------------------
# Small lines keep the dub locked to the original. Long blobs drift: everything inside them shifts.
PAUSE_SPLIT = 0.40                            # a silence this long between words starts a new line
MIN_CHUNK_SEC = 1.2                           # don't end a line at a sentence end before this length
MAX_CHUNK_SEC = 6.0                           # lines longer than this are split at commas / small pauses
MERGE_SHORT_SEC = 0.8                         # lines shorter than this are merged into a neighbour (same speaker)

# --- Real speech boundaries (from the vocals stem) ----------------------------------
REFINE_TIMESTAMPS = True                      # snap each line to where speech really starts/ends
VOCAL_THRESH_DB = 32                          # "speech" = within this many dB of the loud vocal level
MIN_SPEECH_SEC = 0.25                         # lines with less real speech than this are dropped
REFINE_PAD = 0.25                             # how far outside the word timestamps to look for speech

# --- Timing --------------------------------------------------------------------
# A line ALWAYS starts within [original_start - MAX_LEAD, original_start], so the dub can never drift.
# Order of preference when a translated line is longer than its slot:
#   1) start a bit earlier  2) end a bit later (use silences)  3) speak faster, only the remainder
#   4) tiny pitch-preserving stretch   5) trim (last resort)
BASE_SPEED_MAX = 1.12                         # if translations are generally longer, speed ALL lines up evenly
MAX_SPEEDUP = 1.30                            # absolute cap on speaking speed for any single line
MAX_STRETCH = 1.15                            # extra pitch-preserving stretch if still too long
MIN_SPEED = 0.90                              # lines much shorter than their slot are slowed slightly (fewer odd gaps)
MAX_LEAD = 0.6                                # max seconds a line may start before the original
MAX_TAIL = 1.2                                # max seconds a line may run past the original end
TAIL_SHARE = 0.6                              # share of the gap to the NEXT line a line may consume
MIN_GAP = 0.05                                # keep at least this much before the next line

# --- Loudness / mix ---------------------------------------------------------------
MATCH_ORIGINAL_LEVEL = True                   # dub speech level follows the original speakers' level
VOICE_OFFSET_DB = 0.0                         # +/- dB on top of the matched level
DEFAULT_VOICE_DBFS = -21.0                    # speech level used when the original level can't be measured
LEVEL_FOLLOW = 0                            # 0 = same level for every line, 1 = follow original line by line
BG_VOLUME = 1.0                               # music/SFX bed keeps its original level
VOICE_GAIN = 1.0
DUCK = True                                   # gently lower music/SFX while someone is speaking
DUCK_RATIO = 3.0

# --- Speed ---------------------------------------------------------------------
SEP_OVERLAP = 2                               # Roformer overlap (default 8). Lower = much faster
SEP_BATCH = 2
USE_CACHE = True

WORK_DIR = Path("dub_temp")
SR = 24000                                    # Kokoro output rate
# ==============================================================================

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
CACHE_FILE = WORK_DIR / "cache.json"
CACHE_VERSION = "v4"


@dataclass
class SegmentItem:
    start: float
    end: float
    speaker: str
    text: str


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: str


# ------------------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------------------
def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_ffmpeg(args: List[str]) -> None:
    r = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr}")


def load_waveform_dict(wav_path: Path) -> dict:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(data.T).contiguous(), "sample_rate": int(sr)}


def make_key(*parts) -> str:
    return hashlib.md5(json.dumps(parts, default=str, sort_keys=True).encode()).hexdigest()


def load_cache() -> dict:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_cache(cache: dict) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")


def base_lang(code: str) -> str:
    return code.split("-")[0].lower()


def speech_level_db(x: np.ndarray, sr: int) -> Optional[float]:
    """RMS level (dBFS) of the *speech* part of a signal, ignoring pauses."""
    n = int(0.02 * sr)
    if n < 1 or len(x) < n:
        return None
    f = x[: len(x) // n * n].reshape(-1, n)
    e = np.sqrt((f ** 2).mean(axis=1) + 1e-12)
    edb = 20.0 * np.log10(e + 1e-9)
    act = e[edb > edb.max() - 25.0]
    if act.size == 0:
        return None
    return float(20.0 * np.log10(np.sqrt((act ** 2).mean()) + 1e-9))


# ------------------------------------------------------------------------------
# Clip cutting
# ------------------------------------------------------------------------------
def _time_args(start_sec: Optional[float], end_sec: Optional[float]) -> Tuple[List[str], List[str]]:
    # -ss BEFORE -i (fast seek); -t (duration) because -to is ambiguous together with -ss.
    pre: List[str] = []
    post: List[str] = []
    if start_sec is not None and start_sec > 0:
        pre += ["-ss", str(start_sec)]
    if end_sec is not None:
        post += ["-t", str(end_sec - (start_sec or 0))]
    return pre, post


def cut_video(input_path: Path, clip_video: Path, start_sec, end_sec) -> None:
    pre, post = _time_args(start_sec, end_sec)
    run_ffmpeg([
        *pre, "-i", str(input_path), *post,
        "-map", "0:v:0", "-an",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        str(clip_video),
    ])


def cut_audio(input_path: Path, clip_src_wav: Path, wav_16k: Path, start_sec, end_sec) -> float:
    pre, post = _time_args(start_sec, end_sec)
    run_ffmpeg([
        *pre, "-i", str(input_path), *post,
        "-map", f"0:a:{AUDIO_STREAM}", "-vn",
        "-ac", "2", "-ar", "44100", "-f", "wav", str(clip_src_wav),
    ])
    run_ffmpeg(["-i", str(clip_src_wav), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_16k)])
    return float(sf.info(str(wav_16k)).duration)


# ------------------------------------------------------------------------------
# Music / SFX / vocals separation
# ------------------------------------------------------------------------------
def separate_stems(clip_src_wav: Path, bg_wav: Path, vocals_16k: Path, duration: float) -> bool:
    """
    Writes the instrumental bed (48k stereo) and the isolated vocals (16k mono).
    Returns True if vocals are available. On failure the bed is SILENCE (never the original voices).
    """
    stem_dir = WORK_DIR / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)

    try:
        from audio_separator.separator import Separator  # type: ignore

        try:
            sep = Separator(
                output_dir=str(stem_dir),
                mdxc_params={
                    "segment_size": 256, "override_model_segment_size": False,
                    "batch_size": SEP_BATCH, "overlap": SEP_OVERLAP, "pitch_shift": 0,
                },
            )
        except TypeError:
            sep = Separator(output_dir=str(stem_dir))
        sep.load_model()
        outputs = sep.separate(str(clip_src_wav))
        del sep
        free_gpu()

        def resolve(f: str) -> Path:
            p = Path(f)
            for cand in (p, stem_dir / p, stem_dir / p.name):
                if cand.exists():
                    return cand
            return p

        def pick(pred) -> Optional[Path]:
            for f in outputs:
                if pred(str(f).lower()):
                    p = resolve(f)
                    if p.exists():
                        return p
            return None

        instrumental = pick(lambda s: "instrumental" in s or "no_vocals" in s)
        vocals = pick(lambda s: "vocals" in s and "no_vocals" not in s and "instrumental" not in s)

        if instrumental is None:
            print("[warn] Instrumental stem not found; using silent background.")
        else:
            run_ffmpeg(["-i", str(instrumental), "-ac", "2", "-ar", "48000", "-f", "wav", str(bg_wav)])

        has_vocals = False
        if vocals is not None:
            run_ffmpeg(["-i", str(vocals), "-ac", "1", "-ar", "16000", "-f", "wav", str(vocals_16k)])
            has_vocals = True
        else:
            print("[warn] Vocals stem not found; using the original audio for ASR/timing.")

        if instrumental is not None:
            return has_vocals
    except Exception as e:
        print(f"[warn] Stem separation failed ({e}); using silent background.")

    sf.write(str(bg_wav), np.zeros((int(duration * 48000), 2), dtype=np.float32), 48000)
    return False


# ------------------------------------------------------------------------------
# Real speech activity (from the vocals stem)
# ------------------------------------------------------------------------------
def _clean_mask(mask: np.ndarray, min_gap: int, min_on: int) -> np.ndarray:
    """Fill short silent gaps inside speech, then drop tiny blips."""
    m = mask.copy()
    n = len(m)
    i = 0
    while i < n:
        j = i
        while j < n and m[j] == m[i]:
            j += 1
        if (not m[i]) and (j - i) < min_gap and i > 0 and j < n:
            m[i:j] = True
        i = j
    i = 0
    while i < n:
        j = i
        while j < n and m[j] == m[i]:
            j += 1
        if m[i] and (j - i) < min_on:
            m[i:j] = False
        i = j
    return m


def vocal_activity(wav: Path, hop_sec: float = 0.01) -> Tuple[np.ndarray, float]:
    """Boolean per-10ms 'is someone really speaking' mask computed from the isolated vocals."""
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = max(1, int(sr * hop_sec))
    n = len(y) // hop
    if n == 0:
        return np.zeros(0, dtype=bool), hop_sec
    frames = y[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    ref = float(np.percentile(db, 95))
    if ref < -55:  # essentially silent: no speech at all
        return np.zeros(n, dtype=bool), hop_sec
    active = db > max(ref - VOCAL_THRESH_DB, -60.0)
    return _clean_mask(active, min_gap=int(0.2 / hop_sec), min_on=int(0.1 / hop_sec)), hop_sec


def refine_with_activity(items: List[SegmentItem], active: np.ndarray, hop: float) -> List[SegmentItem]:
    """
    Snap every line to where speech actually starts/ends, and drop lines with no real speech
    (Whisper loves to hallucinate text over intro/outro music and silence).
    """
    n = len(active)
    out: List[SegmentItem] = []
    prev_end = 0.0
    for it in items:
        a = max(0, int((it.start - REFINE_PAD) / hop))
        b = min(n, int((it.end + REFINE_PAD) / hop) + 1)
        idx = np.flatnonzero(active[a:b])
        if idx.size == 0 or idx.size * hop < MIN_SPEECH_SEC:
            print(f"[drop] no real speech at {it.start:.1f}-{it.end:.1f}s: {it.text[:50]!r}")
            continue
        start = max(prev_end, (a + idx[0]) * hop - 0.03, 0.0)
        end = (a + idx[-1] + 1) * hop + 0.05
        if end - start < MIN_SPEECH_SEC:
            continue
        out.append(SegmentItem(start, end, it.speaker, it.text))
        prev_end = end
    return out


# ------------------------------------------------------------------------------
# Smart chunking: words -> dubbing lines
# ------------------------------------------------------------------------------
_SENT_END = tuple(".?!।॥。！？…")
_SOFT_END = tuple(",;:、，；：—–")
_CLOSERS = "\"'”’)]}»"


def _tail(t: str) -> str:
    return t.rstrip().rstrip(_CLOSERS)


def ends_sentence(t: str) -> bool:
    return _tail(t).endswith(_SENT_END)


def ends_clause(t: str) -> bool:
    return _tail(t).endswith(_SOFT_END)


def words_from_segments(raw_segs, turns: List[Tuple[float, float, str]]) -> List[Word]:
    words: List[Word] = []
    for seg in raw_segs:
        ws = getattr(seg, "words", None)
        if ws:
            for w in ws:
                words.append(Word(float(w.start), float(w.end), w.word, ""))
        else:  # no word timings: spread the segment's words over its duration
            toks = seg.text.split()
            if not toks:
                continue
            tot = sum(len(t) for t in toks)
            t0 = float(seg.start)
            span = float(seg.end) - t0
            for t in toks:
                d = span * len(t) / tot
                words.append(Word(t0, t0 + d, " " + t, ""))
                t0 += d

    # speaker per word (max overlap with a diarization turn, else nearest turn)
    last = "SPEAKER_00"
    for w in words:
        best, best_ov = None, 0.0
        for s0, s1, spk in turns:
            ov = max(0.0, min(w.end, s1) - max(w.start, s0))
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None and turns:
            mid = (w.start + w.end) / 2
            best = min(turns, key=lambda t: 0.0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])))[2]
        w.speaker = best or last
        last = w.speaker
    # remove single-word speaker flicker (A A B A A -> A A A A A)
    for i in range(1, len(words) - 1):
        if words[i - 1].speaker == words[i + 1].speaker != words[i].speaker:
            words[i].speaker = words[i - 1].speaker
    return words


def _split_long(c: List[Word]) -> List[List[Word]]:
    """Split an over-long line at the most natural point near its middle (comma / small pause)."""
    dur = c[-1].end - c[0].start
    if dur <= MAX_CHUNK_SEC or len(c) < 2:
        return [c]
    mid = c[0].start + dur / 2
    best_k, best_score = None, None
    for k in range(len(c) - 1):
        frac = (c[k].end - c[0].start) / dur
        gap = c[k + 1].start - c[k].end
        soft = ends_sentence(c[k].text) or ends_clause(c[k].text)
        if 0.2 <= frac <= 0.8 and (soft or gap >= 0.12):
            score = abs(c[k].end - mid) - gap - (0.4 if soft else 0.0)
            if best_score is None or score < best_score:
                best_k, best_score = k, score
    if best_k is None:  # no natural boundary: cut at the word closest to the middle
        best_k = min(range(len(c) - 1), key=lambda k: abs(c[k].end - mid))
    return _split_long(c[: best_k + 1]) + _split_long(c[best_k + 1:])


def _merge_short(chunks: List[List[Word]]) -> List[List[Word]]:
    def short(c: List[Word]) -> bool:
        return (c[-1].end - c[0].start) < MERGE_SHORT_SEC or len(c) < 2

    out: List[List[Word]] = []
    for c in chunks:  # merge into the previous line
        if out and short(c):
            p = out[-1]
            if (p[-1].speaker == c[0].speaker and c[0].start - p[-1].end <= 0.5
                    and c[-1].end - p[0].start <= MAX_CHUNK_SEC):
                p.extend(c)
                continue
        out.append(list(c))
    res: List[List[Word]] = []
    i = 0
    while i < len(out):  # a short first line merges forward
        c = out[i]
        if short(c) and i + 1 < len(out):
            nx = out[i + 1]
            if (nx[0].speaker == c[-1].speaker and nx[0].start - c[-1].end <= 0.5
                    and nx[-1].end - c[0].start <= MAX_CHUNK_SEC):
                out[i + 1] = c + nx
                i += 1
                continue
        res.append(c)
        i += 1
    return res


def chunk_words(words: List[Word]) -> List[SegmentItem]:
    """Cut at: speaker change, pause >= PAUSE_SPLIT, sentence end (once long enough). Then cap length."""
    chunks: List[List[Word]] = []
    cur: List[Word] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            hard = w.speaker != cur[-1].speaker or gap >= PAUSE_SPLIT
            sent = ends_sentence(cur[-1].text) and (cur[-1].end - cur[0].start) >= MIN_CHUNK_SEC
            if hard or sent:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    split: List[List[Word]] = []
    for c in chunks:
        split.extend(_split_long(c))
    merged = _merge_short(split)

    items: List[SegmentItem] = []
    for c in merged:
        text = "".join(w.text for w in c).strip()
        if not text:
            continue
        per: Dict[str, float] = {}
        for w in c:
            per[w.speaker] = per.get(w.speaker, 0.0) + (w.end - w.start)
        spk = max(per, key=per.get)
        items.append(SegmentItem(c[0].start, c[-1].end, spk, text))
    return items


# ------------------------------------------------------------------------------
# Diarization, gender, transcription, translation
# ------------------------------------------------------------------------------
def extract_speaker_turns(diar_result) -> List[Tuple[float, float, str]]:
    if hasattr(diar_result, "itertracks"):
        annotation = diar_result
    elif hasattr(diar_result, "speaker_diarization"):
        annotation = diar_result.speaker_diarization
    elif isinstance(diar_result, tuple) and len(diar_result) > 0:
        annotation = diar_result[0]
    else:
        raise TypeError(f"Unsupported diarization output type: {type(diar_result)}")
    return [
        (float(t.start), float(t.end), str(spk))
        for t, _, spk in annotation.itertracks(yield_label=True)
    ]


def estimate_gender(y16: np.ndarray, sr: int, spans: List[Tuple[float, float]]) -> Tuple[Optional[str], Optional[float]]:
    """Median-pitch gender guess for one speaker. Returns (gender|None, median_f0)."""
    try:
        import librosa
    except ImportError:
        return None, None

    pieces, total = [], 0
    for s0, s1 in sorted(spans, key=lambda x: x[0]):
        seg = y16[int(s0 * sr): int(s1 * sr)]
        if len(seg) < sr * 0.3:
            continue
        pieces.append(seg)
        total += len(seg)
        if total >= GENDER_SAMPLE_SEC * sr:
            break
    if total < sr:
        return None, None

    y = np.concatenate(pieces).astype(np.float32)
    fl, hop = 1024, 256
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=fl, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=fl, hop_length=hop)[0]
    m = min(len(f0), len(rms))
    f0, rms = f0[:m], rms[:m]
    voiced = (rms > np.percentile(rms, 50)) & (f0 > 70) & (f0 < 390)
    if voiced.sum() < 20:
        return None, None
    med = float(np.median(f0[voiced]))
    return ("female" if med > GENDER_F0_SPLIT else "male"), med


def transcribe(wav_16k: Path, device: str):
    """
    Transcribe in the ORIGINAL language with WORD timestamps (needed for accurate, small lines).
    Batched when possible, falling back to standard mode / lighter setups on OOM.
    """
    attempts = []
    if device == "cuda":
        if WHISPER_BATCH > 1 and BatchedInferencePipeline is not None:
            attempts.append(("cuda", "int8_float16", WHISPER_BATCH))
        attempts.append(("cuda", "int8_float16", 1))
    attempts.append(("cpu", "int8", 1))

    last_err: Optional[Exception] = None
    for dev, ctype, batch in attempts:
        model = None
        try:
            model = WhisperModel(WHISPER_MODEL, device=dev, compute_type=ctype)
            if batch > 1:
                pipe = BatchedInferencePipeline(model=model)
                try:
                    segs, info = pipe.transcribe(
                        str(wav_16k), batch_size=batch, language=SOURCE_LANG, task="transcribe",
                        word_timestamps=True, without_timestamps=False,
                    )
                except TypeError:
                    segs, info = pipe.transcribe(
                        str(wav_16k), batch_size=batch, language=SOURCE_LANG, task="transcribe",
                        word_timestamps=True,
                    )
                segs = list(segs)
                if segs and not any(getattr(s, "words", None) for s in segs):
                    print("[warn] batched mode gave no word timestamps; using standard mode.")
                    continue
                return segs, info
            segs, info = model.transcribe(
                str(wav_16k), language=SOURCE_LANG, task="transcribe", word_timestamps=True,
                vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                condition_on_previous_text=False,
            )
            return list(segs), info  # materialize: the generator is lazy
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"[warn] OOM with {dev}/{ctype}/batch={batch}; trying a lighter setup.")
            last_err = e
        finally:
            del model
            free_gpu()
    raise RuntimeError(f"Whisper failed on all fallbacks: {last_err}")


def diarize_and_transcribe(
    asr_wav: Path,
    refine_wav: Optional[Path],
    translator_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[List[SegmentItem], Dict[str, dict]]:
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is empty. Set it (and accept the pyannote model terms on Hugging Face).")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- diarization
    diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=HF_TOKEN)
    if diar_pipe is None:
        raise RuntimeError("Could not load pyannote pipeline. Check HF_TOKEN and accepted model terms.")
    if device == "cuda":
        diar_pipe.to(torch.device("cuda"))

    audio_input = load_waveform_dict(asr_wav)
    y16 = audio_input["waveform"][0].numpy().copy()
    kw = {}
    if NUM_SPEAKERS:
        kw["num_speakers"] = NUM_SPEAKERS
    if MAX_SPEAKERS:
        kw["max_speakers"] = MAX_SPEAKERS
    turns = extract_speaker_turns(diar_pipe(audio_input, **kw))
    del diar_pipe, audio_input
    free_gpu()

    # ---- ASR with word timestamps, then smart chunking
    raw_segs, info = transcribe(asr_wav, device)
    print(f"[info] detected language: {info.language} (p={info.language_probability:.2f})")
    words = words_from_segments(raw_segs, turns)
    items = chunk_words(words)
    print(f"[info] {len(words)} words -> {len(items)} dubbing lines")

    # ---- snap to real speech / drop hallucinations (before translating, saves LLM calls)
    if REFINE_TIMESTAMPS and refine_wav is not None:
        active, hop = vocal_activity(refine_wav)
        items = refine_with_activity(items, active, hop)
    elif REFINE_TIMESTAMPS:
        print("[warn] No vocals stem: timestamps are NOT refined, intro/outro hallucinations may remain.")

    # ---- translation
    if items and translator_fn is not None:
        for it in items:
            it.text = translator_fn(it.text).strip()
    elif items and base_lang(info.language) != base_lang(TARGET_LANG):
        print(f"[info] translating {info.language} -> {TARGET_LANG} with {OLLAMA_MODEL} (Ollama)")
        try:
            translated = translate_texts(
                [i.text for i in items],
                source_lang=info.language,
                target_lang=TARGET_LANG,
                model_name=OLLAMA_MODEL,
                base_url=OLLAMA_URL,
                temperature=LLM_TEMPERATURE,
                unload=True,
            )
        except Exception as e:
            raise RuntimeError(
                f"Translation failed. Is Ollama running at {OLLAMA_URL} and is '{OLLAMA_MODEL}' pulled? ({e})"
            ) from e
        for it, t in zip(items, translated):
            it.text = t or it.text

    # ---- speaker stats + gender
    speakers: Dict[str, dict] = {}
    for it in items:
        s = speakers.setdefault(it.speaker, {"talk": 0.0, "gender": None, "f0": None})
        s["talk"] += it.end - it.start
    for spk, s in speakers.items():
        spans = [(a, b) for a, b, k in turns if k == spk]
        s["gender"], s["f0"] = estimate_gender(y16, 16000, spans)
    return items, speakers


# ------------------------------------------------------------------------------
# Voice selection
# ------------------------------------------------------------------------------
def assign_voices(speakers: Dict[str, dict]) -> Dict[str, str]:
    """
    Per gender, the speaker with the most dialogue gets the MAIN voice, the next gets the SIDE
    voice; any further speakers of that gender alternate main/side.
    """
    bank = LANGS[TARGET_LANG]["voices"]
    order = sorted(speakers, key=lambda s: -speakers[s]["talk"])
    counters = {"female": 0, "male": 0}
    voices: Dict[str, str] = {}

    for spk in order:
        if spk in SPEAKER_VOICES:
            voices[spk] = SPEAKER_VOICES[spk]
            continue
        gender = SPEAKER_GENDER.get(spk) or speakers[spk]["gender"]
        if gender not in counters:  # unknown -> balance genders
            gender = "female" if counters["female"] <= counters["male"] else "male"
        voices[spk] = bank[gender][counters[gender] % 2]
        counters[gender] += 1
        f0 = speakers[spk]["f0"]
        print(f"[voice] {spk}: {gender} (f0={f0:.0f} Hz)" if f0 else f"[voice] {spk}: {gender}", "->", voices[spk])
    return voices


# ------------------------------------------------------------------------------
# TTS + anchored, silence-aware timing + loudness
# ------------------------------------------------------------------------------
def synth(tts: KPipeline, text: str, voice: str, speed: float) -> np.ndarray:
    chunks = []
    for _, _, audio in tts(text, voice=voice, speed=speed):
        if audio is None:
            continue
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size:
            chunks.append(a)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def trim_silence(clip: np.ndarray, thresh_db: float = -45.0, pad_sec: float = 0.02) -> np.ndarray:
    """Kokoro pads clips with silence; trim it so lines start/end exactly where we place them."""
    if clip.size == 0:
        return clip
    peak = float(np.max(np.abs(clip)))
    if peak < 1e-4:
        return clip[:0]
    idx = np.flatnonzero(np.abs(clip) > peak * 10 ** (thresh_db / 20))
    pad = int(pad_sec * SR)
    out = clip[max(0, idx[0] - pad): min(len(clip), idx[-1] + pad)].copy()
    fade = min(len(out) // 2, int(0.008 * SR))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def time_stretch(clip: np.ndarray, rate: float) -> np.ndarray:
    """Pitch-preserving speed-up (rate > 1 = faster)."""
    try:
        import librosa
    except ImportError:
        return clip
    return librosa.effects.time_stretch(clip, rate=rate).astype(np.float32)


def build_voice_track(
    items: List[SegmentItem],
    voices: Dict[str, str],
    duration: float,
    voice_wav: Path,
    ref_wav: Optional[Path] = None,
) -> None:
    """
    Every line is ANCHORED to its original start: it begins in [start - MAX_LEAD, start], never later,
    so the dub cannot drift away from the original. Longer translations first use the silences
    around the line, then only the remainder is sped up (mildly, evenly across all lines).
    Speech level follows the original speakers, so dub and music stay balanced like the source.
    """
    tts = KPipeline(lang_code=LANGS[TARGET_LANG]["kokoro"], repo_id="hexgrad/Kokoro-82M")
    n = len(items)
    track = np.zeros(int(np.ceil((duration + 1.0) * SR)), dtype=np.float32)

    # original speech level per line (from the isolated vocals)
    orig_db: List[Optional[float]] = [None] * n
    if MATCH_ORIGINAL_LEVEL and ref_wav is not None and ref_wav.exists():
        y_ref, sr_ref = sf.read(str(ref_wav), dtype="float32", always_2d=True)
        y_ref = y_ref.mean(axis=1)
        for i, it in enumerate(items):
            orig_db[i] = speech_level_db(y_ref[int(it.start * sr_ref): int(it.end * sr_ref)], sr_ref)
    known = [d for d in orig_db if d is not None]
    global_db = float(np.clip(np.median(known), -32.0, -14.0)) if known else DEFAULT_VOICE_DBFS
    global_db += VOICE_OFFSET_DB
    print(f"[level] target speech level {global_db:.1f} dBFS "
          f"({'matched to original' if known else 'default'})")

    def make(text: str, voice: str, speed: float) -> np.ndarray:
        return trim_silence(synth(tts, text, voice, speed))

    def level(clip: np.ndarray, i: int) -> np.ndarray:
        cur = speech_level_db(clip, SR)
        if cur is None:
            return clip
        target = global_db
        if orig_db[i] is not None:
            target += LEVEL_FOLLOW * float(np.clip(orig_db[i] - global_db, -6.0, 6.0))
        gain = 10 ** ((target - cur) / 20.0)
        peak = float(np.max(np.abs(clip))) + 1e-9
        return clip * min(gain, 0.97 / peak)

    # pass 1: natural-speed clips -> decide one consistent base speed
    natural = [make(it.text, voices[it.speaker], 1.0) for it in items]
    ratios = [len(c) / SR / max(0.3, it.end - it.start) for c, it in zip(natural, items) if len(c)]
    base = 1.0
    if ratios:
        med = float(np.median(ratios))
        if med > 1.03:
            base = min(BASE_SPEED_MAX, med)
        print(f"[timing] median translated/original length = {med:.2f} -> base speed {base:.2f}")

    # pass 2: place each line around its original slot
    prev_end = 0.0
    max_shift = 0.0
    for i, seg in enumerate(items):
        voice = voices[seg.speaker]
        next_start = items[i + 1].start if i + 1 < n else duration
        gap_after = max(0.0, next_start - seg.end)
        slot_len = seg.end - seg.start

        earliest = max(seg.start - MAX_LEAD, prev_end)           # silence before (never into the previous line)
        earliest = min(earliest, seg.start)
        tail = gap_after if i == n - 1 else gap_after * TAIL_SHARE
        latest_end = min(seg.end + min(MAX_TAIL, tail), max(seg.end, next_start - MIN_GAP), duration)
        latest_end = max(latest_end, seg.end)

        clip = natural[i] if base == 1.0 else make(seg.text, voice, base)
        if clip.size == 0:
            continue
        L = len(clip) / SR
        speed_used = base

        # clearly shorter than its slot -> slow down a touch instead of leaving an odd gap
        if base == 1.0 and MIN_SPEED < 1.0 and L < 0.85 * slot_len:
            sp = max(MIN_SPEED, L / slot_len)
            clip = make(seg.text, voice, sp)
            speed_used, L = sp, len(clip) / SR

        if L <= latest_end - seg.start:
            pos = seg.start                                       # fits, maybe using the silence after
        elif L <= latest_end - earliest:
            pos = latest_end - L                                  # also uses the silence before
        else:
            window = max(0.2, latest_end - earliest)
            speed = min(MAX_SPEEDUP, speed_used * L / window * 1.02)   # speed up only the remainder
            if speed > speed_used + 0.01:
                clip = make(seg.text, voice, speed)
                speed_used = speed
            L = len(clip) / SR
            if L > window:
                clip = time_stretch(clip, min(MAX_STRETCH, L / window * 1.01))
                L = len(clip) / SR
            if L > window:
                print(f"[warn] line #{i} still too long, trimming: {seg.text[:50]!r}")
                clip = clip[: int(window * SR)].copy()
                fade = min(len(clip), int(0.03 * SR))
                clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                L = len(clip) / SR
            pos = earliest

        clip = level(clip, i)
        i0 = int(round(pos * SR))
        i1 = min(len(track), i0 + len(clip))
        if 0 <= i0 < len(track):
            track[i0:i1] += clip[: i1 - i0]
        prev_end = pos + L
        max_shift = max(max_shift, abs(pos - seg.start))
        print(f"[fit] #{i:<3} orig {seg.start:6.2f}-{seg.end:6.2f} ({slot_len:4.1f}s) -> "
              f"placed {pos:6.2f}-{pos + L:6.2f} ({L:4.1f}s) speed {speed_used:.2f}")

    print(f"[timing] largest start offset vs original: {max_shift:.2f}s")
    sf.write(str(voice_wav), track, SR)


# ------------------------------------------------------------------------------
# Mix + mux (single ffmpeg pass, 48 kHz, light ducking, limiter)
# ------------------------------------------------------------------------------
def mix_and_mux_final(clip_video: Optional[Path], bg_wav: Path, voice_wav: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    inputs: List[str] = []
    off = 0
    if clip_video is not None:
        inputs += ["-i", str(clip_video)]
        off = 1
    inputs += ["-i", str(bg_wav), "-i", str(voice_wav)]
    bg_i, vx_i = off, off + 1

    fc = f"[{bg_i}:a]aresample=48000,volume={BG_VOLUME}[bg];"
    if DUCK:
        fc += (
            f"[{vx_i}:a]aresample=48000,volume={VOICE_GAIN},pan=stereo|c0=c0|c1=c0,asplit=2[vsc][vo];"
            f"[bg][vsc]sidechaincompress=threshold=0.02:ratio={DUCK_RATIO}:attack=20:release=500[bgm];"
        )
    else:
        fc += f"[{vx_i}:a]aresample=48000,volume={VOICE_GAIN},pan=stereo|c0=c0|c1=c0[vo];"
        fc += "[bg]anull[bgm];"
    fc += "[bgm][vo]amix=inputs=2:duration=longest:normalize=0[mix];[mix]alimiter=limit=0.95[out]"

    if clip_video is not None:
        run_ffmpeg([
            *inputs, "-filter_complex", fc,
            "-map", "0:v:0", "-map", "[out]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(output_path),
        ])
    else:
        run_ffmpeg([*inputs, "-filter_complex", fc, "-map", "[out]", "-c:a", "aac", "-b:a", "192k", str(output_path)])


# ------------------------------------------------------------------------------
def main(translator_fn: Optional[Callable[[str], str]] = None) -> None:
    if TARGET_LANG not in LANGS:
        raise ValueError(f"TARGET_LANG must be one of {list(LANGS)}")

    in_p = Path(INPUT_PATH)
    out_p = Path(OUTPUT_PATH)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    is_video = in_p.suffix.lower() in VIDEO_EXTS
    clip_video = WORK_DIR / "clip_video.mp4" if is_video else None
    clip_src_wav = WORK_DIR / "clip_src_44k.wav"
    wav_16k = WORK_DIR / "clip_16k.wav"
    vocals_16k = WORK_DIR / "vocals_16k.wav"
    bg_wav = WORK_DIR / "music_sfx_bed.wav"
    voice_wav = WORK_DIR / "dubbed_voice.wav"

    st = in_p.stat()
    bed_key = make_key(CACHE_VERSION, str(in_p), st.st_mtime, st.st_size, START_SEC, END_SEC, AUDIO_STREAM, SEP_OVERLAP)
    asr_key = make_key(bed_key, TARGET_LANG, SOURCE_LANG, WHISPER_MODEL, NUM_SPEAKERS, MAX_SPEAKERS,
                       USE_VOCALS_FOR_ASR, REFINE_TIMESTAMPS, VOCAL_THRESH_DB, MIN_SPEECH_SEC, REFINE_PAD,
                       PAUSE_SPLIT, MIN_CHUNK_SEC, MAX_CHUNK_SEC, MERGE_SHORT_SEC,
                       OLLAMA_MODEL, LLM_TEMPERATURE, translator_fn is not None)
    cache = load_cache() if USE_CACHE else {}

    with ThreadPoolExecutor(max_workers=1) as ex:
        # the (CPU) video encode overlaps with the (GPU) separation below
        vfut = ex.submit(cut_video, in_p, clip_video, START_SEC, END_SEC) if is_video else None

        duration = cut_audio(in_p, clip_src_wav, wav_16k, START_SEC, END_SEC)

        if cache.get("bed") == bed_key and bg_wav.exists() and (vocals_16k.exists() or not cache.get("has_vocals")):
            print("[cache] reusing separated stems")
            has_vocals = bool(cache.get("has_vocals"))
        else:
            has_vocals = separate_stems(clip_src_wav, bg_wav, vocals_16k, duration)
            cache["bed"], cache["has_vocals"] = bed_key, has_vocals
            save_cache(cache)

        asr_wav = vocals_16k if (USE_VOCALS_FOR_ASR and has_vocals) else wav_16k
        refine_wav = vocals_16k if has_vocals else None

        if cache.get("asr") == asr_key and "data" in cache:
            print("[cache] reusing transcription/translation")
            items = [SegmentItem(**d) for d in cache["data"]["items"]]
            speakers = cache["data"]["speakers"]
        else:
            items, speakers = diarize_and_transcribe(asr_wav, refine_wav, translator_fn=translator_fn)
            cache["asr"] = asr_key
            cache["data"] = {"items": [asdict(i) for i in items], "speakers": speakers}
            save_cache(cache)

        if vfut is not None:
            vfut.result()

    if not items:
        raise RuntimeError("No speech segments found in the selected range.")

    for it in items:
        print(f"  [{it.start:6.2f}-{it.end:6.2f}] {it.speaker}: {it.text}")

    voices = assign_voices(speakers)
    build_voice_track(items, voices, duration, voice_wav, ref_wav=refine_wav)
    mix_and_mux_final(clip_video, bg_wav, voice_wav, out_p)
    print(f"Done -> {out_p}")


if __name__ == "__main__":
    main()
