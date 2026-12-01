"""
Multi-language AI dubbing:
  separate vocals/music -> diarize + isolated subprocess word-level transcription
  -> smart chunking at pauses/sentences/speaker changes -> snap to real speech
  -> batched LLM translation (Ollama, translation.py) -> gender-aware Kokoro TTS
  -> anchored, silence-aware timing + stabilized loudness -> mix.

Extra installs:
    pip install requests librosa ollama soundfile "misaki[ja]"
    (Hindi/Japanese TTS also need espeak-ng installed on Windows for Kokoro's fallback G2P)
Translation needs a running Ollama server with the model pulled:
    ollama pull gemma4:e4b
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Callable, Dict, List, Optional, Tuple

from kokoro import KPipeline
import numpy as np
import soundfile as sf
import torch

from audio_chunking import (
    SegmentItem,
    chunk_words,
    refine_with_activity,
    separate_stems,
    vocal_activity,
    words_from_segments,
)
from diarization import compute_speaker_profiles, run_diarization
from transcription import transcribe_audio
from translation import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_BATCH_SLACK,
    DEFAULT_CONTEXT_LINES,
    translate_texts,
)

try:
    from hf_token import token as _get_token

    _FILE_TOKEN = _get_token()
except Exception:
    _FILE_TOKEN = ""

def _timed(name, fn):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = fn(*args, **kwargs)
        print(f"[time] {name}: {time.time() - t0:.1f}s")
        return result

    return wrapper


separate_stems = _timed("stem separation", separate_stems)
run_diarization = _timed("diarization", run_diarization)
transcribe_audio = _timed("transcription", transcribe_audio)
translate_texts = _timed("translation", translate_texts)

# ==============================================================================
# EASY CONFIG
# ==============================================================================
INPUT_PATH = r"C:\Users\BHARAT\Desktop\podcast.mp4"
OUTPUT_PATH = r"C:\Users\BHARAT\Desktop\output.mp4"
START_SEC: Optional[float] = 0
END_SEC: Optional[float] = 120  # None = till end
AUDIO_STREAM = 0

HF_TOKEN = os.environ.get("HF_TOKEN") or _FILE_TOKEN

# --- Language & Batch Translation ---------------------------------------------
TARGET_LANG = "hi"  # dub language: "en", "en-gb", "hi", "ja"
SOURCE_LANG: Optional[str] = None  # None = auto-detect
OLLAMA_MODEL = "gemma4:e4b"
OLLAMA_URL = "http://localhost:11434"
LLM_TEMPERATURE = 0.4
BATCH_SIZE = DEFAULT_BATCH_SIZE
BATCH_SLACK = DEFAULT_BATCH_SLACK
CONTEXT_LINES = DEFAULT_CONTEXT_LINES

# --- Voices -------------------------------------------------------------------
LANGS: Dict[str, dict] = {
    "en": {
        "kokoro": "a",
        "voices": {
            "female": ["af_heart", "af_bella"],
            "male": ["am_adam", "am_michael"],
        },
    },
    "en-gb": {
        "kokoro": "b",
        "voices": {
            "female": ["bf_emma", "bf_isabella"],
            "male": ["bm_george", "bm_lewis"],
        },
    },
    "hi": {
        "kokoro": "h",
        "voices": {
            "female": ["hf_alpha", "hf_beta"],
            "male": ["hm_omega", "hm_psi"],
        },
    },
    "ja": {
        "kokoro": "j",
        "voices": {
            "female": ["jf_alpha", "jf_nezumi"],
            "male": ["jm_kumo", "jm_kumo"],
        },
    },
}
SPEAKER_GENDER: Dict[str, str] = {}
SPEAKER_VOICES: Dict[str, str] = {}
GENDER_F0_SPLIT = 165.0
GENDER_SAMPLE_SEC = 40.0

# --- Diarization / ASR ---------------------------------------------------------
NUM_SPEAKERS: Optional[int] = None
MAX_SPEAKERS: Optional[int] = None
WHISPER_MODEL = "large-v3"
WHISPER_BATCH = 4
USE_VOCALS_FOR_ASR = True

# --- Smart chunking ------------------------------------------------------------
PAUSE_SPLIT = 0.40
MIN_CHUNK_SEC = 1.2
MAX_CHUNK_SEC = 6.0
MERGE_SHORT_SEC = 0.8

# --- Real speech boundaries ----------------------------------------------------
REFINE_TIMESTAMPS = True
VOCAL_THRESH_DB = 32.0
MIN_SPEECH_SEC = 0.25
REFINE_PAD = 0.25

# --- Timing --------------------------------------------------------------------
BASE_SPEED_MAX = 1.12
MAX_SPEEDUP = 1.25
MAX_STRETCH = 1.10
MIN_SPEED = 0.95
MAX_LEAD = 0.6
MAX_TAIL = 1.2
TAIL_SHARE = 0.6
MIN_GAP = 0.05
SPEAKER_GAP = 0.25  # silence kept between two different speakers (original gap is used when it is longer)

# --- Loudness / mix ------------------------------------------------------------
VOICE_OFFSET_DB = 0.0
DEFAULT_VOICE_DBFS = -21.0
BG_VOLUME = 1.0
VOICE_GAIN = 1.0

# --- Pitch / emotion (Kokoro can't clone a voice or act; this moves its pitch toward the original) -------
MATCH_PITCH = True
PITCH_MAX_BASE = 3.0  # max semitones to shift a voice toward the original speaker's pitch
EMOTION_PITCH = 0.5  # 0 = flat, 1 = follow the original line's pitch up/down fully
EMOTION_MAX = 2.0  # max semitones of per-line "emotion" movement
PITCH_MAX_TOTAL = 4.0  # hard cap on the total shift of any line

# --- Passage grouping (merge neighbouring lines of the same speaker into ONE synthesized clip) ---------
# Fixes loud/noisy 1-2 word clips and boundary artifacts; the language length difference averages out.
# Bigger groups = smoother speech but more room to drift inside a group (it re-syncs at every group start).
GROUP_LINES = True
GROUP_MAX_SEC = 12.0  # a speaker turn longer than this is split into EQUAL parts at sentence ends/pauses
GROUP_MAX_GAP = 0.9  # lines further apart than this (original silence) are never merged
MIN_FX_SEC = 1.2  # clips shorter than this get NO pitch shift / stretch (only artifacts)
LEVEL_CORRECTION_DB = 3.0  # max per-clip level correction on top of the constant per-voice gain

# --- Voice consistency & speed ---------------------------------------------------------------------------
# Kokoro normally picks the voice "style" by utterance length, so 1-2 word clips sound like another speaker.
CONSISTENT_STYLE = True  # same style vector for every clip of a voice (set False to compare)
STYLE_LEN: Optional[int] = None  # None = auto (typical passage length); or e.g. 150
MAX_TTS_CHARS = 300  # longer passages are split at sentence ends (non-English Kokoro truncates at 510 phonemes)
TTS_CACHE = True  # reuse synthesized clips between runs when text/voice/speed are unchanged
FX_THREADS = 4  # pitch shift + levelling run in parallel threads while the next clip is synthesized

# --- Speed & Cache -------------------------------------------------------------
SEP_OVERLAP = 2
SEP_BATCH = 2
USE_CACHE = True

WORK_DIR = Path("dub_temp")
SR = 24000
# ==============================================================================

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
CACHE_FILE = WORK_DIR / "cache.json"
CACHE_VERSION = "v8"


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
    """RMS level (dBFS) of active speech frames in `x`, ignoring quiet pauses."""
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


def median_f0(y: np.ndarray, sr: int) -> Optional[float]:
    """Median pitch (Hz) over the voiced part of a clip, or None if it can't be measured."""
    try:
        import librosa
    except ImportError:
        return None
    if len(y) < sr * 0.3:
        return None
    y = np.asarray(y, dtype=np.float32)
    fl, hop = 2048, 256
    f0 = librosa.yin(y, fmin=65, fmax=400, sr=sr, frame_length=fl, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=fl, hop_length=hop)[0]
    m = min(len(f0), len(rms))
    f0, rms = f0[:m], rms[:m]
    voiced = (rms > np.percentile(rms, 40)) & (f0 > 72) & (f0 < 385)
    if voiced.sum() < 15:
        return None
    return float(np.median(f0[voiced]))


def shift_pitch(clip: np.ndarray, semitones: float) -> np.ndarray:
    """Pitch shift that keeps the duration. Tiny shifts are skipped (inaudible, only artifacts)."""
    if abs(semitones) < 0.15 or clip.size == 0:
        return clip
    try:
        import librosa
    except ImportError:
        return clip
    return librosa.effects.pitch_shift(
        clip.astype(np.float32), sr=SR, n_steps=float(semitones)
    ).astype(np.float32)


def soft_limit(x: np.ndarray, ceiling: float = 0.95, knee: float = 0.6) -> np.ndarray:
    """Transparent below `knee`, smoothly rounds peaks above it. Never lowers a whole line's level."""
    a = np.abs(x)
    over = a > knee
    if not over.any():
        return x
    y = x.copy()
    y[over] = np.sign(x[over]) * (
        knee + (ceiling - knee) * np.tanh((a[over] - knee) / (ceiling - knee))
    )
    return y


# ------------------------------------------------------------------------------
# Clip cutting
# ------------------------------------------------------------------------------
def _time_args(
    start_sec: Optional[float], end_sec: Optional[float]
) -> Tuple[List[str], List[str]]:
    pre: List[str] = []
    post: List[str] = []
    if start_sec is not None and start_sec > 0:
        pre += ["-ss", str(start_sec)]
    if end_sec is not None:
        post += ["-t", str(end_sec - (start_sec or 0))]
    return pre, post


def cut_video(
    input_path: Path,
    clip_video: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> None:
    pre, post = _time_args(start_sec, end_sec)
    run_ffmpeg([
        *pre,
        "-i",
        str(input_path),
        *post,
        "-map",
        "0:v:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(clip_video),
    ])


def cut_audio(
    input_path: Path,
    clip_src_wav: Path,
    wav_16k: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> float:
    pre, post = _time_args(start_sec, end_sec)
    run_ffmpeg([
        *pre,
        "-i",
        str(input_path),
        *post,
        "-map",
        f"0:a:{AUDIO_STREAM}",
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-f",
        "wav",
        str(clip_src_wav),
    ])
    run_ffmpeg([
        "-i",
        str(clip_src_wav),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(wav_16k),
    ])
    return float(sf.info(str(wav_16k)).duration)


# ------------------------------------------------------------------------------
# Diarization + transcription + chunking + refinement + translation
# ------------------------------------------------------------------------------
def diarize_and_transcribe(
    asr_wav: Path,
    refine_wav: Optional[Path],
    translator_fn: Optional[Callable[[str], str]] = None,
) -> Tuple[List[SegmentItem], Dict[str, dict]]:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    turns, y16 = run_diarization(
        wav_16k=asr_wav,
        hf_token=HF_TOKEN,
        device=device,
        num_speakers=NUM_SPEAKERS,
        max_speakers=MAX_SPEAKERS,
        free_gpu_fn=free_gpu,
    )

    raw_segs, info = transcribe_audio(
        wav_16k=asr_wav,
        work_dir=WORK_DIR,
        device=device,
        model_name=WHISPER_MODEL,
        source_lang=SOURCE_LANG,
        batch_size=WHISPER_BATCH,
        torch_module=torch,
        free_gpu_fn=free_gpu,
    )
    print(f"[info] detected language: {info.language} (p={info.language_probability:.2f})")

    words = words_from_segments(raw_segs, turns)
    items = chunk_words(
        words,
        pause_split=PAUSE_SPLIT,
        min_chunk_sec=MIN_CHUNK_SEC,
        max_chunk_sec=MAX_CHUNK_SEC,
        merge_short_sec=MERGE_SHORT_SEC,
    )
    print(f"[info] {len(words)} words -> {len(items)} dubbing lines")

    if REFINE_TIMESTAMPS and refine_wav is not None:
        active, hop = vocal_activity(refine_wav, vocal_thresh_db=VOCAL_THRESH_DB)
        items = refine_with_activity(
            items,
            active,
            hop,
            refine_pad=REFINE_PAD,
            min_speech_sec=MIN_SPEECH_SEC,
        )
    elif REFINE_TIMESTAMPS:
        print("[warn] No vocals stem: timestamps are NOT refined, intro/outro hallucinations may remain.")

    if items and translator_fn is not None:
        for it in items:
            it.text = translator_fn(it.text).strip()
    elif items and base_lang(info.language) != base_lang(TARGET_LANG):
        print(f"[info] translating {info.language} -> {TARGET_LANG} with {OLLAMA_MODEL} (Ollama)")
        translated = translate_texts(
            [i.text for i in items],
            source_lang=info.language,
            target_lang=TARGET_LANG,
            model_name=OLLAMA_MODEL,
            base_url=OLLAMA_URL,
            temperature=LLM_TEMPERATURE,
            batch_size=BATCH_SIZE,
            batch_slack=BATCH_SLACK,
            context_lines=CONTEXT_LINES,
            unload=True,
            log_path=WORK_DIR / "translations_log.json",
        )
        for it, t in zip(items, translated):
            it.text = t or it.text

    speakers_talk: Dict[str, float] = {}
    for it in items:
        speakers_talk[it.speaker] = speakers_talk.get(it.speaker, 0.0) + (it.end - it.start)

    speakers = compute_speaker_profiles(
        speakers_talk=speakers_talk,
        turns=turns,
        y16=y16,
        sr=16000,
        f0_split=GENDER_F0_SPLIT,
        sample_sec=GENDER_SAMPLE_SEC,
    )
    return items, speakers


# ------------------------------------------------------------------------------
# Voice selection
# ------------------------------------------------------------------------------
def assign_voices(speakers: Dict[str, dict]) -> Dict[str, str]:
    bank = LANGS[TARGET_LANG]["voices"]
    order = sorted(speakers, key=lambda s: -speakers[s]["talk"])
    counters = {"female": 0, "male": 0}
    voices: Dict[str, str] = {}

    for spk in order:
        if spk in SPEAKER_VOICES:
            voices[spk] = SPEAKER_VOICES[spk]
            continue
        gender = SPEAKER_GENDER.get(spk) or speakers[spk]["gender"]
        if gender not in counters:
            gender = "female" if counters["female"] <= counters["male"] else "male"
        voices[spk] = bank[gender][counters[gender] % 2]
        counters[gender] += 1
        f0 = speakers[spk]["f0"]
        print(
            f"[voice] {spk}: {gender} (f0={f0:.0f} Hz)" if f0 else f"[voice] {spk}: {gender}",
            "->",
            voices[spk],
        )
    if len(speakers) == 1:
        print("[voice] only ONE speaker detected -> every line uses the same voice "
              "(if the video has more, set NUM_SPEAKERS)")
    return voices


# ------------------------------------------------------------------------------
# TTS + anchored, silence-aware timing + stabilized loudness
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
    if clip.size == 0:
        return clip
    peak = float(np.max(np.abs(clip)))
    if peak < 1e-4:
        return clip[:0]
    idx = np.flatnonzero(np.abs(clip) > peak * 10 ** (thresh_db / 20))
    pad = int(pad_sec * SR)
    out = clip[max(0, idx[0] - pad) : min(len(clip), idx[-1] + pad)].copy()
    fade = min(len(out) // 2, int(0.008 * SR))
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def time_stretch(clip: np.ndarray, rate: float) -> np.ndarray:
    try:
        import librosa
    except ImportError:
        return clip
    return librosa.effects.time_stretch(clip, rate=rate).astype(np.float32)


def _join_texts(parts: List[str]) -> str:
    """Join translated lines into one passage; a soft pause where the original line had none."""
    soft = "、" if base_lang(TARGET_LANG) == "ja" else ", "
    ends = tuple(".?!।॥。！？…,;:、，")
    out = parts[0].strip()
    for p in parts[1:]:
        p = p.strip()
        if not p:
            continue
        out += (" " if out.rstrip().endswith(ends) else soft) + p
    return out


_SENT_ENDS = tuple(".?!।॥。！？…")


def _ends_sentence_txt(t: str) -> bool:
    return t.rstrip().rstrip("\"'”’)]}»").endswith(_SENT_ENDS)


def _split_turn(items: List[SegmentItem], idxs: List[int]) -> List[List[int]]:
    """
    One speaker turn longer than GROUP_MAX_SEC is split into BALANCED parts at natural boundaries
    (sentence ends, longest pauses) - never greedily mid-sentence, never leaving a tiny remainder.
    """
    t0 = items[idxs[0]].start
    span = items[idxs[-1]].end - t0
    if span <= GROUP_MAX_SEC or len(idxs) < 2:
        return [idxs]
    parts = min(len(idxs), int(np.ceil(span / GROUP_MAX_SEC)))
    cuts: List[int] = []
    prev = -1
    for j in range(1, parts):
        target = t0 + span * j / parts
        lo, hi = prev + 1, len(idxs) - 1 - (parts - j)   # keep >= 1 line for every remaining part
        if lo > hi:
            break

        def score(k: int) -> float:
            a, b = items[idxs[k]], items[idxs[k + 1]]
            gap = max(0.0, b.start - a.end)
            return abs(a.end - target) - 2.0 * gap - (0.8 if _ends_sentence_txt(a.text) else 0.0)

        k = min(range(lo, hi + 1), key=score)
        cuts.append(k)
        prev = k
    out: List[List[int]] = []
    s0 = 0
    for k in cuts:
        out.append(idxs[s0: k + 1])
        s0 = k + 1
    out.append(idxs[s0:])
    return [o for o in out if o]


def group_items(items: List[SegmentItem]) -> Tuple[List[SegmentItem], List[int]]:
    """
    Passages follow SPEAKER TURNS: a passage never mixes speakers, and a turn is only cut when it is
    longer than GROUP_MAX_SEC (then into equal parts at sentence ends / pauses, see _split_turn).
    Each passage is synthesized as ONE continuous clip: smooth prosody, no 1-2 word clips.
    """
    turns: List[List[int]] = []
    for i, it in enumerate(items):
        if GROUP_LINES and turns:
            last = items[turns[-1][-1]]
            if last.speaker == it.speaker and it.start - last.end <= GROUP_MAX_GAP:
                turns[-1].append(i)
                continue
        turns.append([i])
    out: List[SegmentItem] = []
    counts: List[int] = []
    for t in turns:
        for part in _split_turn(items, t):
            out.append(SegmentItem(
                items[part[0]].start, items[part[-1]].end, items[part[0]].speaker,
                _join_texts([items[k].text for k in part]),
            ))
            counts.append(len(part))
    return out, counts


def report_problems(track: np.ndarray, occ: np.ndarray) -> None:
    """Prints where the dub overlaps itself or has a suspiciously loud burst (helps locate 'that one word')."""
    over = float((occ > 1).sum()) / SR
    print(f"[check] overlapping dub speech: {over:.2f}s" + ("  <-- should be 0" if over > 0.02 else ""))
    n = int(0.05 * SR)
    m = len(track) // n
    if m < 4:
        return
    db = 20.0 * np.log10(np.sqrt((track[: m * n].reshape(m, n) ** 2).mean(axis=1)) + 1e-9)
    act = db[db > -50.0]
    if act.size < 4:
        return
    med = float(np.median(act))
    hot = np.flatnonzero(db > med + 8.0)
    if hot.size == 0:
        print(f"[check] no loud bursts (typical speech {med:.1f} dBFS)")
        return
    times: List[float] = []
    for h in hot:
        t = h * 0.05
        if not times or t - times[-1] > 0.5:
            times.append(t)
    print(f"[check] bursts >8 dB above typical speech ({med:.1f} dBFS) near: "
          + ", ".join(f"{t:.1f}s" for t in times[:12]))


_SENT_SPLIT = re.compile(r"(?<=[.!?।॥。！？…])\s*")


def split_for_tts(text: str) -> str:
    """
    Kokoro truncates non-English text at 510 phonemes. Long passages are split at sentence ends
    (then at spaces) and joined with newlines, which Kokoro synthesizes as separate chunks.
    """
    if len(text) <= MAX_TTS_CHARS:
        return text
    chunks: List[str] = []
    cur = ""
    for part in (p.strip() for p in _SENT_SPLIT.split(text) if p.strip()):
        while len(part) > MAX_TTS_CHARS:  # a single huge sentence: cut at a space/comma
            cut = max(part.rfind(" ", 0, MAX_TTS_CHARS), part.rfind(",", 0, MAX_TTS_CHARS))
            cut = cut if cut > 20 else MAX_TTS_CHARS
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(part[:cut].strip())
            part = part[cut:].strip()
        if cur and len(cur) + 1 + len(part) > MAX_TTS_CHARS:
            chunks.append(cur)
            cur = part
        else:
            cur = f"{cur} {part}".strip()
    if cur:
        chunks.append(cur)
    return "\n".join(c for c in chunks if c)


def build_voice_track(
    items: List[SegmentItem],
    voices: Dict[str, str],
    duration: float,
    voice_wav: Path,
    ref_wav: Optional[Path] = None,
) -> None:
    """
    - Same-speaker lines are merged into passages and synthesized as one clip each (see group_items).
    - ONE consistent Kokoro style per voice: short clips no longer sound like a different speaker.
    - At most ONE re-synthesis per passage (speed is planned from the natural length first), pitch shift
      and levelling run once per passage in parallel threads, clips are cached on disk between runs.
    - Each passage is anchored to its original start and can never overlap the previous one.
    - Loudness: constant gain per voice + small per-clip correction (none for short clips).
    """
    tts = KPipeline(lang_code=LANGS[TARGET_LANG]["kokoro"], repo_id="hexgrad/Kokoro-82M")
    items, counts = group_items(items)
    n = len(items)
    print(f"[group] {sum(counts)} lines -> {n} passages "
          f"(max {GROUP_MAX_SEC:.0f}s, same speaker, gap <= {GROUP_MAX_GAP:.1f}s)")
    track = np.zeros(int(np.ceil((duration + 1.0) * SR)), dtype=np.float32)
    occ = np.zeros(len(track), dtype=np.int8)

    # ---- original pitch per passage (pitch matching only; loudness is one fixed level)
    orig_f0: List[Optional[float]] = [None] * n
    if MATCH_PITCH and ref_wav is not None and ref_wav.exists():
        y_ref, sr_ref = sf.read(str(ref_wav), dtype="float32", always_2d=True)
        y_ref = y_ref.mean(axis=1)
        for i, it in enumerate(items):
            orig_f0[i] = median_f0(y_ref[int(it.start * sr_ref): int(it.end * sr_ref)], sr_ref)

    global_db = DEFAULT_VOICE_DBFS + VOICE_OFFSET_DB
    print(f"[level] fixed speech level for the whole dub: {global_db:.1f} dBFS")

    spk_f0: Dict[str, Optional[float]] = {}
    for spk in {it.speaker for it in items}:
        vals = [orig_f0[i] for i, it in enumerate(items) if it.speaker == spk and orig_f0[i] is not None]
        spk_f0[spk] = float(np.median(vals)) if vals else None

    # ---- consistent style: every utterance of a voice uses the SAME style vector
    # Kokoro picks the style row by phoneme count (pack[len(ps)-1]), so 1-2 word clips otherwise use a
    # different row and sound like another speaker. Passing a pack whose rows are all identical fixes it.
    style_len = STYLE_LEN or int(np.clip(np.median([len(it.text) for it in items]), 40, 300))
    voice_arg: Dict[str, object] = {v: v for v in set(voices.values())}
    if CONSISTENT_STYLE:
        try:
            for v in list(voice_arg):
                pack = tts.load_voice(v)
                idx = int(min(style_len, pack.shape[0])) - 1
                voice_arg[v] = pack[idx].unsqueeze(0).repeat(pack.shape[0], 1, 1).contiguous()
            print(f"[style] consistent voice style (row {style_len}) for: {', '.join(voice_arg)}")
        except Exception as e:  # unknown Kokoro build: fall back to the normal behaviour
            print(f"[warn] consistent style unavailable ({e}); using Kokoro's default per-length style")
            voice_arg = {v: v for v in set(voices.values())}

    stats = {"synth": 0, "cached": 0}
    cache_dir = WORK_DIR / "tts_cache"
    if TTS_CACHE:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def make_raw(text: str, voice: str, speed: float) -> np.ndarray:
        """Synthesize + trim (no pitch/level yet). Cached on disk by text/voice/speed/style."""
        f = None
        if TTS_CACHE:
            key = make_key("tts-v1", text, voice, round(float(speed), 3),
                           style_len if CONSISTENT_STYLE else None, LANGS[TARGET_LANG]["kokoro"], MAX_TTS_CHARS)
            f = cache_dir / f"{key}.npy"
            if f.exists():
                try:
                    stats["cached"] += 1
                    return np.load(f)
                except Exception:
                    stats["cached"] -= 1
        stats["synth"] += 1
        clip = trim_silence(synth(tts, split_for_tts(text), voice_arg[voice], speed))
        if f is not None:
            np.save(f, clip)
        return clip

    # ---- pass 1: natural-speed passages
    raw = [make_raw(it.text, voices[it.speaker], 1.0) for it in items]

    # ---- constant gain per voice (from its typical natural level)
    nat_db = [speech_level_db(c, SR) if c.size else None for c in raw]
    voice_db: Dict[str, float] = {}
    for v in set(voices[it.speaker] for it in items):
        ks = [k for k, it in enumerate(items) if voices[it.speaker] == v and nat_db[k] is not None]
        long_ks = [k for k in ks if len(raw[k]) / SR >= 1.5]
        vals = [nat_db[k] for k in (long_ks or ks)]
        if vals:
            voice_db[v] = float(np.median(vals))

    def finish(clip: np.ndarray, semis: float, k: int, voice: str) -> np.ndarray:
        """Pitch shift (long clips only) + levelling. Runs in a worker thread."""
        if len(clip) / SR >= MIN_FX_SEC:
            clip = shift_pitch(clip, semis)
        cur = speech_level_db(clip, SR)
        if cur is None or voice not in voice_db:
            return clip
        gain_db = global_db - voice_db[voice]                    # same gain for every clip of this voice
        w = min(1.0, (len(clip) / SR) / 3.0)                     # short clips: no per-clip correction at all
        gain_db += w * float(np.clip(voice_db[voice] - cur, -LEVEL_CORRECTION_DB, LEVEL_CORRECTION_DB))
        return soft_limit(clip * float(10 ** (gain_db / 20.0))).astype(np.float32)

    # ---- pitch plan: base shift per speaker + emotion per passage (applied later, once per passage)
    shifts = [0.0] * n
    if MATCH_PITCH:
        for spk, of0 in spk_f0.items():
            idx = [i for i, it in enumerate(items) if it.speaker == spk]
            dub_vals = [v for v in (median_f0(raw[i], SR) for i in idx if len(raw[i]) / SR >= 1.0) if v is not None]
            if of0 is None or not dub_vals:
                print(f"[pitch] {spk}: could not measure pitch, leaving the voice as is")
                continue
            dub_f0 = float(np.median(dub_vals))
            base_shift = float(np.clip(12.0 * np.log2(of0 / dub_f0), -PITCH_MAX_BASE, PITCH_MAX_BASE))
            print(f"[pitch] {spk}: original {of0:.0f} Hz, dub voice {dub_f0:.0f} Hz -> shift {base_shift:+.1f} st")
            for i in idx:
                emo = 0.0
                if orig_f0[i] is not None:
                    emo = float(np.clip(EMOTION_PITCH * 12.0 * np.log2(orig_f0[i] / of0), -EMOTION_MAX, EMOTION_MAX))
                shifts[i] = float(np.clip(base_shift + emo, -PITCH_MAX_TOTAL, PITCH_MAX_TOTAL))
    for i in range(n):
        if len(raw[i]) / SR < MIN_FX_SEC:
            shifts[i] = 0.0  # too short: pitch shifting would only add artifacts

    # ---- one consistent base speed from the translated/original length ratio (averaged over passages)
    ratios = [len(c) / SR / max(0.3, it.end - it.start) for c, it in zip(raw, items) if len(c)]
    base = 1.0
    if ratios:
        med = float(np.median(ratios))
        if med > 1.03:
            base = min(BASE_SPEED_MAX, med)
        print(f"[timing] median translated/original length = {med:.2f} -> base speed {base:.2f}")

    # ---- pass 2: decide each passage's final speed ONCE, place it, finish it in a worker thread
    pool = ThreadPoolExecutor(max_workers=max(1, FX_THREADS))
    placed: List[Tuple[int, object]] = []
    prev_end = 0.0
    max_shift = 0.0
    for i, seg in enumerate(items):
        voice = voices[seg.speaker]
        next_start = items[i + 1].start if i + 1 < n else duration
        gap_after = max(0.0, next_start - seg.end)
        slot_len = seg.end - seg.start

        # silence between speakers: a little more room than between passages of the same speaker
        need_prev = (SPEAKER_GAP if items[i - 1].speaker != seg.speaker else MIN_GAP) if i else 0.0
        need_next = SPEAKER_GAP if (i + 1 < n and items[i + 1].speaker != seg.speaker) else MIN_GAP
        earliest = min(max(seg.start - MAX_LEAD, prev_end + need_prev), seg.start)   # silence before
        tail = gap_after if i == n - 1 else gap_after * TAIL_SHARE
        latest_end = min(seg.end + min(MAX_TAIL, tail), max(seg.end, next_start - need_next), duration)
        latest_end = max(latest_end, seg.end)
        window = max(0.2, latest_end - earliest)

        if raw[i].size == 0:
            continue
        L_nat = len(raw[i]) / SR

        # plan the speed from the natural length (Kokoro length ~ 1/speed), then synthesize at most once
        speed = base
        if base == 1.0 and MIN_SPEED < 1.0 and L_nat < 0.85 * slot_len:
            speed = max(MIN_SPEED, L_nat / slot_len)              # shorter than its slot: slow a touch
        if L_nat / speed > window:
            speed = min(MAX_SPEEDUP, max(speed, L_nat / window * 1.02))   # speed up only the remainder
        if abs(speed - 1.0) < 0.03 or 0.93 <= speed < 1.0:   # inaudible change: not worth a re-synthesis
            clip, speed = raw[i], 1.0
        else:
            clip = make_raw(seg.text, voice, speed)
        L = len(clip) / SR

        if L <= latest_end - seg.start:
            pos = seg.start                                       # fits, maybe using the silence after
        elif L <= latest_end - earliest:
            pos = latest_end - L                                  # also uses the silence before
        else:
            if L > window and L >= MIN_FX_SEC:
                clip = time_stretch(clip, min(MAX_STRETCH, L / window * 1.01))
                L = len(clip) / SR
            if L > window:
                print(f"[warn] passage #{i} still too long, trimming: {seg.text[:50]!r}")
                clip = clip[: int(window * SR)].copy()
                fade = min(len(clip), int(0.03 * SR))
                clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                L = len(clip) / SR
            pos = earliest

        pos = max(pos, prev_end + need_prev)                      # hard guarantee: never overlap, speakers keep a gap
        i0 = int(round(pos * SR))
        if 0 <= i0 < len(track):
            placed.append((i0, pool.submit(finish, clip, shifts[i], i, voice)))
        prev_end = pos + L
        max_shift = max(max_shift, abs(pos - seg.start))
        print(f"[fit] #{i:<3} ({counts[i]} line{'s' if counts[i] != 1 else ' '}) orig {seg.start:6.2f}-{seg.end:6.2f} "
              f"({slot_len:4.1f}s) -> placed {pos:6.2f}-{pos + L:6.2f} ({L:4.1f}s) "
              f"speed {speed:.2f} pitch {shifts[i]:+.1f}st")

    for i0, fut in placed:
        clip = fut.result()
        i1 = min(len(track), i0 + len(clip))
        track[i0:i1] += clip[: i1 - i0]
        occ[i0:i1] += 1
    pool.shutdown()

    print(f"[tts] {stats['synth']} clips synthesized, {stats['cached']} reused from cache")
    print(f"[timing] largest start offset vs original: {max_shift:.2f}s")
    report_problems(track, occ)
    sf.write(str(voice_wav), soft_limit(track), SR)


# ------------------------------------------------------------------------------
# Mix + mux (single ffmpeg pass, 48 kHz, light ducking, limiter)
# ------------------------------------------------------------------------------
def mix_and_mux_final(
    clip_video: Optional[Path], bg_wav: Path, voice_wav: Path, output_path: Path
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    inputs: List[str] = []
    off = 0
    if clip_video is not None:
        inputs += ["-i", str(clip_video)]
        off = 1
    inputs += ["-i", str(bg_wav), "-i", str(voice_wav)]
    bg_i, vx_i = off, off + 1

    # no ducking: the music/SFX bed keeps its own level, the dub sits at one fixed level on top of it
    fc = (
        f"[{bg_i}:a]aresample=48000,volume={BG_VOLUME}[bg];"
        f"[{vx_i}:a]aresample=48000,volume={VOICE_GAIN},pan=stereo|c0=c0|c1=c0,acompressor=threshold=0.125:ratio=2:attack=5:release=120[vo];"
        "[bg][vo]amix=inputs=2:duration=longest:normalize=0[mix];[mix]alimiter=limit=0.95[out]"
    )

    if clip_video is not None:
        run_ffmpeg([
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            "0:v:0",
            "-map",
            "[out]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ])
    else:
        run_ffmpeg([
            *inputs,
            "-filter_complex",
            fc,
            "-map",
            "[out]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(output_path),
        ])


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
    bed_key = make_key(
        CACHE_VERSION,
        str(in_p),
        st.st_mtime,
        st.st_size,
        START_SEC,
        END_SEC,
        AUDIO_STREAM,
        SEP_OVERLAP,
        SEP_BATCH,
    )
    asr_key = make_key(
        bed_key,
        TARGET_LANG,
        SOURCE_LANG,
        WHISPER_MODEL,
        WHISPER_BATCH,
        NUM_SPEAKERS,
        MAX_SPEAKERS,
        USE_VOCALS_FOR_ASR,
        REFINE_TIMESTAMPS,
        VOCAL_THRESH_DB,
        MIN_SPEECH_SEC,
        REFINE_PAD,
        PAUSE_SPLIT,
        MIN_CHUNK_SEC,
        MAX_CHUNK_SEC,
        MERGE_SHORT_SEC,
        OLLAMA_MODEL,
        LLM_TEMPERATURE,
        BATCH_SIZE,
        BATCH_SLACK,
        CONTEXT_LINES,
        translator_fn is not None,
    )
    cache = load_cache() if USE_CACHE else {}

    with ThreadPoolExecutor(max_workers=1) as ex:
        vfut = ex.submit(cut_video, in_p, clip_video, START_SEC, END_SEC) if is_video else None

        duration = cut_audio(in_p, clip_src_wav, wav_16k, START_SEC, END_SEC)

        if (
            cache.get("bed") == bed_key
            and bg_wav.exists()
            and (vocals_16k.exists() or not cache.get("has_vocals"))
        ):
            print("[cache] reusing separated stems")
            has_vocals = bool(cache.get("has_vocals"))
        else:
            has_vocals = separate_stems(
                clip_src_wav=clip_src_wav,
                bg_wav=bg_wav,
                vocals_16k=vocals_16k,
                duration=duration,
                work_dir=WORK_DIR,
                sep_overlap=SEP_OVERLAP,
                sep_batch=SEP_BATCH,
                ffmpeg_fn=run_ffmpeg,
                free_gpu_fn=free_gpu,
            )
            cache["bed"], cache["has_vocals"] = bed_key, has_vocals
            save_cache(cache)

        asr_wav = vocals_16k if (USE_VOCALS_FOR_ASR and has_vocals) else wav_16k
        print(
            "[info] diarization + transcription input: "
            + (
                "CLEAN isolated vocals (music removed)"
                if asr_wav == vocals_16k
                else "ORIGINAL audio WITH music (stem separation unavailable)"
            )
        )
        refine_wav = vocals_16k if has_vocals else None

        if cache.get("asr") == asr_key and "data" in cache:
            print("[cache] reusing transcription/translation")
            items = [SegmentItem(**d) for d in cache["data"]["items"]]
            speakers = cache["data"]["speakers"]
        else:
            items, speakers = diarize_and_transcribe(
                asr_wav, refine_wav, translator_fn=translator_fn
            )
            cache["asr"] = asr_key
            cache["data"] = {
                "items": [asdict(i) for i in items],
                "speakers": speakers,
            }
            save_cache(cache)

        if vfut is not None:
            vfut.result()

    if not items:
        raise RuntimeError("No speech segments found in the selected range.")

    for it in items:
        print(f"  [{it.start:6.2f}-{it.end:6.2f}] {it.speaker}: {it.text}")

    voices = assign_voices(speakers)
    t0 = time.time()
    build_voice_track(items, voices, duration, voice_wav, ref_wav=refine_wav)
    print(f"[time] TTS + placement: {time.time() - t0:.1f}s")
    t0 = time.time()
    mix_and_mux_final(clip_video, bg_wav, voice_wav, out_p)
    print(f"[time] mix + mux: {time.time() - t0:.1f}s")
    print(f"Done -> {out_p}")


if __name__ == "__main__":
    main()
