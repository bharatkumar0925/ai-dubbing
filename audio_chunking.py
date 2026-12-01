"""
Stem separation, vocal activity refinement, and word-to-segment chunking
for the video dubbing pipeline.
"""

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf

DEFAULT_VOCAL_THRESH_DB = 32.0
DEFAULT_MIN_SPEECH_SEC = 0.25
DEFAULT_REFINE_PAD_SEC = 0.25

DEFAULT_PAUSE_SPLIT_SEC = 0.40
DEFAULT_MIN_CHUNK_SEC = 1.2
DEFAULT_MAX_CHUNK_SEC = 6.0
DEFAULT_MERGE_SHORT_SEC = 0.8

_SENT_END = tuple(".?!।॥。！？…")
_SOFT_END = tuple(",;:、，；：—–")
_CLOSERS = "\"'”’)]}»"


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


def _default_ffmpeg(args: List[str]) -> None:
    r = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{r.stderr}")


# ------------------------------------------------------------------------------
# Music / SFX / vocals separation
# ------------------------------------------------------------------------------
def separate_stems(
    clip_src_wav: Path,
    bg_wav: Path,
    vocals_16k: Path,
    duration: float,
    work_dir: Path,
    sep_overlap: int = 2,
    sep_batch: int = 2,
    ffmpeg_fn: Callable[[List[str]], None] = _default_ffmpeg,
    free_gpu_fn: Optional[Callable[[], None]] = None,
) -> bool:
    """
    Writes the instrumental bed (48k stereo) and isolated vocals (16k mono).
    Returns True if vocals are available. On failure, writes silence to `bg_wav`.
    """
    stem_dir = work_dir / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)

    try:
        from audio_separator.separator import Separator  # type: ignore

        try:
            sep = Separator(
                output_dir=str(stem_dir),
                output_single_stem="Instrumental",
                mdxc_params={
                    "segment_size": 256,
                    "override_model_segment_size": False,
                    "batch_size": sep_batch,
                    "overlap": sep_overlap,
                    "pitch_shift": 0,
                },
            )
        except TypeError:
            sep = Separator(output_dir=str(stem_dir))

        sep.load_model()
        outputs = sep.separate(str(clip_src_wav))
        del sep
        if callable(free_gpu_fn):
            free_gpu_fn()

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
            ffmpeg_fn(["-i", str(instrumental), "-ac", "2", "-ar", "48000", "-f", "wav", str(bg_wav)])

        has_vocals = False
        if vocals is not None:
            ffmpeg_fn(["-i", str(vocals), "-ac", "1", "-ar", "16000", "-f", "wav", str(vocals_16k)])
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
# Real speech activity refinement (from vocals stem)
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


def vocal_activity(
    wav: Path,
    hop_sec: float = 0.01,
    vocal_thresh_db: float = DEFAULT_VOCAL_THRESH_DB,
) -> Tuple[np.ndarray, float]:
    """Boolean per-10ms mask of real speech activity computed from the vocals stem."""
    y, sr = sf.read(str(wav), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = max(1, int(sr * hop_sec))
    n = len(y) // hop
    if n == 0:
        return np.zeros(0, dtype=bool), hop_sec

    frames = y[: n * hop].reshape(n, hop)
    db = 20.0 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    ref = float(np.percentile(db, 95))
    if ref < -55.0:
        return np.zeros(n, dtype=bool), hop_sec

    active = db > max(ref - vocal_thresh_db, -60.0)
    return _clean_mask(active, min_gap=int(0.2 / hop_sec), min_on=int(0.1 / hop_sec)), hop_sec


def refine_with_activity(
    items: List[SegmentItem],
    active: np.ndarray,
    hop: float,
    refine_pad: float = DEFAULT_REFINE_PAD_SEC,
    min_speech_sec: float = DEFAULT_MIN_SPEECH_SEC,
) -> List[SegmentItem]:
    """Snap lines to real vocal boundaries and drop hallucinated segments with no speech."""
    n = len(active)
    out: List[SegmentItem] = []
    prev_end = 0.0
    for it in items:
        a = max(0, int((it.start - refine_pad) / hop))
        b = min(n, int((it.end + refine_pad) / hop) + 1)
        idx = np.flatnonzero(active[a:b])
        if idx.size == 0 or idx.size * hop < min_speech_sec:
            print(f"[drop] no real speech at {it.start:.1f}-{it.end:.1f}s: {it.text[:50]!r}")
            continue
        start = max(prev_end, (a + idx[0]) * hop - 0.03, 0.0)
        end = (a + idx[-1] + 1) * hop + 0.05
        if end - start < min_speech_sec:
            continue
        out.append(SegmentItem(start, end, it.speaker, it.text))
        prev_end = end
    return out


# ------------------------------------------------------------------------------
# Smart chunking: words -> dubbing lines
# ------------------------------------------------------------------------------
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
        else:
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

    last = "SPEAKER_00"
    for w in words:
        best, best_ov = None, 0.0
        for s0, s1, spk in turns:
            ov = max(0.0, min(w.end, s1) - max(w.start, s0))
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None and turns:
            mid = (w.start + w.end) / 2
            best = min(
                turns,
                key=lambda t: 0.0 if t[0] <= mid <= t[1] else min(abs(mid - t[0]), abs(mid - t[1])),
            )[2]
        w.speaker = best or last
        last = w.speaker

    for i in range(1, len(words) - 1):
        if words[i - 1].speaker == words[i + 1].speaker != words[i].speaker:
            words[i].speaker = words[i - 1].speaker
    return words


def _split_long(c: List[Word], max_chunk_sec: float) -> List[List[Word]]:
    dur = c[-1].end - c[0].start
    if dur <= max_chunk_sec or len(c) < 2:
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
    if best_k is None:
        best_k = min(range(len(c) - 1), key=lambda k: abs(c[k].end - mid))
    return _split_long(c[: best_k + 1], max_chunk_sec) + _split_long(c[best_k + 1 :], max_chunk_sec)


def _merge_short(
    chunks: List[List[Word]],
    merge_short_sec: float,
    max_chunk_sec: float,
) -> List[List[Word]]:
    def short(c: List[Word]) -> bool:
        return (c[-1].end - c[0].start) < merge_short_sec or len(c) < 2

    out: List[List[Word]] = []
    for c in chunks:
        if out and short(c):
            p = out[-1]
            if (
                p[-1].speaker == c[0].speaker
                and c[0].start - p[-1].end <= 0.5
                and c[-1].end - p[0].start <= max_chunk_sec
            ):
                p.extend(c)
                continue
        out.append(list(c))

    res: List[List[Word]] = []
    i = 0
    while i < len(out):
        c = out[i]
        if short(c) and i + 1 < len(out):
            nx = out[i + 1]
            if (
                nx[0].speaker == c[-1].speaker
                and nx[0].start - c[-1].end <= 0.5
                and nx[-1].end - c[0].start <= max_chunk_sec
            ):
                out[i + 1] = c + nx
                i += 1
                continue
        res.append(c)
        i += 1
    return res


def chunk_words(
    words: List[Word],
    pause_split: float = DEFAULT_PAUSE_SPLIT_SEC,
    min_chunk_sec: float = DEFAULT_MIN_CHUNK_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    merge_short_sec: float = DEFAULT_MERGE_SHORT_SEC,
) -> List[SegmentItem]:
    """Group words into dubbing lines by speaker turn, pause length, sentence end, and max duration."""
    chunks: List[List[Word]] = []
    cur: List[Word] = []
    for w in words:
        if cur:
            gap = w.start - cur[-1].end
            hard = w.speaker != cur[-1].speaker or gap >= pause_split
            sent = ends_sentence(cur[-1].text) and (cur[-1].end - cur[0].start) >= min_chunk_sec
            if hard or sent:
                chunks.append(cur)
                cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)

    split: List[List[Word]] = []
    for c in chunks:
        split.extend(_split_long(c, max_chunk_sec))
    merged = _merge_short(split, merge_short_sec=merge_short_sec, max_chunk_sec=max_chunk_sec)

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
