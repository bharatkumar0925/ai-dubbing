"""
Isolated speech-to-text transcription module using `faster-whisper` with word timestamps.
Runs Whisper inside a dedicated subprocess with clean CUDA/cuDNN DLL paths and
automatic GPU -> CPU fallbacks to prevent `0xC0000409` or cuDNN symbol errors on Windows.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

DEFAULT_WHISPER_MODEL = "large-v3"
DEFAULT_WHISPER_BATCH = 4


class WhisperWord:
    def __init__(self, start: float, end: float, word: str):
        self.start = float(start)
        self.end = float(end)
        self.word = str(word)


class WhisperSegment:
    def __init__(self, start: float, end: float, text: str, words: List[WhisperWord]):
        self.start = float(start)
        self.end = float(end)
        self.text = str(text)
        self.words = words


class WhisperInfo:
    def __init__(self, language: str, language_probability: float):
        self.language = str(language)
        self.language_probability = float(language_probability)


def register_cuda_dll_dirs(torch_module=None) -> None:
    """Ensure PyTorch and pip-installed NVIDIA cuDNN/cuBLAS DLL directories are discoverable."""
    candidates: List[Path] = []
    if torch_module is not None and hasattr(torch_module, "__file__"):
        torch_lib = Path(torch_module.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            candidates.append(torch_lib)

    for sp in sys.path:
        p = Path(sp)
        if not p.is_dir():
            continue
        nvidia_root = p / "nvidia"
        if nvidia_root.is_dir():
            for pkg_bin in nvidia_root.glob("*/bin"):
                if pkg_bin.is_dir():
                    candidates.append(pkg_bin)

    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for d in reversed(candidates):
        s = str(d)
        if s not in path_parts:
            path_parts.insert(0, s)
        if hasattr(os, "add_dll_directory") and d.is_dir():
            try:
                os.add_dll_directory(s)
            except OSError:
                pass
    os.environ["PATH"] = os.pathsep.join(path_parts)


def transcribe_audio(
    wav_16k: Path,
    work_dir: Path,
    device: str = "cuda",
    model_name: str = DEFAULT_WHISPER_MODEL,
    source_lang: Optional[str] = None,
    batch_size: int = DEFAULT_WHISPER_BATCH,
    torch_module=None,
    free_gpu_fn: Optional[Callable[[], None]] = None,
) -> Tuple[List[WhisperSegment], WhisperInfo]:
    """
    Transcribe `wav_16k` in a fresh Python subprocess with word timestamps.
    Returns `(segments, info)`.
    """
    register_cuda_dll_dirs(torch_module=torch_module)
    work_dir.mkdir(parents=True, exist_ok=True)
    payload_file = work_dir / "_whisper_segs.npz"
    if payload_file.exists():
        payload_file.unlink()

    worker_code = f"""
import json
from pathlib import Path
import sys
import numpy as np
from faster_whisper import WhisperModel

try:
    from faster_whisper import BatchedInferencePipeline
except ImportError:
    BatchedInferencePipeline = None

wav = Path({str(Path(wav_16k))!r})
out_npz = Path({str(payload_file)!r})
model_name = {model_name!r}
src_lang = {source_lang!r}
batch_cfg = {int(batch_size)}
pref_dev = {device!r}

attempts = []
if pref_dev == "cuda":
    if batch_cfg > 1 and BatchedInferencePipeline is not None:
        attempts.append(("cuda", "int8_float16", batch_cfg))
    attempts.append(("cuda", "int8_float16", 1))
attempts.append(("cpu", "int8", 1))

last_err = None
for dev, ctype, bsz in attempts:
    try:
        model = WhisperModel(model_name, device=dev, compute_type=ctype)
        if bsz > 1 and BatchedInferencePipeline is not None:
            pipe = BatchedInferencePipeline(model=model)
            segs_gen, info = pipe.transcribe(
                str(wav),
                batch_size=bsz,
                language=src_lang,
                task="transcribe",
                word_timestamps=True,
            )
            segs_list = list(segs_gen)
            if segs_list and not any(getattr(s, "words", None) for s in segs_list):
                continue
        else:
            segs_gen, info = model.transcribe(
                str(wav),
                language=src_lang,
                task="transcribe",
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={{"min_silence_duration_ms": 300}},
                condition_on_previous_text=False,
            )
            segs_list = list(segs_gen)

        starts, ends, texts = [], [], []
        w_starts, w_ends, w_words, w_seg_idx = [], [], [], []
        for idx, s in enumerate(segs_list):
            starts.append(float(s.start))
            ends.append(float(s.end))
            texts.append(s.text or "")
            for w in getattr(s, "words", None) or []:
                w_starts.append(float(w.start))
                w_ends.append(float(w.end))
                w_words.append(w.word or "")
                w_seg_idx.append(idx)

        np.savez(
            out_npz,
            starts=np.array(starts, dtype=np.float64),
            ends=np.array(ends, dtype=np.float64),
            texts=np.array(texts, dtype=object),
            w_starts=np.array(w_starts, dtype=np.float64),
            w_ends=np.array(w_ends, dtype=np.float64),
            w_words=np.array(w_words, dtype=object),
            w_seg_idx=np.array(w_seg_idx, dtype=np.int64),
            meta=json.dumps({{
                "language": info.language,
                "language_probability": float(info.language_probability),
            }}),
        )
        print(f"[whisper] succeeded on {{dev}}/{{ctype}} (batch={{bsz}})")
        sys.exit(0)
    except Exception as exc:
        last_err = exc
        print(f"[whisper-warn] {{dev}}/{{ctype}}/batch={{bsz}} failed: {{exc}}")

print(f"[whisper-err] all attempts failed: {{last_err}}")
sys.exit(1)
"""
    try:
        proc = subprocess.run([sys.executable, "-c", worker_code], capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout.strip())
        if proc.returncode != 0 or not payload_file.exists():
            raise RuntimeError(f"Whisper subprocess failed:\n{proc.stderr}")

        with np.load(payload_file, allow_pickle=True) as data:
            meta = json.loads(str(data["meta"]))
            starts = data["starts"]
            ends = data["ends"]
            texts = data["texts"]
            w_starts = data["w_starts"]
            w_ends = data["w_ends"]
            w_words = data["w_words"]
            w_seg_idx = data["w_seg_idx"]

        words_by_seg: Dict[int, List[WhisperWord]] = {}
        for ws, we, ww, s_idx in zip(w_starts, w_ends, w_words, w_seg_idx):
            words_by_seg.setdefault(int(s_idx), []).append(
                WhisperWord(float(ws), float(we), str(ww))
            )

        segs = [
            WhisperSegment(float(st), float(en), str(tx), words_by_seg.get(i, []))
            for i, (st, en, tx) in enumerate(zip(starts, ends, texts))
        ]
        info = WhisperInfo(
            language=str(meta.get("language", "unknown")),
            language_probability=float(meta.get("language_probability", 0.0)),
        )
        return segs, info
    finally:
        if payload_file.exists():
            try:
                payload_file.unlink()
            except OSError:
                pass
        if callable(free_gpu_fn):
            free_gpu_fn()
