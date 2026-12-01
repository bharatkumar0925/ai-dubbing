"""
Speaker diarization and pitch/gender estimation for the video dubbing pipeline.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline

DEFAULT_DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"
DEFAULT_GENDER_F0_SPLIT = 165.0
DEFAULT_GENDER_SAMPLE_SEC = 40.0


def load_waveform_dict(wav_path: Path) -> dict:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    return {"waveform": torch.from_numpy(data.T).contiguous(), "sample_rate": int(sr)}


def extract_speaker_turns(diar_result) -> List[Tuple[float, float, str]]:
    """Normalize pyannote diarization output into `(start_sec, end_sec, speaker_label)` tuples."""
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


def estimate_gender(
    y16: np.ndarray,
    sr: int,
    spans: List[Tuple[float, float]],
    f0_split: float = DEFAULT_GENDER_F0_SPLIT,
    sample_sec: float = DEFAULT_GENDER_SAMPLE_SEC,
) -> Tuple[Optional[str], Optional[float]]:
    """Estimate speaker gender from voiced fundamental frequency (`f0`) median in Hz."""
    try:
        import librosa
    except ImportError:
        return None, None

    pieces: List[np.ndarray] = []
    total = 0
    max_samples = int(sample_sec * sr)
    for s0, s1 in sorted(spans, key=lambda x: x[0]):
        seg = y16[int(s0 * sr) : int(s1 * sr)]
        if len(seg) < int(sr * 0.3):
            continue
        pieces.append(seg)
        total += len(seg)
        if total >= max_samples:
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
    return ("female" if med > f0_split else "male"), med


def compute_speaker_profiles(
    speakers_talk: Dict[str, float],
    turns: List[Tuple[float, float, str]],
    y16: np.ndarray,
    sr: int = 16000,
    f0_split: float = DEFAULT_GENDER_F0_SPLIT,
    sample_sec: float = DEFAULT_GENDER_SAMPLE_SEC,
) -> Dict[str, dict]:
    """Build per-speaker stats (`talk`, `gender`, `f0`) from segment talk durations and turns."""
    profiles: Dict[str, dict] = {}
    for spk, talk_sec in speakers_talk.items():
        spans = [(a, b) for a, b, k in turns if k == spk]
        gender, f0 = estimate_gender(y16, sr, spans, f0_split=f0_split, sample_sec=sample_sec)
        profiles[spk] = {"talk": talk_sec, "gender": gender, "f0": f0}
    return profiles


def run_diarization(
    wav_16k: Path,
    hf_token: str,
    device: str = "cuda",
    num_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
    model_name: str = DEFAULT_DIARIZATION_MODEL,
    free_gpu_fn=None,
) -> Tuple[List[Tuple[float, float, str]], np.ndarray]:
    """
    Run pyannote speaker diarization on a mono 16kHz WAV file and release VRAM/RAM afterward.
    Returns `(turns, y16_mono_samples)`.
    """
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN is empty. Set it (and accept the pyannote model terms on Hugging Face)."
        )

    diar_pipe = Pipeline.from_pretrained(model_name, token=hf_token)
    if diar_pipe is None:
        raise RuntimeError(
            "Could not load pyannote pipeline. Check HF_TOKEN and accepted model terms."
        )

    use_cuda = device == "cuda" and torch.cuda.is_available()
    if use_cuda:
        diar_pipe.to(torch.device("cuda"))

    audio_input = load_waveform_dict(wav_16k)
    y16 = audio_input["waveform"][0].numpy().copy()

    kw = {}
    if num_speakers:
        kw["num_speakers"] = num_speakers
    if max_speakers:
        kw["max_speakers"] = max_speakers

    turns = extract_speaker_turns(diar_pipe(audio_input, **kw))

    del diar_pipe, audio_input
    if callable(free_gpu_fn):
        free_gpu_fn()

    return turns, y16
