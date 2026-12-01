from hf_token import token
import gc
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from pyannote.audio import Pipeline

# Adjust import to your installed Kokoro package (`KPipeline` from `kokoro` or `KokoroPipeline` from `pykokoro`)
from kokoro import KPipeline

# ==============================================================================
# EASY CONFIG (Edit these values directly)
# ==============================================================================
INPUT_PATH = r"C:\Users\BHARAT\Desktop\output_diy_atmos.mkv"
OUTPUT_PATH = r"C:\Users\BHARAT\Desktop\output.mp4"
START_SEC: Optional[float] = 40               # Start time in seconds
END_SEC: Optional[float] = 90                 # End time in seconds (None = till end)
AUDIO_STREAM = 0                              # Which audio track of the input to use (0 = first)
token = token()
HF_TOKEN = os.environ.get("HF_TOKEN", token)
WHISPER_MODEL = "large-v3"
SOURCE_LANG: Optional[str] = None             # e.g. "ja", or None for auto-detect

# Translation: Whisper can translate ANY source language -> English by itself.
# For other target languages, set this False and pass a translator_fn to main().
TRANSLATE_TO_ENGLISH = True

KOKORO_LANG = "a"                             # Must match the DUB language: "a" US English, "b" UK English, ...
SPEAKER_VOICES: Dict[str, str] = {
    "SPEAKER_00": "af_heart",
    "SPEAKER_01": "am_adam",
}
FALLBACK_VOICES = ["af_heart", "am_adam", "bf_emma", "bm_george"]  # used for extra speakers
BG_VOLUME = 0.85                              # Music/SFX gain
MAX_SPEEDUP = 1.4                             # Max TTS speed-up to fit a segment's time slot
WORK_DIR = Path("dub_temp")
SR = 24000                                    # Kokoro output sample rate
# ==============================================================================

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


@dataclass
class SegmentItem:
    start: float
    end: float
    speaker: str
    text: str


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
    """Load WAV into {'waveform': (channels, time) float32 tensor, 'sample_rate': int}."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T).contiguous()
    return {"waveform": waveform, "sample_rate": int(sr)}


def cut_clip_and_wavs(
    input_path: Path,
    clip_video: Optional[Path],
    clip_src_wav: Path,
    wav_16k: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> float:
    """
    Cut [start_sec, end_sec] from the input.
    - clip_video: video-only trimmed clip (None for audio-only inputs)
    - clip_src_wav: 44.1k stereo WAV (for stem separation)
    - wav_16k: 16k mono WAV (for diarization + ASR)
    Returns clip duration in seconds.
    """
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    # -ss BEFORE -i (fast seek, still frame-accurate because we re-encode);
    # use -t (duration) instead of -to, which is ambiguous when combined with -ss.
    pre: List[str] = []
    post: List[str] = []
    if start_sec is not None and start_sec > 0:
        pre += ["-ss", str(start_sec)]
    if end_sec is not None:
        post += ["-t", str(end_sec - (start_sec or 0))]

    if clip_video is not None:
        run_ffmpeg([
            *pre, "-i", str(input_path), *post,
            "-map", "0:v:0", "-an",
            "-c:v", "libx264", "-crf", "18", "-preset", "fast",
            "-pix_fmt", "yuv420p",
            str(clip_video),
        ])

    # Take the chosen audio track straight from the source, downmixed to stereo
    run_ffmpeg([
        *pre, "-i", str(input_path), *post,
        "-map", f"0:a:{AUDIO_STREAM}", "-vn",
        "-ac", "2", "-ar", "44100", "-f", "wav", str(clip_src_wav),
    ])

    run_ffmpeg(["-i", str(clip_src_wav), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_16k)])

    return float(sf.info(str(wav_16k)).duration)


def separate_music_sfx(clip_src_wav: Path, bg_wav: Path, duration: float) -> None:
    """
    Extract the instrumental (music + SFX) stem. If separation fails, write SILENCE
    as the bed (NOT the original audio, which would play the original voices under the dub).
    """
    stem_dir = WORK_DIR / "stems"
    stem_dir.mkdir(parents=True, exist_ok=True)

    try:
        from audio_separator.separator import Separator  # type: ignore

        sep = Separator(output_dir=str(stem_dir))
        sep.load_model()
        outputs = sep.separate(str(clip_src_wav))
        del sep          # release the Roformer model from VRAM before Whisper loads
        free_gpu()

        def resolve(f: str) -> Path:
            p = Path(f)
            for cand in (p, stem_dir / p, stem_dir / p.name):
                if cand.exists():
                    return cand
            return p

        instrumental = next(
            (resolve(f) for f in outputs if "instrumental" in str(f).lower() or "no_vocals" in str(f).lower()),
            None,
        )
        if instrumental is not None and instrumental.exists():
            run_ffmpeg(["-i", str(instrumental), "-ac", "2", "-ar", str(SR), "-f", "wav", str(bg_wav)])
            return
        print("[warn] Instrumental stem not found in separator output; using silent background.")
    except Exception as e:
        print(f"[warn] Stem separation failed ({e}); using silent background.")

    sf.write(str(bg_wav), np.zeros((int(duration * SR), 2), dtype=np.float32), SR)


def extract_speaker_turns(diar_result) -> List[Tuple[float, float, str]]:
    """Extract (start, end, speaker) turns from DiarizeOutput or Annotation."""
    if hasattr(diar_result, "itertracks"):
        annotation = diar_result
    elif hasattr(diar_result, "speaker_diarization"):
        annotation = diar_result.speaker_diarization
    elif isinstance(diar_result, tuple) and len(diar_result) > 0:
        annotation = diar_result[0]
    else:
        raise TypeError(f"Unsupported diarization output type: {type(diar_result)}")

    return [
        (float(turn.start), float(turn.end), str(speaker))
        for turn, _, speaker in annotation.itertracks(yield_label=True)
    ]


def diarize_and_transcribe(
    wav_16k: Path,
    hf_token: str,
    translator_fn: Optional[Callable[[str], str]] = None,
) -> List[SegmentItem]:
    if not hf_token:
        raise RuntimeError("HF_TOKEN is empty. Set it (and accept the pyannote model terms on Hugging Face).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"

    diar_pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    if diar_pipe is None:
        raise RuntimeError("Could not load the pyannote pipeline. Check HF_TOKEN and that you accepted the model terms.")
    if device == "cuda":
        diar_pipe.to(torch.device("cuda"))

    audio_input = load_waveform_dict(wav_16k)
    turns = extract_speaker_turns(diar_pipe(audio_input))

    del diar_pipe, audio_input
    free_gpu()

    task = "translate" if TRANSLATE_TO_ENGLISH else "transcribe"

    def run_whisper(dev: str, ctype: str):
        model = WhisperModel(WHISPER_MODEL, device=dev, compute_type=ctype)
        try:
            segs, inf = model.transcribe(str(wav_16k), language=SOURCE_LANG, task=task, vad_filter=True)
            return list(segs), inf  # materialize here: the generator is lazy and OOMs surface while iterating
        finally:
            del model
            free_gpu()

    try:
        # int8_float16 uses far less VRAM than float16 with negligible quality loss
        raw_segs, info = run_whisper(device, "int8_float16" if device == "cuda" else "int8")
    except RuntimeError as e:
        if "out of memory" not in str(e).lower():
            raise
        print("[warn] GPU out of memory; retrying Whisper on CPU (slower).")
        free_gpu()
        raw_segs, info = run_whisper("cpu", "int8")
    print(f"[info] detected language: {info.language} (p={info.language_probability:.2f}), task={task}")

    items: List[SegmentItem] = []
    for seg in raw_segs:
        txt = seg.text.strip()
        if not txt:
            continue

        best_spk, best_ov = "SPEAKER_00", 0.0
        for s0, s1, spk in turns:
            ov = max(0.0, min(seg.end, s1) - max(seg.start, s0))
            if ov > best_ov:
                best_ov, best_spk = ov, spk

        if translator_fn:
            txt = translator_fn(txt).strip()
        items.append(SegmentItem(start=float(seg.start), end=float(seg.end), speaker=best_spk, text=txt))

    return items


def synth(tts: KPipeline, text: str, voice: str, speed: float) -> np.ndarray:
    chunks = []
    for _, _, audio in tts(text, voice=voice, speed=speed):
        if audio is None:
            continue
        if hasattr(audio, "detach"):  # torch tensor
            audio = audio.detach().cpu().numpy()
        a = np.asarray(audio, dtype=np.float32).reshape(-1)
        if a.size:
            chunks.append(a)
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def build_voice_track(items: List[SegmentItem], duration: float, voice_wav: Path) -> None:
    tts = KPipeline(lang_code=KOKORO_LANG)
    track = np.zeros(int(np.ceil(duration * SR)), dtype=np.float32)

    # Give every speaker a voice (configured ones first, then fallbacks in order of appearance)
    voice_map = dict(SPEAKER_VOICES)
    spare = [v for v in FALLBACK_VOICES if v not in voice_map.values()] or FALLBACK_VOICES
    for it in items:
        if it.speaker not in voice_map:
            voice_map[it.speaker] = spare[len(voice_map) % len(spare)]

    for idx, seg in enumerate(items):
        voice = voice_map[seg.speaker]
        clip = synth(tts, seg.text, voice, 1.0)
        if clip.size == 0:
            continue

        i0 = max(0, min(len(track) - 1, int(seg.start * SR)))
        slot = max(1, int((seg.end - seg.start) * SR))

        # Too long for its slot -> regenerate faster (keeps pitch, unlike resampling)
        if len(clip) > slot * 1.05:
            speed = min(MAX_SPEEDUP, len(clip) / slot)
            clip = synth(tts, seg.text, voice, speed)

        # Never run into the next segment: allow up to the next segment's start
        next_start = int(items[idx + 1].start * SR) if idx + 1 < len(items) else len(track)
        max_len = max(slot, next_start - i0)
        if len(clip) > max_len:
            clip = clip[:max_len].copy()
            fade = min(len(clip), int(0.02 * SR))
            clip[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        i1 = min(len(track), i0 + len(clip))
        track[i0:i1] += clip[: i1 - i0]  # add (not max) so overlaps mix properly

    sf.write(str(voice_wav), track, SR)


def mix_and_mux_final(
    clip_video: Optional[Path],
    bg_wav: Path,
    voice_wav: Path,
    output_path: Path,
) -> None:
    """Mix music/SFX bed + dubbed voice (centered), then mux with the trimmed video."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mixed_wav = WORK_DIR / "final_mix_24k.wav"

    bg, sr_bg = sf.read(str(bg_wav), dtype="float32", always_2d=True)
    vx, sr_vx = sf.read(str(voice_wav), dtype="float32", always_2d=True)
    assert sr_bg == sr_vx, "Sample rates must match before mixing"

    # Voice is mono -> duplicate to both channels (previously it only landed in the left channel)
    if vx.shape[1] == 1:
        vx = np.repeat(vx, 2, axis=1)
    if bg.shape[1] == 1:
        bg = np.repeat(bg, 2, axis=1)

    n = max(len(bg), len(vx))
    bg_pad = np.zeros((n, 2), dtype=np.float32)
    vx_pad = np.zeros((n, 2), dtype=np.float32)
    bg_pad[: len(bg)] = bg[:, :2] * BG_VOLUME
    vx_pad[: len(vx)] = vx[:, :2]

    mix = bg_pad + vx_pad
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.98:  # normalize instead of hard-clipping
        mix *= 0.98 / peak
    sf.write(str(mixed_wav), mix, sr_bg)

    if clip_video is not None:
        run_ffmpeg([
            "-i", str(clip_video),
            "-i", str(mixed_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(output_path),
        ])
    else:
        run_ffmpeg(["-i", str(mixed_wav), "-c:a", "aac", "-b:a", "192k", str(output_path)])


def main(translator_fn: Optional[Callable[[str], str]] = None) -> None:
    in_p = Path(INPUT_PATH)
    out_p = Path(OUTPUT_PATH)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    is_video = in_p.suffix.lower() in VIDEO_EXTS
    clip_video = WORK_DIR / "clip_video.mp4" if is_video else None
    clip_src_wav = WORK_DIR / "clip_src_44k.wav"
    wav_16k = WORK_DIR / "clip_16k.wav"
    bg_wav = WORK_DIR / "music_sfx_bed.wav"
    voice_wav = WORK_DIR / "dubbed_voice.wav"

    duration = cut_clip_and_wavs(in_p, clip_video, clip_src_wav, wav_16k, START_SEC, END_SEC)
    separate_music_sfx(clip_src_wav, bg_wav, duration)
    items = diarize_and_transcribe(wav_16k, HF_TOKEN, translator_fn=translator_fn)
    if not items:
        raise RuntimeError("No speech segments found in the selected range.")
    build_voice_track(items, duration, voice_wav)
    mix_and_mux_final(clip_video, bg_wav, voice_wav, out_p)
    print(f"Done -> {out_p}")


if __name__ == "__main__":
    main()
