"""
Offline batch text translation with `gemma4:e4b` via a local Ollama server.
Features:
  - Configurable batch size (default 25) with smart tail-merging (e.g., 30-35 remaining lines run in 1 batch)
  - Sliding previous-context window (default 5 lines; sends `None` on the first batch)
  - Pure Devanagari enforcement for Hindi + automatic single-line fallback if a batch drops an ID
  - Saves raw and cleaned translations to `dub_temp/translations_log.json`
"""

import atexit
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple
import ollama
import requests

DEFAULT_MODEL = "gemma4:e4b"
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LOG_PATH = Path("dub_temp") / "translations_log.json"

DEFAULT_BATCH_SIZE = 25
DEFAULT_BATCH_SLACK = DEFAULT_BATCH_SIZE//2   # If <= batch_size + batch_slack lines remain (e.g. 25 + 12 = 37), merge into 1 batch
DEFAULT_CONTEXT_LINES = 5

CODE_TO_LANGUAGE: Dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "ar": "Arabic",
    "tr": "Turkish",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "sv": "Swedish",
    "id": "Indonesian",
    "vi": "Vietnamese",
    "th": "Thai",
    "fa": "Persian",
    "he": "Hebrew",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "mr": "Marathi",
    "ur": "Urdu",
    "pa": "Punjabi",
    "gu": "Gujarati",
    "kn": "Kannada",
    "ml": "Malayalam",
    "ne": "Nepali",
}

SYSTEM_PROMPT_PATH = Path(__file__).with_name("system.md")

FALLBACK_SYSTEM_PROMPT = (
    "<role>\n"
    "You are an expert translator with native-level ability to speak, read, write, and translate "
    "between **{source_lang}** and **{target_lang}**.\n"
    "</role>\n\n"
    "<task>\n"
    "Translate spoken dialogue lines from **{source_lang}** into **{target_lang}** for dubbing.\n"
    "</task>\n\n"
    "<rules>\n"
    "1. Use natural, casual, everyday spoken **{target_lang}**.\n"
    "2. If target is Hindi, always use Devanagari script (देवनागरी), never Hinglish.\n"
    "3. Use <previous_context> only for continuity; do not re-translate it.\n"
    "4. Keep line lengths close to the original.\n"
    "5. Output ONLY <translations><line id=\"...\">...</line></translations> matching every input id.\n"
    "</rules>"
)

_LINE_TAG_RE = re.compile(
    r'<\s*line\b[^>]*\bid\s*=\s*["\']?(\d+)["\']?[^>]*>(.*?)<\s*/\s*line\s*>',
    flags=re.DOTALL | re.IGNORECASE,
)
_TRANSLATION_BLOCK_RE = re.compile(
    r"<\s*translation\b[^>]*>(.*?)<\s*/\s*translation\s*>",
    flags=re.DOTALL | re.IGNORECASE,
)
_ANY_WRAPPER_TAG_RE = re.compile(
    r"</?\s*(?:translations?|line)\b[^>]*>",
    flags=re.IGNORECASE,
)
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*|\s*```", flags=re.MULTILINE)
_LEADING_LABEL_RE = re.compile(
    r"^(?:translation|translated\s*(?:line|text)?|output|dub)\s*:\s*",
    flags=re.IGNORECASE,
)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_server_proc: Optional[subprocess.Popen] = None


def _is_ollama_up(base_url: str, timeout: float = 1.5) -> bool:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return r.status_code == 200
    except requests.RequestException:
        return False


def _stop_spawned_server() -> None:
    global _server_proc
    if _server_proc is not None and _server_proc.poll() is None:
        _server_proc.terminate()
        try:
            _server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _server_proc.kill()
    _server_proc = None


def ensure_ollama_running(base_url: str = OLLAMA_BASE_URL, wait_sec: float = 15.0) -> None:
    """Ensure Ollama server is reachable; start `ollama serve` automatically if not."""
    global _server_proc
    url = base_url.rstrip("/")
    if _is_ollama_up(url):
        return

    ollama_exe = shutil.which("ollama")
    if not ollama_exe:
        default_win = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
        if default_win.exists():
            ollama_exe = str(default_win)

    if not ollama_exe:
        raise RuntimeError(
            f"Ollama is not running at {url} and `ollama` executable was not found in PATH."
        )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _server_proc = subprocess.Popen(
        [ollama_exe, "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    atexit.register(_stop_spawned_server)

    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        if _is_ollama_up(url):
            return
        time.sleep(0.3)

    raise RuntimeError(f"Started `ollama serve`, but {url} did not respond within {wait_sec}s.")


def resolve_language_name(code_or_name: str) -> str:
    cleaned = code_or_name.strip()
    if not cleaned:
        return "auto-detected language"
    if "_" in cleaned:
        prefix = cleaned.split("_", 1)[0].lower()
        if prefix in CODE_TO_LANGUAGE:
            return CODE_TO_LANGUAGE[prefix]
    base = cleaned.split("-", 1)[0].lower()
    return CODE_TO_LANGUAGE.get(base, cleaned)


def build_dubbing_system_prompt(source_lang: str, target_lang: str) -> str:
    src_name = resolve_language_name(source_lang)
    tgt_name = resolve_language_name(target_lang)
    template = (
        SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        if SYSTEM_PROMPT_PATH.exists()
        else FALLBACK_SYSTEM_PROMPT
    )
    return (
        template.replace("{source_lang}", src_name)
        .replace("{target_lang}", tgt_name)
        .strip()
    )


def plan_batches(
    total_items: int,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_slack: int = DEFAULT_BATCH_SLACK,
) -> List[Tuple[int, int]]:
    """
    Split `total_items` into `(start, end)` ranges.
    If the remaining items fit within `batch_size + batch_slack`, merge them into the current
    final batch instead of spawning a tiny leftover batch.
    """
    if total_items <= 0:
        return []
    size = max(1, batch_size)
    slack = max(0, batch_slack)

    ranges: List[Tuple[int, int]] = []
    pos = 0
    while pos < total_items:
        remaining = total_items - pos
        if remaining <= size + slack:
            ranges.append((pos, total_items))
            break
        ranges.append((pos, pos + size))
        pos += size
    return ranges


def _clean_single_line(raw: str, fallback: str) -> str:
    text = html.unescape((raw or "").strip())
    if not text:
        return fallback

    m = _TRANSLATION_BLOCK_RE.search(text)
    if m:
        text = m.group(1).strip()
    else:
        text = _ANY_WRAPPER_TAG_RE.sub("", text).strip()

    text = _CODE_FENCE_RE.sub("", text).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join(lines).strip()
    text = _LEADING_LABEL_RE.sub("", text).strip()

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()

    return text or fallback


def _looks_like_hinglish(text: str) -> bool:
    latin_count = len(_LATIN_RE.findall(text))
    devanagari_count = len(_DEVANAGARI_RE.findall(text))
    return latin_count >= 8 and devanagari_count == 0


def _save_translations_json(log_path: Path, payload: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class OllamaTranslator:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = 600.0,
        temperature: float = 0.6,
        auto_start: bool = True,
        log_path: Optional[Path] = DEFAULT_LOG_PATH,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.auto_start = auto_start
        self.log_path = Path(log_path) if log_path is not None else None
        self.client = ollama.Client(host=self.base_url, timeout=self.timeout)

    def _chat(self, system_prompt: str, user_prompt: str, keep_alive: str, temp: Optional[float] = None) -> str:
        try:
            resp = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                stream=False,
                keep_alive=keep_alive,
                options={"temperature": self.temperature if temp is None else temp},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Translation failed. Is Ollama running at {self.base_url} and is '{self.model_name}' pulled? ({exc})"
            ) from exc

        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        if isinstance(msg, dict):
            return (msg.get("content") or "").strip()
        if msg is not None:
            return (getattr(msg, "content", "") or "").strip()
        return ""

    def _build_context_block(
        self,
        history: List[Tuple[str, str]],
        context_lines: int,
    ) -> str:
        if context_lines <= 0 or not history:
            return "<previous_context>\nNone\n</previous_context>"

        recent = history[-context_lines:]
        rows = ["<previous_context>"]
        for idx, (src, tgt) in enumerate(recent, start=1):
            rows.append(
                f'<ctx n="{idx}"><src>{html.escape(src)}</src><tgt>{html.escape(tgt)}</tgt></ctx>'
            )
        rows.append("</previous_context>")
        return "\n".join(rows)

    def _translate_single_fallback(
        self,
        line_id: int,
        text: str,
        src_name: str,
        tgt_name: str,
        context_block: str,
        system_prompt: str,
        keep_alive: str,
    ) -> Tuple[str, str]:
        cleaned = text.strip()
        if not cleaned:
            return "", ""

        user_prompt = (
            f'<input source_lang="{src_name}" target_lang="{tgt_name}">\n'
            f"{context_block}\n"
            f"<lines_to_translate>\n"
            f'<line id="{line_id}" chars="{len(cleaned)}">{html.escape(cleaned)}</line>\n'
            f"</lines_to_translate>\n"
            f"</input>"
        )
        raw = self._chat(system_prompt, user_prompt, keep_alive=keep_alive)
        matches = dict(_LINE_TAG_RE.findall(raw))
        extracted = matches.get(str(line_id), raw)
        clean_out = _clean_single_line(extracted, fallback=cleaned)

        if tgt_name == "Hindi" and _looks_like_hinglish(clean_out):
            strict_prompt = (
                user_prompt
                + "\nIMPORTANT: Write the translation strictly in Hindi Devanagari script (देवनागरी), NOT Hinglish."
            )
            raw_retry = self._chat(system_prompt, strict_prompt, keep_alive=keep_alive, temp=0.25)
            matches_retry = dict(_LINE_TAG_RE.findall(raw_retry))
            clean_retry = _clean_single_line(matches_retry.get(str(line_id), raw_retry), fallback=clean_out)
            if _DEVANAGARI_RE.search(clean_retry):
                return raw_retry, clean_retry

        return raw, clean_out

    def _translate_batch(
        self,
        batch_items: List[Tuple[int, str]],
        src_name: str,
        tgt_name: str,
        history: List[Tuple[str, str]],
        context_lines: int,
        system_prompt: str,
        keep_alive: str,
    ) -> Tuple[str, Dict[int, str], List[int]]:
        """
        Translate a batch of `(global_index, source_text)` pairs.
        Returns `(raw_batch_response, {global_index: clean_text}, fallback_indices)`.
        """
        context_block = self._build_context_block(history, context_lines)
        non_empty = [(idx, txt.strip()) for idx, txt in batch_items if txt.strip()]
        results: Dict[int, str] = {idx: "" for idx, txt in batch_items if not txt.strip()}
        fallback_ids: List[int] = []

        if not non_empty:
            return "", results, fallback_ids

        lines_xml = "\n".join(
            f'<line id="{idx}" chars="{len(txt)}">{html.escape(txt)}</line>'
            for idx, txt in non_empty
        )
        user_prompt = (
            f'<input source_lang="{src_name}" target_lang="{tgt_name}">\n'
            f"{context_block}\n"
            f"<lines_to_translate>\n"
            f"{lines_xml}\n"
            f"</lines_to_translate>\n"
            f"</input>"
        )

        raw_response = self._chat(system_prompt, user_prompt, keep_alive=keep_alive)
        parsed_map = {int(k): v for k, v in _LINE_TAG_RE.findall(raw_response)}

        local_history = list(history)
        for pos, (idx, src_txt) in enumerate(non_empty):
            is_very_last = pos == len(non_empty) - 1
            sub_keep_alive = keep_alive if is_very_last else "5m"

            if idx in parsed_map:
                clean_txt = _clean_single_line(parsed_map[idx], fallback=src_txt)
                if tgt_name == "Hindi" and _looks_like_hinglish(clean_txt):
                    fallback_ids.append(idx)
                    _, clean_txt = self._translate_single_fallback(
                        line_id=idx,
                        text=src_txt,
                        src_name=src_name,
                        tgt_name=tgt_name,
                        context_block=self._build_context_block(local_history, context_lines),
                        system_prompt=system_prompt,
                        keep_alive=sub_keep_alive,
                    )
            else:
                # Model skipped or misnumbered this ID -> recover cleanly line-by-line
                fallback_ids.append(idx)
                _, clean_txt = self._translate_single_fallback(
                    line_id=idx,
                    text=src_txt,
                    src_name=src_name,
                    tgt_name=tgt_name,
                    context_block=self._build_context_block(local_history, context_lines),
                    system_prompt=system_prompt,
                    keep_alive=sub_keep_alive,
                )

            results[idx] = clean_txt
            local_history.append((src_txt, clean_txt))

        return raw_response, results, fallback_ids

    def translate(
        self,
        texts: List[str],
        source_lang: str,
        target_lang: str,
        batch_size: int = DEFAULT_BATCH_SIZE,
        batch_slack: int = DEFAULT_BATCH_SLACK,
        context_lines: int = DEFAULT_CONTEXT_LINES,
        unload_after: bool = False,
        log_path: Optional[Path] = None,
    ) -> List[str]:
        if not texts:
            return []

        if self.auto_start:
            ensure_ollama_running(self.base_url)

        src_name = resolve_language_name(source_lang)
        tgt_name = resolve_language_name(target_lang)
        target_log = Path(log_path) if log_path is not None else self.log_path

        if src_name.lower() == tgt_name.lower() and source_lang.strip().lower() != "auto":
            return [t.strip() for t in texts]

        system_prompt = build_dubbing_system_prompt(source_lang, target_lang)
        batch_ranges = plan_batches(len(texts), batch_size=batch_size, batch_slack=batch_slack)

        clean_outputs: List[str] = [""] * len(texts)
        history: List[Tuple[str, str]] = []
        batch_logs: List[Dict[str, Any]] = []
        entry_logs: List[Dict[str, Any]] = []

        for b_idx, (start, end) in enumerate(batch_ranges):
            is_last_batch = b_idx == len(batch_ranges) - 1
            keep_alive = "0" if (unload_after and is_last_batch) else "5m"
            batch_items = [(i, texts[i]) for i in range(start, end)]
            ctx_used = [
                {"source_text": s, "clean_translation": t}
                for s, t in (history[-context_lines:] if context_lines > 0 else [])
            ]

            raw_batch, batch_clean_map, fallback_ids = self._translate_batch(
                batch_items=batch_items,
                src_name=src_name,
                tgt_name=tgt_name,
                history=history,
                context_lines=context_lines,
                system_prompt=system_prompt,
                keep_alive=keep_alive,
            )

            batch_logs.append(
                {
                    "batch_index": b_idx,
                    "start_index": start,
                    "end_index": end - 1,
                    "count": end - start,
                    "context_used": ctx_used if ctx_used else None,
                    "fallback_line_ids": fallback_ids,
                    "raw_batch_response": raw_batch,
                }
            )

            for i in range(start, end):
                src_clean = texts[i].strip()
                tgt_clean = batch_clean_map[i]
                clean_outputs[i] = tgt_clean
                if src_clean:
                    history.append((src_clean, tgt_clean))
                entry_logs.append(
                    {
                        "index": i,
                        "batch_index": b_idx,
                        "source_text": src_clean,
                        "source_chars": len(src_clean),
                        "clean_translation": tgt_clean,
                        "clean_chars": len(tgt_clean),
                        "used_single_line_fallback": i in fallback_ids,
                    }
                )

        if target_log is not None:
            _save_translations_json(
                target_log,
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "model": self.model_name,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "batch_size": batch_size,
                    "batch_slack": batch_slack,
                    "context_lines": context_lines,
                    "total_lines": len(texts),
                    "total_batches": len(batch_ranges),
                    "batches": batch_logs,
                    "entries": entry_logs,
                },
            )

        return clean_outputs

    def unload(self) -> None:
        try:
            self.client.chat(
                model=self.model_name,
                messages=[],
                stream=False,
                keep_alive="0",
            )
        except Exception:
            pass


_translator: Optional[OllamaTranslator] = None
_translator_key: Optional[tuple] = None


def translate_texts(
    texts: List[str],
    source_lang: str = "auto",
    target_lang: str = "en",
    model_name: str = DEFAULT_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    temperature: float = 0.4,
    batch_size: int = DEFAULT_BATCH_SIZE,
    batch_slack: int = DEFAULT_BATCH_SLACK,
    context_lines: int = DEFAULT_CONTEXT_LINES,
    unload: bool = True,
    auto_start: bool = True,
    log_path: Optional[Path] = DEFAULT_LOG_PATH,
) -> List[str]:
    """
    Translate `texts` in batches with sliding previous context (`None` on batch 0).
    Default: `batch_size=25`, `batch_slack=12` (so 30-37 remaining lines run in 1 batch), `context_lines=5`.
    """
    global _translator, _translator_key
    resolved_log = Path(log_path) if log_path is not None else None
    key = (model_name, base_url, temperature, auto_start, str(resolved_log))
    if _translator is None or _translator_key != key:
        unload_translator()
        _translator = OllamaTranslator(
            model_name=model_name,
            base_url=base_url,
            temperature=temperature,
            auto_start=auto_start,
            log_path=resolved_log,
        )
        _translator_key = key

    try:
        return _translator.translate(
            texts=texts,
            source_lang=source_lang,
            target_lang=target_lang,
            batch_size=batch_size,
            batch_slack=batch_slack,
            context_lines=context_lines,
            unload_after=unload,
            log_path=resolved_log,
        )
    finally:
        if unload:
            unload_translator()


def unload_translator() -> None:
    global _translator, _translator_key
    if _translator is not None:
        _translator.unload()
    _translator, _translator_key = None, None


if __name__ == "__main__":
    sample_lines = [
        "Marketing when done completely and holistically is a multiplier on all your other",
        "business processes. During my 35 years in business, I built one of the most successful marketing agencies",
        "in Asia. I sold that company to PwC for more money than I'll ever need. I am one of the best in",
        "the world at marketing, but the genius I'm about to introduce you to is even better than me.",
    ]
    translated = translate_texts(
        sample_lines,
        source_lang="en",
        target_lang="hi",
        batch_size=25,
        batch_slack=12,
        context_lines=5,
        unload=True,
    )
    for src, dst in zip(sample_lines, translated):
        print(f"EN [{len(src)}]: {src}")
        print(f"HI [{len(dst)}]: {dst}\n")
