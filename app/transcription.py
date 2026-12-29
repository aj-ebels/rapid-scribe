"""
Transcription: Parakeet/ONNX ASR model loading, cache, installed-models list, transcription worker.
"""
import contextlib
import io
import os
import queue
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.io import wavfile

from .settings import DEFAULT_TRANSCRIPTION_MODEL
from .diagnostic import chunk_id, write as diag
from .speech_detector import DIGITAL_SILENCE_RMS, SAMPLE_RATE, measure_speech
from .transcript_join import PARAGRAPH_PAUSE_SEC, repair_asr_text

# Single default: used for dropdown default and for "Install model" (recommended model).
PARAKEET_MODEL = DEFAULT_TRANSCRIPTION_MODEL
STANDARD_TRANSCRIPTION_MODEL = DEFAULT_TRANSCRIPTION_MODEL
STANDARD_MODEL_BYTES = 646_000_000  # download size, for the progress bar
_parakeet_model = None
_parakeet_model_id = None

# Repos that host both int8 and full-precision files; we only download int8 + metadata (~660 MB vs ~3 GB).
INT8_ONLY_REPOS = frozenset({
    "istupakov/parakeet-tdt-0.6b-v2-onnx",
    "istupakov/parakeet-tdt-0.6b-v3-onnx",
})
# Required files for int8-only Parakeet repos. Keep this explicit so install does not
# depend on Hugging Face's repo snapshot listing when we only need a small subset.
INT8_ONLY_FILES = [
    "config.json",
    "encoder-model.int8.onnx",
    "decoder_joint-model.int8.onnx",
    "vocab.txt",
    "nemo128.onnx",
]
# What onnx-asr needs to load the model. It brings its own nemo128.onnx, so an older
# install without that file still works.
LOAD_REQUIRED_FILES = [f for f in INT8_ONLY_FILES if f != "nemo128.onnx"]

_CLOSED_HTTP_CLIENT_ERROR = "client has been closed"
_HUB_CACHE_MISS_ERROR = "cannot find the appropriate snapshot folder"
_HUB_LOCATE_FILES_ERROR = "trying to locate the files on the hub"


def _format_size(num_bytes):
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    if num_bytes < 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{num_bytes / (1024 * 1024 * 1024):.1f} GB"


def get_transcription_model(model_id=None):
    """Load and return the ONNX ASR model. Cached per model_id."""
    global _parakeet_model, _parakeet_model_id
    model_id = model_id or PARAKEET_MODEL
    local_model_path = _get_app_model_dir(model_id) if _is_app_model_installed(model_id) else None
    cache_key = f"{model_id}|{local_model_path}" if local_model_path is not None else model_id
    if _parakeet_model is None or _parakeet_model_id != cache_key:
        if _parakeet_model is not None:
            _parakeet_model = None
            _parakeet_model_id = None
        import onnx_asr
        with _safe_stdout_stderr():
            _parakeet_model = onnx_asr.load_model(
                model_id,
                path=local_model_path,
                quantization="int8",
            )
        _parakeet_model_id = cache_key
    return _parakeet_model


def clear_transcription_model_cache():
    """Clear the cached model so the next transcription uses the currently selected model."""
    global _parakeet_model, _parakeet_model_id
    _parakeet_model = None
    _parakeet_model_id = None


@contextlib.contextmanager
def _safe_stdout_stderr():
    """
    Context manager that ensures sys.stdout and sys.stderr have a .write() method.
    In a frozen Windows GUI app they can be None, which breaks tqdm/huggingface_hub.
    """
    saved_stdout = sys.stdout
    saved_stderr = sys.stderr
    try:
        if sys.stdout is None:
            sys.stdout = io.StringIO()
        if sys.stderr is None:
            sys.stderr = io.StringIO()
        yield
    finally:
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr


def _reset_huggingface_hub_http_client():
    """Drop Hugging Face Hub's shared HTTP client so the next request gets a fresh one."""
    try:
        from huggingface_hub.utils import close_session
        close_session()
    except Exception:
        pass


def _is_closed_http_client_error(exc):
    return _CLOSED_HTTP_CLIENT_ERROR in str(exc).lower()


def _is_hub_lookup_error(exc):
    msg = str(exc).lower()
    return _HUB_CACHE_MISS_ERROR in msg or _HUB_LOCATE_FILES_ERROR in msg


def _is_retryable_download_error(exc):
    return _is_closed_http_client_error(exc) or _is_hub_lookup_error(exc)


def _format_download_error(exc):
    msg = str(exc).strip() or exc.__class__.__name__
    if _is_closed_http_client_error(exc):
        return (
            "The download connection was closed unexpectedly. "
            "Please try Download & install again. If it keeps happening, restart Rapid Scribe and check the network connection."
        )
    if _is_hub_lookup_error(exc):
        return (
            "Rapid Scribe could not reach Hugging Face to download the transcription model, "
            "and the model is not already cached on this computer. Please check the internet connection, VPN/proxy, "
            "or firewall, then try Download & install again."
        )
    return msg


def _get_app_model_root():
    """App-owned model cache used when the Hugging Face Python client is blocked."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        base = os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    return Path(base) / "Meetings" / "models"


def _get_app_model_dir(model_id):
    return _get_app_model_root() / model_id.replace("/", "--")


def _is_app_model_installed(model_id):
    if model_id not in INT8_ONLY_REPOS:
        return False
    model_dir = _get_app_model_dir(model_id)
    return model_dir.is_dir() and all((model_dir / filename).is_file() for filename in INT8_ONLY_FILES)


def _get_dir_size(path):
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except Exception:
            pass
    return total


def _direct_model_file_url(model_id, filename):
    return f"https://huggingface.co/{model_id}/resolve/main/{filename}"


def _ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def _download_url_with_powershell(url, dest):
    script = (
        "$ProgressPreference='SilentlyContinue'; "
        f"Invoke-WebRequest -Uri {_ps_quote(url)} -OutFile {_ps_quote(dest)} -UseBasicParsing"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        check=True,
        capture_output=True,
        text=True,
    )


def _download_url_with_urllib(url, dest):
    with urllib.request.urlopen(url, timeout=60) as response:
        with open(dest, "wb") as f:
            shutil.copyfileobj(response, f)


def _download_url_to_file(url, dest):
    tmp = Path(str(dest) + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        if os.name == "nt":
            try:
                _download_url_with_powershell(url, tmp)
            except Exception as e:
                diag("powershell_download_failed", url=url, error=str(e))
                _download_url_with_urllib(url, tmp)
        else:
            _download_url_with_urllib(url, tmp)
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Downloaded file is empty: {url}")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _download_int8_repo_files_to_app_dir(model_id):
    _hub_progress.clear()
    model_dir = _get_app_model_dir(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in INT8_ONLY_FILES:
        dest = model_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        diag("direct_model_file_download_start", model_id=model_id, filename=filename)
        _download_url_to_file(_direct_model_file_url(model_id, filename), dest)
        diag("direct_model_file_download_ok", model_id=model_id, filename=filename, size=dest.stat().st_size)
    if not _is_app_model_installed(model_id):
        raise RuntimeError("Direct download finished, but the local model folder is incomplete.")


_hub_progress = {}  # file name -> bytes received by the Hugging Face client


def _progress_recorder(filename):
    """A silent tqdm class, which hf_hub_download calls as the bytes of one file arrive."""
    from tqdm import tqdm

    class Recorder(tqdm):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **{**kwargs, "disable": True})

        def update(self, n=1):
            self.n += n
            # Some downloads have two bars: bytes received and bytes written. The first is ahead.
            _hub_progress[filename] = max(_hub_progress.get(filename, 0), self.n)

    return Recorder


def _download_int8_repo_files(model_id):
    from huggingface_hub import hf_hub_download

    _hub_progress.clear()
    for filename in INT8_ONLY_FILES:
        path = hf_hub_download(model_id, filename, tqdm_class=_progress_recorder(filename))
        _hub_progress[filename] = os.path.getsize(path)


def _download_transcription_model_once(model_id):
    with _safe_stdout_stderr():
        if model_id in INT8_ONLY_REPOS:
            _download_int8_repo_files(model_id)
            return

        import onnx_asr
        onnx_asr.load_model(model_id, quantization="int8")


def download_transcription_model(model_id):
    """
    Download (and briefly load) a transcription model from Hugging Face so it is cached for use.
    Does not keep the model in memory. Returns (success: bool, error_message: str | None).
    """
    last_error = None
    for attempt in range(2):
        try:
            _reset_huggingface_hub_http_client()
            _download_transcription_model_once(model_id)
            # Don't cache in our global; we only needed to trigger the download. Next get_transcription_model() will load from cache.
            clear_transcription_model_cache()
            diag("transcription_model_download_ok", model_id=model_id, attempt=attempt + 1)
            return True, None
        except Exception as e:
            last_error = e
            diag("transcription_model_download_failed", model_id=model_id, attempt=attempt + 1, error=str(e))
            if attempt == 0 and _is_retryable_download_error(e):
                continue
            break
    if model_id in INT8_ONLY_REPOS:
        try:
            diag("transcription_model_direct_download_fallback", model_id=model_id, hub_error=str(last_error))
            _download_int8_repo_files_to_app_dir(model_id)
            clear_transcription_model_cache()
            diag("transcription_model_download_ok", model_id=model_id, source="direct")
            return True, None
        except Exception as e:
            diag("transcription_model_direct_download_failed", model_id=model_id, error=str(e))
            return False, (
                "Rapid Scribe could not download the transcription model with either the Hugging Face client "
                "or the Windows downloader. This computer may be blocking app-based downloads from Hugging Face. "
                f"Last error: {_format_download_error(e)}"
            )
    return False, _format_download_error(last_error)


def _hub_model_dir(model_id):
    """Folder of the model in the Hugging Face cache. None if an interrupted download left files out."""
    from huggingface_hub import try_to_load_from_cache

    paths = [try_to_load_from_cache(model_id, f) for f in LOAD_REQUIRED_FILES]
    return Path(paths[0]).parent if all(isinstance(p, str) for p in paths) else None


def downloaded_model_bytes(model_id=STANDARD_TRANSCRIPTION_MODEL):
    """How much of a running download has arrived, whichever download method is in use."""
    return max(sum(list(_hub_progress.values())), _get_dir_size(_get_app_model_dir(model_id)))


def _installed_model_dir(model_id):
    return _get_app_model_dir(model_id) if _is_app_model_installed(model_id) else _hub_model_dir(model_id)


def is_model_installed(model_id=STANDARD_TRANSCRIPTION_MODEL):
    return _installed_model_dir(model_id) is not None


def installed_model_size(model_id=STANDARD_TRANSCRIPTION_MODEL):
    """Size on disk as text, e.g. "652.1 MB"."""
    return _format_size(_get_dir_size(_installed_model_dir(model_id)))


def uninstall_transcription_model(model_id=STANDARD_TRANSCRIPTION_MODEL):
    """Delete the model from the app folder and the Hugging Face cache. Returns (success, error_message)."""
    from huggingface_hub import scan_cache_dir
    from huggingface_hub.utils import CacheNotFound

    try:
        if _get_app_model_dir(model_id).is_dir():
            shutil.rmtree(_get_app_model_dir(model_id))
        try:
            cache = scan_cache_dir()
        except CacheNotFound:
            return True, None
        revisions = [r.commit_hash for repo in cache.repos if repo.repo_id == model_id for r in repo.revisions]
        cache.delete_revisions(*revisions).execute()
        return True, None
    except Exception as e:
        return False, str(e)


# A chunk with less speech than this is not sent to the ASR, which hallucinates on non-speech.
MIN_SPEECH_SEC = 0.3


class SpeechCheck(NamedTuple):
    keep: bool
    reason: str  # "speech", "silence" or "no_speech"
    speech_sec: float
    lead_sec: float  # quiet before the first speech
    trail_sec: float  # quiet after the last speech


def should_transcribe(mono16k: np.ndarray) -> SpeechCheck:
    """Whether one 16 kHz chunk holds enough speech to transcribe."""
    x = np.asarray(mono16k, dtype=np.float32)
    if x.size == 0 or float(np.sqrt(np.mean(x * x))) < DIGITAL_SILENCE_RMS:
        sec = x.size / SAMPLE_RATE
        return SpeechCheck(False, "silence", 0.0, sec, sec)
    speech_sec, lead_sec, trail_sec = measure_speech(x)
    keep = speech_sec >= MIN_SPEECH_SEC
    return SpeechCheck(keep, "speech" if keep else "no_speech", speech_sec, lead_sec, trail_sec)


def _read_chunk(path) -> np.ndarray:
    _sr, data = wavfile.read(path)
    return data.astype(np.float32) / 32768.0


@dataclass(frozen=True)
class EndOfRecording:
    """Queued after a recording's last chunk. The worker passes it on, so when it comes out of
    text_queue every word of that recording has already been delivered."""

    session: int


def start_transcription_subprocess(chunk_queue, text_queue, stop_event, model_id=None):
    """
    Start the transcription worker in a separate process to avoid GIL contention with
    the GUI and audio capture. Use multiprocessing.Queue for chunk_queue/text_queue
    and multiprocessing.Event for stop_event. Returns the started Process.
    """
    import multiprocessing
    proc = multiprocessing.Process(
        target=transcription_worker,
        args=(chunk_queue, text_queue, stop_event, model_id),
        daemon=True,
    )
    proc.start()
    return proc


def _backlog(chunk_queue):
    """Chunks still waiting; a growing number means transcription is falling behind."""
    try:
        return chunk_queue.qsize()
    except Exception:  # macOS multiprocessing queues do not implement qsize
        return None


def transcription_worker(chunk_queue, text_queue, stop_event, model_id=None):
    """Take WAV paths (or (path, rms)) from chunk_queue, transcribe with selected model, push text to text_queue, delete file.
    Intended to run in a subprocess (via start_transcription_subprocess) to avoid holding the GIL in the main process."""
    try:
        model = get_transcription_model(model_id or PARAKEET_MODEL)
        diag("transcription_model_loaded", model_id=model_id or PARAKEET_MODEL)
    except Exception as e:
        diag("transcription_model_load_failed", error=str(e))
        if not stop_event.is_set():
            text_queue.put_nowait(f"[Transcribe error] Model load failed: {e}\n")
        return
    quiet_sec = PARAGRAPH_PAUSE_SEC  # since the last transcribed words; a recording starts a new paragraph
    while not stop_event.is_set():
        try:
            item = chunk_queue.get(timeout=1.0)
            if isinstance(item, EndOfRecording):
                text_queue.put_nowait(item)
                quiet_sec = PARAGRAPH_PAUSE_SEC
                continue
            if isinstance(item, tuple) and item[0] == "error":
                diag("transcription_received_error", msg=item[1])
                text_queue.put_nowait(("[Error] " + item[1] + "\n"))
                continue
            path = item[0] if isinstance(item, tuple) else item
            rms = item[1] if isinstance(item, tuple) and len(item) >= 2 else None
            path_obj = Path(path)
            if not path_obj.exists():
                diag("transcription_chunk_missing", chunk=chunk_id(path))
                continue
            try:
                audio = _read_chunk(path_obj)
                keep, reason, speech_sec, lead_sec, trail_sec = should_transcribe(audio)
                if not keep:
                    quiet_sec += len(audio) / SAMPLE_RATE
                    diag(
                        "transcription_skipped_" + reason,
                        chunk=chunk_id(path),
                        rms=None if rms is None else round(rms, 6),
                        speech_sec=round(speech_sec, 2),
                    )
                    continue
                result = model.recognize(path)
                text = result if isinstance(result, str) else getattr(result, "text", str(result))
                if text and isinstance(text, str) and text.strip():
                    pause_sec = quiet_sec + lead_sec
                    quiet_sec = trail_sec
                    text = repair_asr_text(text.strip())
                    text_queue.put_nowait((text, pause_sec))
                    diag(
                        "transcription_ok",
                        chunk=chunk_id(path),
                        text_len=len(text),
                        pause=round(pause_sec, 2),
                        speech_sec=round(speech_sec, 2),
                        backlog=_backlog(chunk_queue),
                    )
                else:
                    quiet_sec += len(audio) / SAMPLE_RATE
                    diag(
                        "transcription_empty",
                        chunk=chunk_id(path),
                        speech_sec=round(speech_sec, 2),
                        backlog=_backlog(chunk_queue),
                    )
            except Exception as e:
                diag("transcription_recognize_failed", chunk=chunk_id(path), error=str(e))
                if not stop_event.is_set():
                    text_queue.put_nowait(f"[Transcribe error] {e}\n")
            finally:
                try:
                    path_obj.unlink(missing_ok=True)
                except Exception:
                    pass
        except queue.Empty:
            continue
        except Exception as e:
            diag("transcription_worker_error", error=str(e))
            if not stop_event.is_set():
                text_queue.put_nowait(f"[Transcribe error] {e}\n")
            break
