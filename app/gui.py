"""
GUI and app controller: CustomTkinter window, tabs, start/stop recording, prompts dialog.
"""
import copy
import math
import multiprocessing
import sys
import queue
import threading
import time
import webbrowser
from datetime import date, datetime
from pathlib import Path

import numpy as np
import customtkinter as ctk
import sounddevice as sd
from tkinter import messagebox, filedialog, Canvas, Scrollbar, Toplevel, Label as TkLabel, simpledialog, PhotoImage

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

from . import __version__ as app_version
from .settings import load_settings, save_settings, AUDIO_MODE_DEFAULT, AUDIO_MODE_LOOPBACK, AUDIO_MODE_MEETING
from .discreet_mode import (
    is_discreet,
    pulse_allowed,
    should_refresh_idle_status,
    status_for_capture_state,
    volume_meter_visible,
)
from .recording_route import (
    DEST_DROP,
    DEST_STORE,
    DEST_WIDGET,
    action_transcript,
    deletion_stops_recording,
    must_flush_widget_before_leave,
    named_capture_status,
    pulse_on_shown_transcript,
    route_transcript_segment,
    start_recording_meeting,
    tail_after_clear,
    tail_after_show,
    transcript_destination,
)
from . import dev_config as _dev_cfg
from .audio_leveler import AudioLevelerConfig
from .capture_health import capture_notice
from .devices import list_audio_devices, list_loopback_devices, get_default_monitor_device, get_effective_audio_device
from .prompts import load_prompts, add_prompt, update_prompt, delete_prompt, get_prompt_by_id, TRANSCRIPT_PLACEHOLDER, MANUAL_NOTES_PLACEHOLDER
from .transcription import (
    STANDARD_TRANSCRIPTION_MODEL,
    get_transcription_model,
    is_transcription_model_loaded,
    clear_transcription_model_cache,
    list_installed_transcription_models,
    uninstall_transcription_model,
    download_transcription_model,
    start_transcription_subprocess,
    run_startup_check_worker,
    queue_transcription_gate_reset,
)
from .capture import (
    capture_worker,
    capture_worker_loopback,
    meeting_chunk_ready,
    CHUNK_DURATION_SEC,
    CAPTURE_SAMPLE_RATE_MEETING,
    FRAMES_PER_READ_MEETING,
    MIXER_GAIN_MEETING,
    SAMPLE_RATE,
)
from .ai_summary import generate_ai_summary, generate_export_name, ask_meeting_ai
from .export_markdown import build_clipboard_markdown, build_export_body
from .api_key_storage import get_openai_api_key, set_openai_api_key, clear_openai_api_key
from .openai_models import (
    CUSTOM_OPTION,
    FALLBACK_MODEL,
    apply_auto_upgrade,
    load_cache,
    menu_values_for_model,
    recommended_default,
    recommended_models,
    refresh_models,
    resolve_model,
    is_chat_model,
)
from .diagnostic import write as diag
from .update_check import check_for_updates
from .error_report import install_error_reporting, open_problem_report
from .meetings_storage import (
    load_meetings,
    save_meetings,
    create_meeting,
    get_meeting_by_id,
    update_meeting_fields,
    delete_meeting_by_id,
    ensure_at_least_one_meeting,
    ensure_meeting_has_ai_chat_messages,
    append_ai_chat_message,
    clear_ai_chat_messages,
)

if sys.platform == "win32":
    from .audio_mixer import AudioMixer
else:
    from .audio_mixer_sd import AudioMixerSD as AudioMixer
from .chunk_recorder import ChunkRecorder

# Live transcript “roll in”: one code point per tick (ms between ticks).
TRANSCRIPT_TYPEWRITER_MS = 10


def _discard_pending_chunks(chunk_queue):
    """Drain chunk_queue and delete the associated temp WAV files.

    Called when recording stops so that unprocessed audio captured just before Stop
    is not transcribed into the next recording session.
    """
    from pathlib import Path as _Path
    import queue as _queue
    discarded = 0
    while True:
        try:
            item = chunk_queue.get_nowait()
            # item is (wav_path, rms), ("error", msg), or ("gate_reset",) — delete only real paths.
            if isinstance(item, tuple) and len(item) >= 1 and isinstance(item[0], str) and item[0] not in ("error", "gate_reset"):
                try:
                    _Path(item[0]).unlink(missing_ok=True)
                except Exception:
                    pass
            discarded += 1
        except _queue.Empty:
            break
    if discarded:
        diag("chunk_queue_drained", discarded=discarded)


def _discard_pending_text(text_queue):
    """Drain text_queue, discarding any transcription results from the previous session."""
    import queue as _queue
    discarded = 0
    while True:
        try:
            text_queue.get_nowait()
            discarded += 1
        except _queue.Empty:
            break
    if discarded:
        diag("text_queue_drained", discarded=discarded)


def _cancel_transcript_typewriter_timer(app):
    aid = getattr(app, "_transcript_typewriter_after_id", None)
    if aid is not None:
        try:
            app.root.after_cancel(aid)
        except Exception:
            pass
    app._transcript_typewriter_after_id = None


def _drain_meetings_save_queue(app):
    """Drop queued snapshots. Return True if a writer-stop sentinel was waiting."""
    save_q = getattr(app, "_save_meetings_queue", None)
    if save_q is None:
        return False
    saw_stop = False
    try:
        while True:
            item = save_q.get_nowait()
            if item is None:
                saw_stop = True
    except queue.Empty:
        pass
    return saw_stop


def _queue_meetings_save(app):
    """Queue the latest snapshot. Older snapshots in the queue are dropped."""
    save_q = getattr(app, "_save_meetings_queue", None)
    meetings = getattr(app, "meetings", None)
    if save_q is None or meetings is None:
        return
    saw_stop = _drain_meetings_save_queue(app)
    try:
        save_q.put_nowait(copy.deepcopy(meetings))
    except queue.Full:
        pass
    if saw_stop:
        try:
            save_q.put_nowait(None)
        except queue.Full:
            pass


def _publish_meetings_now(app):
    """Write the current meeting list and drop older queued snapshots.

    Stop, delete, and new-meeting all queue a snapshot and then change the
    list again. A stale snapshot must not be the last write.
    """
    meetings = getattr(app, "meetings", None)
    if meetings is None:
        return
    _drain_meetings_save_queue(app)
    final = copy.deepcopy(meetings)
    save_meetings(final)
    save_q = getattr(app, "_save_meetings_queue", None)
    if save_q is not None:
        try:
            save_q.put_nowait(final)
        except queue.Full:
            pass


def _transcript_widget_text(app):
    log = getattr(app, "log", None)
    if log is None:
        return ""
    try:
        return log.get("1.0", "end-1c")
    except Exception:
        return ""


def _recording_binding(app):
    rec_id = getattr(app, "recording_meeting_id", None)
    meetings = getattr(app, "meetings", None) or []
    meeting = get_meeting_by_id(meetings, rec_id) if rec_id else None
    shown = getattr(app, "current_meeting_id", None)
    stored = (meeting.get("transcript") if meeting else "") or ""
    return rec_id, meeting, shown, stored


def _set_recording_transcript(app, transcript, tail):
    """Persist transcript text onto the meeting that owns the recording."""
    rec_id = getattr(app, "recording_meeting_id", None)
    meeting = get_meeting_by_id(getattr(app, "meetings", None) or [], rec_id) if rec_id else None
    if meeting is None:
        return
    update_meeting_fields(meeting, transcript=transcript)
    app._transcript_tail = tail
    try:
        app.meetings.sort(key=lambda m: m.get("updated_at") or m.get("created_at") or "", reverse=True)
    except Exception:
        pass
    _queue_meetings_save(app)


def _route_items(app, items):
    rec_id, meeting, shown, stored = _recording_binding(app)
    dest = transcript_destination(
        recording_meeting_id=rec_id,
        shown_meeting_id=shown,
        recording_meeting_exists=meeting is not None,
    )
    # The box text only matters when that box is the recording. Background
    # chunks append to the stored transcript and must not rewrite the box.
    widget = _transcript_widget_text(app) if dest == DEST_WIDGET else ""
    return route_transcript_segment(
        items=items,
        tail=getattr(app, "_transcript_tail", "\n"),
        recording_meeting_id=rec_id,
        shown_meeting_id=shown,
        recording_transcript=stored,
        shown_widget_text=widget,
        recording_meeting_exists=meeting is not None,
    )


def _text_for_meeting_action(app, subject_id):
    """Transcript for summary, export, copy, or Ask AI.

    Flushes the typewriter first when the box on screen is the recording,
    so the action sees text that has arrived but not finished animating.
    """
    rec_id = getattr(app, "recording_meeting_id", None)
    shown = getattr(app, "current_meeting_id", None)
    if subject_id and subject_id == shown and must_flush_widget_before_leave(
        recording_meeting_id=rec_id, leaving_meeting_id=shown
    ):
        flush_transcript_typewriter_immediate(app)
    meeting = get_meeting_by_id(getattr(app, "meetings", None) or [], subject_id) if subject_id else None
    widget = _transcript_widget_text(app) if subject_id and subject_id == shown else ""
    stored = ((meeting or {}).get("transcript") or "") if meeting else ""
    return action_transcript(
        subject_meeting_id=subject_id,
        shown_meeting_id=shown,
        widget_text=widget,
        stored_text=stored,
    )


def _emit_plain_transcript(app, text, tail):
    """Write an already-joined string to the recording meeting (no re-join)."""
    if not text:
        app._transcript_tail = tail
        return
    rec_id, meeting, shown, stored = _recording_binding(app)
    dest = transcript_destination(
        recording_meeting_id=rec_id,
        shown_meeting_id=shown,
        recording_meeting_exists=meeting is not None,
    )
    if dest == DEST_DROP:
        return
    if dest == DEST_STORE:
        _set_recording_transcript(app, (stored or "") + text, tail)
        return
    log = getattr(app, "log", None)
    if log is not None:
        try:
            log.insert("end", text)
            log.see("end")
        except Exception:
            pass
    app._transcript_tail = tail


def _apply_routed_segment(app, routed, *, animate):
    if routed.destination == DEST_DROP or not routed.combined:
        if routed.destination != DEST_DROP:
            app._transcript_tail = routed.tail
        return
    if routed.destination == DEST_STORE:
        _set_recording_transcript(app, routed.recording_transcript, routed.tail)
        return
    if animate:
        app._transcript_typewriter_buffer = routed.combined
        app._transcript_typewriter_index = 0
        app._transcript_typewriter_segment_tail = routed.tail
        _tick_transcript_typewriter(app)
        return
    _emit_plain_transcript(app, routed.combined, routed.tail)


def _transcript_typewriter_flush_backlog_now(app):
    """Append any pending joined backlog immediately (no animation). Updates _transcript_tail."""
    backlog = getattr(app, "_transcript_text_backlog", None)
    if not backlog:
        return
    items = list(backlog)
    backlog.clear()
    _apply_routed_segment(app, _route_items(app, items), animate=False)


def _finish_transcript_typewriter_segment(app):
    app._transcript_typewriter_after_id = None
    app._transcript_tail = getattr(app, "_transcript_typewriter_segment_tail", "\n")
    app._transcript_typewriter_buffer = ""
    app._transcript_typewriter_index = 0
    app._transcript_typewriter_segment_tail = "\n"
    _process_transcript_text_backlog(app)


def _tick_transcript_typewriter(app):
    app._transcript_typewriter_after_id = None
    buf = getattr(app, "_transcript_typewriter_buffer", "")
    i = getattr(app, "_transcript_typewriter_index", 0)
    if i >= len(buf):
        _finish_transcript_typewriter_segment(app)
        return
    ch = buf[i]
    try:
        app.log.insert("end", ch)
        app.log.see("end")
    except Exception:
        pass
    app._transcript_typewriter_index = i + 1
    app._transcript_typewriter_after_id = app.root.after(
        TRANSCRIPT_TYPEWRITER_MS,
        lambda: _tick_transcript_typewriter(app),
    )


def _process_transcript_text_backlog(app):
    """If not currently animating, join backlog and deliver it to the recording meeting."""
    if getattr(app, "_transcript_typewriter_after_id", None) is not None:
        return
    backlog = getattr(app, "_transcript_text_backlog", None)
    if not backlog:
        return
    items = list(backlog)
    backlog.clear()
    _apply_routed_segment(app, _route_items(app, items), animate=True)


def flush_transcript_typewriter_immediate(app):
    """Cancel animation; append any partial segment and pending backlog in one go (e.g. on Stop)."""
    _cancel_transcript_typewriter_timer(app)
    buf = getattr(app, "_transcript_typewriter_buffer", "")
    i = getattr(app, "_transcript_typewriter_index", 0)
    rest = buf[i:] if buf and i < len(buf) else ""
    segment_tail = getattr(app, "_transcript_typewriter_segment_tail", "\n")
    app._transcript_typewriter_buffer = ""
    app._transcript_typewriter_index = 0
    app._transcript_typewriter_segment_tail = "\n"
    if rest:
        _emit_plain_transcript(app, rest, segment_tail)
    _transcript_typewriter_flush_backlog_now(app)


def cancel_transcript_typewriter_discard_pending(app):
    """Stop animation and drop buffered queue items without writing them (clear / load meeting)."""
    _cancel_transcript_typewriter_timer(app)
    if getattr(app, "_transcript_text_backlog", None) is not None:
        app._transcript_text_backlog.clear()
    app._transcript_typewriter_buffer = ""
    app._transcript_typewriter_index = 0
    app._transcript_typewriter_segment_tail = "\n"


def poll_text_queue(app, generation=None):
    """Called periodically from main thread to append new transcript text.
    Drains all available items then does a single insert/scroll.

    Items from the transcription worker are (text, gap_seconds) tuples.
    Error/status strings are plain str ending with \\n and are passed through as-is.
    Transcription chunks are joined intelligently: space-separated for continuous speech,
    paragraph-separated (blank line) after long pauses or at the start of a new recording.

    generation matches app._poll_generation so a poll scheduled by a previous
    Start cannot also deliver text after a new Start has begun.
    """
    if generation != getattr(app, "_poll_generation", None):
        return
    items = []
    try:
        while True:
            items.append(app.text_queue.get_nowait())
    except queue.Empty:
        pass

    if items:
        app._transcript_text_backlog.extend(items)
        _process_transcript_text_backlog(app)

    if items and getattr(app, "schedule_save_meeting", None) is not None:
        app.schedule_save_meeting()
    # Drain live level updates and show latest
    if getattr(app, "level_queue", None) is not None:
        level = 0.0
        try:
            while True:
                level = app.level_queue.get_nowait()
        except queue.Empty:
            pass
        if getattr(app, "volume_bar", None) is not None and getattr(app, "_volume_meter_shown", True):
            try:
                # Noise-aware meter mapping: avoid showing a "hot" bar on quiet background noise.
                floor = 0.003
                ceiling = 0.08
                p = (float(level) - floor) / max(1e-6, (ceiling - floor))
                p = min(1.0, max(0.0, p))
                app.volume_bar.set(p)
            except Exception:
                pass
    if app.running:
        update_capture_notice(app)
        gen = getattr(app, "_poll_generation", None)
        app.root.after(50, lambda g=gen: poll_text_queue(app, g))
    else:
        show_capture_notice(app, None)
        # Last poll of this recording. Drop the binding so a later switch
        # cannot keep routing text at a meeting the user has stopped.
        app.recording_meeting_id = None
        if getattr(app, "volume_bar", None) is not None:
            try:
                app.volume_bar.set(0)
            except Exception:
                pass


CAPTURE_NOTICE_POLL_SEC = 0.5
CAPTURE_NOTICE_COLORS = {
    "warn": {"bg": ("#FFF4E5", "#3A2A10"), "fg": ("#7A4A00", "#F5C97A")},
    "info": {"bg": ("#E8F0FE", "#17263F"), "fg": ("#1A3F8F", "#A9C4FF")},
}


def update_capture_notice(app, now=None):
    """Show or hide the recording banner from the mixer's capture health (every 0.5 s)."""
    now = time.monotonic() if now is None else now
    if now - getattr(app, "_capture_notice_checked", float("-inf")) < CAPTURE_NOTICE_POLL_SEC:
        return
    app._capture_notice_checked = now
    notice = None
    mixer = getattr(app, "mixer", None)
    if getattr(app, "running", False) and mixer is not None and hasattr(mixer, "health_snapshot"):
        try:
            notice = capture_notice(mixer.health_snapshot())
        except Exception:
            notice = None
    show_capture_notice(app, notice)


def show_capture_notice(app, notice, force=False):
    """notice is (kind, text) from capture_notice, or None to hide. Hidden in incognito."""
    prev = getattr(app, "_capture_notice", None)
    if notice == prev and not force:
        return
    app._capture_notice = notice
    prev_kind = prev[0] if prev else None
    kind = notice[0] if notice else None
    if kind != prev_kind:
        if notice:
            diag("capture_notice", kind=kind, text=notice[1])
        else:
            diag("capture_notice_cleared", kind=prev_kind)
    frame = getattr(app, "capture_notice_frame", None)
    if frame is None:
        return
    try:
        if notice is None or is_discreet(getattr(app, "settings", None)):
            frame.pack_forget()
            return
        colors = CAPTURE_NOTICE_COLORS.get(kind, CAPTURE_NOTICE_COLORS["warn"])
        frame.configure(fg_color=colors["bg"])
        app.capture_notice_label.configure(text=notice[1], text_color=colors["fg"])
        if not frame.winfo_ismapped():
            frame.pack(after=app._header_frame, fill="x", pady=(0, 12))
    except Exception:
        pass


def reconnect_audio(app):
    """Reconnect audio button: reopen both capture devices now."""
    mixer = getattr(app, "mixer", None)
    if mixer is None or not hasattr(mixer, "request_reconnect"):
        return
    diag("user_reconnect_clicked")
    mixer.request_reconnect()
    label = getattr(app, "capture_notice_label", None)
    if label is not None:
        try:
            label.configure(text="Reconnecting audio…")
        except Exception:
            pass


def _level_monitor_worker(device_index, level_queue, stop_event):
    """Run a lightweight input stream and push RMS levels to level_queue."""
    try:
        def callback(indata, _frames, _time, status):
            if status:
                return
            rms = float(np.sqrt(np.mean(indata.astype(np.float64) ** 2)))
            try:
                level_queue.put_nowait(rms)
            except queue.Full:
                pass

        with sd.InputStream(
            device=device_index,
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=1024,
            dtype=np.float32,
            callback=callback,
        ):
            while not stop_event.wait(timeout=0.1):
                pass
    except Exception:
        pass


def _is_transcription_model_installed(app):
    """Return True if the supported transcription model is installed (in cache)."""
    models, err = list_installed_transcription_models()
    if err or not models:
        return False
    repo_ids = [m["repo_id"] for m in models]
    return STANDARD_TRANSCRIPTION_MODEL in repo_ids




def _refresh_recording_status(app):
    """Keep the non-incognito status line on the meeting Start bound to."""
    if not getattr(app, "running", False) or getattr(app, "_loading_meeting", False):
        return
    if getattr(app, "recording_meeting_id", None) != getattr(app, "current_meeting_id", None):
        return
    base = getattr(app, "_capturing_status_base", None)
    if not base:
        return
    try:
        name = app.meeting_name_var.get()
    except Exception:
        return
    loud = named_capture_status(base, name)
    app._capturing_status_loud = loud
    if is_discreet(getattr(app, "settings", None)):
        return
    status = getattr(app, "status_var", None)
    if status is None:
        return
    cur = status.get()
    if cur in ("Stopping...", "Stopped") or "Install the transcription model" in cur:
        return
    if cur != loud:
        status.set(loud)


def _safe_apply_discreet_chrome(app):
    apply = getattr(app, "apply_discreet_chrome", None)
    if callable(apply):
        try:
            apply()
        except Exception:
            pass


def update_model_status(app, models_err=None):
    """Update status bar, Start button, and model status label. Installed = ready (model loads in transcription subprocess when you press Start).
    When models_err is (models, err) from a background check, use it to avoid calling list_installed_transcription_models() on the main thread."""
    if models_err is not None:
        models, _err = models_err
        installed = bool(models) and STANDARD_TRANSCRIPTION_MODEL in [m["repo_id"] for m in models]
    else:
        installed = _is_transcription_model_installed(app)
    # Don't pre-load the model in the main process (avoids GIL freeze). Transcription subprocess loads it when you press Start.
    ready = installed

    if getattr(app, "model_status_var", None) is not None:
        if not installed:
            app.model_status_var.set("Transcription model: Not installed — open the Model tab and click \"Download & install\" before recording.")
            if getattr(app, "model_status_label", None) is not None:
                try:
                    app.model_status_label.configure(text_color=getattr(app, "model_status_warning_color", "#f7768e"))
                except Exception:
                    pass
        else:
            app.model_status_var.set("Transcription model: Ready — you can start recording.")
            if getattr(app, "model_status_label", None) is not None:
                app.model_status_label.configure(text_color="gray")
    if getattr(app, "status_var", None) is not None:
        if not installed:
            app.status_var.set("Install the transcription model first (Model tab → Download & install)")
        elif not getattr(app, "running", False):
            app.status_var.set(
                status_for_capture_state(
                    getattr(app, "settings", None),
                    running=False,
                    mode_off_capturing="Recording & transcribing…",
                    mode_off_ready="Ready to record & transcribe",
                )
            )
    if getattr(app, "start_btn", None) is not None:
        app.start_btn.configure(state="normal" if ready else "disabled")
    if not getattr(app, "running", False):
        _safe_apply_discreet_chrome(app)


def start_stop(app):
    if getattr(app, "_stopping", False):
        return
    if app.running:
        app.running = False
        app.stop_event.set()
        app._stopping = True
        summary_meeting_id = getattr(app, "recording_meeting_id", None) or getattr(app, "current_meeting_id", None)
        flush_transcript_typewriter_immediate(app)
        commit = getattr(app, "commit_shown_meeting", None)
        if callable(commit):
            try:
                commit()
            except Exception:
                pass

        mixer = getattr(app, "mixer", None)
        recorder = getattr(app, "recorder", None)
        capture_threads = list(getattr(app, "capture_threads", []) or ([app.capture_thread] if app.capture_thread else []))

        app.mixer = None
        app.recorder = None
        app.capture_threads = []
        app.capture_thread = None
        # Intentionally do NOT clear app.transcription_process — it stays alive between
        # recordings so the model stays loaded (no cold-start on next Record).

        if getattr(app, "stop_btn", None) is not None:
            app.start_btn.configure(state="disabled")
            app.stop_btn.configure(state="disabled")
        _clear = getattr(app, "_clear_transcript_pulse", None)
        if _clear is not None:
            _clear(app)
        app.status_var.set("Stopping...")
        _safe_apply_discreet_chrome(app)

        should_auto_summary = bool(
            getattr(app, "auto_generate_summary_when_stopping_var", None)
            and app.auto_generate_summary_when_stopping_var.get()
            and getattr(app, "_do_ai_summary", None)
            and summary_meeting_id
        )

        def _shutdown_worker():
            if mixer is not None:
                try:
                    mixer.stop()
                except Exception as e:
                    diag("mixer_stop_failed", error=str(e))
            if recorder is not None:
                try:
                    recorder.flush()
                except Exception as e:
                    diag("recorder_flush_failed", error=str(e))
            for t in capture_threads:
                try:
                    if t and t.is_alive():
                        t.join(timeout=2.0)
                except Exception:
                    pass
            # Discard any audio chunks that were queued but not yet transcribed.
            # We wait until capture threads have exited so no new chunks can arrive after we drain.
            _discard_pending_chunks(app.chunk_queue)
            # Transcription subprocess is intentionally kept alive between recordings (model stays loaded).
            # It will idle on an empty queue. transcription_stop_event signals final shutdown.

            def _finish_stop_ui():
                app._stopping = False
                if getattr(app, "stop_btn", None) is not None:
                    app.start_btn.configure(state="normal")
                    app.stop_btn.configure(state="disabled")
                app.status_var.set("Stopped")
                _safe_apply_discreet_chrome(app)
                if should_auto_summary:
                    app.root.after(200, lambda mid=summary_meeting_id: app._do_ai_summary(mid))

            app.root.after(0, _finish_stop_ui)

        threading.Thread(target=_shutdown_worker, daemon=True).start()
        return
    app.stop_event.clear()
    # Discard any stale transcription results that the subprocess produced from chunks that
    # were already in-flight when the previous session stopped.
    _discard_pending_text(app.text_queue)
    # Sync _transcript_tail with the actual log content so the first new chunk gets the right prefix.
    try:
        log_content = app.log.get("1.0", "end-1c")  # exclude the trailing newline tkinter always appends
        app._transcript_tail = log_content[-1] if log_content else ""
    except Exception:
        app._transcript_tail = ""
    if not _is_transcription_model_installed(app):
        messagebox.showinfo(
            "Transcription model required",
            "Before your first recording, you need to install the transcription model.\n\n"
            "Go to the Models tab and click \"Download & install\" to download the recommended model (one-time setup, about 250 MB).",
            parent=app.root,
        )
        return
    mode, mic_idx, loopback_idx = get_effective_audio_device(app)
    diag("start_recording", mode=mode, mic_idx=mic_idx, loopback_idx=loopback_idx)

    if mode == AUDIO_MODE_DEFAULT:
        dev_idx, err = get_default_monitor_device()
        if err or dev_idx is None:
            app.log.insert("end", f"[No input device] {err or 'No monitor device found'}\n")
            app.log.see("end")
            return
        app.capture_thread = threading.Thread(
            target=capture_worker,
            args=(dev_idx, app.chunk_queue, app.stop_event, app.settings),
            daemon=True,
        )
        app.capture_threads = [app.capture_thread]
        app._capturing_status_loud = "Recording & transcribing…"
        app.level_thread = threading.Thread(
            target=_level_monitor_worker,
            args=(dev_idx, app.level_queue, app.stop_event),
            daemon=True,
        )
        app.level_thread.start()
    elif mode == AUDIO_MODE_LOOPBACK:
        app.capture_thread = threading.Thread(
            target=capture_worker_loopback,
            args=(loopback_idx, app.chunk_queue, app.stop_event, app.level_queue),
            daemon=True,
        )
        app.capture_threads = [app.capture_thread]
        app._capturing_status_loud = "Recording loopback & transcribing…"
    elif mode == AUDIO_MODE_MEETING:
        try:
            use_silence = _dev_cfg.CHUNKING_MODE == "vad"
            if use_silence:
                # VAD path: CHUNK_DURATION_SEC is irrelevant; use VAD-specific params.
                chunk_sec   = None
                min_sec     = max(0.5, _dev_cfg.VAD_MIN_CHUNK_SEC)
                max_sec     = max(min_sec, _dev_cfg.VAD_MAX_CHUNK_SEC)
                silence_sec = max(0.1, _dev_cfg.VAD_SILENCE_SEC)
            else:
                # Fixed path: only CHUNK_DURATION_SEC matters; VAD params are irrelevant.
                chunk_sec   = max(3.0, min(30.0, _dev_cfg.CHUNK_DURATION_SEC))
                min_sec = max_sec = silence_sec = None
            app.mixer = AudioMixer(
                sample_rate=CAPTURE_SAMPLE_RATE_MEETING,
                frames_per_read=FRAMES_PER_READ_MEETING,
                gain=MIXER_GAIN_MEETING,
                mic_leveler_config=_build_leveler_config(app.settings),
            )
            def _push_level(rms):
                try:
                    app.level_queue.put_nowait(rms)
                except queue.Full:
                    pass
            app.mixer.set_level_callback(_push_level)
            app.mixer.start(loopback_device_index=loopback_idx, mic_device_index=mic_idx)
            _recorder_kwargs = dict(
                sample_rate=app.mixer.sample_rate,
                asr_sample_rate=SAMPLE_RATE,
                on_chunk_ready=lambda wav_path, rms: meeting_chunk_ready(app, wav_path, rms),
                use_silence_chunking=use_silence,
                leveler_config=_build_leveler_config(app.settings),
                adaptive_silence=bool(app.settings.get("adaptive_audio_gating", True)),
            )
            if use_silence:
                _recorder_kwargs.update(
                    min_chunk_sec=float(min_sec),
                    max_chunk_sec=float(max_sec),
                    silence_duration_sec=float(silence_sec),
                )
            else:
                _recorder_kwargs["chunk_duration_sec"] = float(chunk_sec)
            app.recorder = ChunkRecorder(**_recorder_kwargs)
            app.mixer.set_stereo_callback(app.recorder.push_stereo)
            app.capture_thread = None
            app.capture_threads = []
            app._capturing_status_loud = "Meeting (mic + loopback) — recording…"
            diag(
                "meeting_started",
                mixer_ok=True,
                mic_name=getattr(app.mixer, "_mic_name", None),
                loopback_name=getattr(app.mixer, "_loopback_name", None),
                mic_hz=getattr(app.mixer, "_mic_sample_rate", None),
                loopback_hz=getattr(app.mixer, "_loopback_sample_rate", None),
            )
        except Exception as e:
            diag("meeting_start_failed", error=str(e))
            app.log.insert("end", f"[Meeting] Start failed: {e}\n")
            app.log.see("end")
            if getattr(app, "mixer", None) is not None:
                try:
                    app.mixer.stop()
                except Exception:
                    pass
                app.mixer = None
            app.recorder = None
            return
    else:
        app.log.insert("end", f"[Unknown mode] {mode}\n")
        app.log.see("end")
        return

    if app.capture_thread:
        app.capture_thread.start()
    model_id = STANDARD_TRANSCRIPTION_MODEL
    proc = getattr(app, "transcription_process", None)
    if proc is None or not proc.is_alive():
        # Not pre-warmed (model not installed at startup, or subprocess died) — start now.
        app.transcription_stop_event.clear()
        app.transcription_process = start_transcription_subprocess(
            app.chunk_queue, app.text_queue, app.transcription_stop_event, model_id
        )
    queue_transcription_gate_reset(app.chunk_queue)
    base_loud = getattr(app, "_capturing_status_loud", "Recording & transcribing…")
    app._capturing_status_base = base_loud
    app.recording_meeting_id = start_recording_meeting(getattr(app, "current_meeting_id", None))
    try:
        bound_name = app.meeting_name_var.get()
    except Exception:
        bound_name = ""
    app._capturing_status_loud = named_capture_status(base_loud, bound_name)
    app._poll_generation = getattr(app, "_poll_generation", 0) + 1
    app.running = True
    if getattr(app, "stop_btn", None) is not None:
        app.start_btn.configure(state="disabled")
        app.stop_btn.configure(state="normal")
    if getattr(app, "apply_discreet_chrome", None) is not None:
        _safe_apply_discreet_chrome(app)
    else:
        _start = getattr(app, "_start_transcript_pulse", None)
        if _start is not None:
            _start(app)
        loud = getattr(app, "_capturing_status_loud", "Recording & transcribing…")
        if getattr(app, "status_var", None) is not None:
            app.status_var.set(
                status_for_capture_state(
                    getattr(app, "settings", None),
                    running=True,
                    mode_off_capturing=loud,
                    mode_off_ready="Ready to record & transcribe",
                )
            )
        if getattr(app, "_stop_ctk", None) is not None and getattr(app, "start_btn", None) is not None:
            app.start_btn.configure(image=app._stop_ctk)
    poll_text_queue(app, app._poll_generation)


def _build_leveler_config(settings):
    cfg = AudioLevelerConfig()
    cfg.enabled = bool(settings.get("audio_auto_level", True))
    cfg.input_sensitivity = max(0.5, min(3.0, float(settings.get("input_sensitivity", 0.8))))
    cfg.target_rms = max(0.01, min(0.2, float(settings.get("agc_target_rms", 0.035))))
    cfg.max_gain_db = max(6.0, min(30.0, float(settings.get("agc_max_boost_db", 9.0))))
    cfg.expander_enabled = bool(settings.get("audio_expander_enabled", True))
    cfg.hangover_blocks = max(2, min(20, int(settings.get("audio_hangover_blocks", 6))))
    return cfg


def _open_edit_prompt_dialog(parent, prompt_id, on_saved, ui_pad, ui_radius, font_family, font_sizes, colors):
    """Open dialog to add or edit a prompt template (name + prompt text with {{transcript}})."""
    prompt = get_prompt_by_id(prompt_id) if prompt_id else None
    is_new = prompt is None

    win = ctk.CTkToplevel(parent)
    win.title("Add prompt" if is_new else "Edit prompt")
    win.geometry("520x520")
    win.transient(parent)
    def _set_grab():
        try:
            win.grab_set()
        except Exception:
            pass
    win.after(100, _set_grab)

    ctk.CTkLabel(win, text="Name", font=ctk.CTkFont(family=font_family, size=font_sizes.small)).pack(anchor="w", padx=ui_pad, pady=(ui_pad, 2))
    name_var = ctk.StringVar(value=prompt.get("name", "") if prompt else "")
    name_entry = ctk.CTkEntry(win, width=400, height=32, font=ctk.CTkFont(family=font_family, size=font_sizes.body))
    name_entry.pack(anchor="w", padx=ui_pad, pady=(0, ui_pad))
    name_entry.insert(0, name_var.get())

    ctk.CTkLabel(win, text=f"Prompt: use {TRANSCRIPT_PLACEHOLDER} for the transcript, {MANUAL_NOTES_PLACEHOLDER} for manual notes from the Transcript tab.", font=ctk.CTkFont(family=font_family, size=font_sizes.small), wraplength=400, anchor="center").pack(anchor="center", padx=ui_pad, pady=(ui_pad, 2))
    prompt_text = ctk.CTkTextbox(win, width=500, height=320, font=ctk.CTkFont(family=font_family, size=font_sizes.small))
    prompt_text.pack(anchor="w", padx=ui_pad, pady=(0, ui_pad))
    if prompt:
        prompt_text.insert("1.0", prompt.get("prompt", ""))

    def save():
        name = name_entry.get().strip()
        text = prompt_text.get("1.0", "end").strip()
        if not name:
            messagebox.showwarning("Missing name", "Please enter a name for the prompt.", parent=win)
            return
        if not text:
            messagebox.showwarning("Missing prompt", "Please enter the prompt text.", parent=win)
            return
        if TRANSCRIPT_PLACEHOLDER not in text and MANUAL_NOTES_PLACEHOLDER not in text:
            if not messagebox.askyesno("No placeholder", f"Prompt does not contain '{TRANSCRIPT_PLACEHOLDER}' or '{MANUAL_NOTES_PLACEHOLDER}'. Add at least one so content is inserted?", parent=win):
                return
        if is_new:
            add_prompt(name, text)
        else:
            update_prompt(prompt_id, name, text)
        on_saved()
        win.destroy()

    btn_frame = ctk.CTkFrame(win, fg_color="transparent")
    btn_frame.pack(fill="x", padx=ui_pad, pady=ui_pad)
    ctk.CTkButton(btn_frame, text="Save", font=ctk.CTkFont(family=font_family, size=font_sizes.small), width=80, height=32, corner_radius=ui_radius, fg_color=colors["primary_fg"], hover_color=colors["primary_hover"], command=save).pack(side="left", padx=(0, ui_pad))
    ctk.CTkButton(btn_frame, text="Cancel", font=ctk.CTkFont(family=font_family, size=font_sizes.small), width=80, height=32, corner_radius=ui_radius, fg_color=colors["secondary_fg"], hover_color=colors["secondary_hover"], command=win.destroy).pack(side="left")


def _get_dpi_scale():
    """Return normalized auto scale.

    Keep auto mode fixed to 100% so fresh installs look consistent across
    machines. Users can still pick a custom scale in Settings.
    """
    return 1.0


def main(splash_window=None):
    # Close splash before creating any CTk/widgets so only one Tk instance exists (avoids "pyimage1 doesn't exist")
    if splash_window is not None:
        try:
            splash_window.destroy()
        except Exception:
            pass
        splash_window = None
    # Theme and scaling (model loads on first Start or when installing from Models tab)
    ctk.set_appearance_mode("dark")
    # When frozen (PyInstaller), use bundle root so themes/assets are found (onefile: _MEIPASS; onedir: exe dir)
    if getattr(sys, "frozen", False):
        _base = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    else:
        _base = Path(__file__).resolve().parent.parent  # project root (themes/, icon.ico)
    theme_path = _base / "themes" / "meetings-dark.json"
    if theme_path.exists():
        ctk.set_default_color_theme(str(theme_path))
    else:
        ctk.set_default_color_theme("dark-blue")
    # Use saved UI scale if set; otherwise auto-detect from DPI (can be large on high-DPI/multi-monitor)
    _initial_settings = load_settings()
    _saved_scale = _initial_settings.get("ui_scale")
    if _saved_scale is not None and isinstance(_saved_scale, (int, float)):
        scale = max(0.5, min(2.0, float(_saved_scale)))
    else:
        scale = _get_dpi_scale()
    ctk.set_widget_scaling(scale)
    ctk.set_window_scaling(scale)
    _fs = lambda base: max(12, min(22, round(base * scale)))
    F = type("F", (), {"title": _fs(18), "header": _fs(16), "body": _fs(14), "small": _fs(13), "tiny": _fs(12)})()

    def _format_iso_date(iso_str):
        """Format ISO date/timestamp for display (e.g. 'Feb 9, 2025')."""
        if not iso_str:
            return ""
        try:
            # Date-only value (YYYY-MM-DD)
            d = date.fromisoformat(str(iso_str).strip())
            return d.strftime("%b ") + str(d.day) + d.strftime(", %Y")
        except Exception:
            pass
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            if dt.tzinfo:
                dt = dt.replace(tzinfo=None)  # show local-style date
            return dt.strftime("%b ") + str(dt.day) + dt.strftime(", %Y")
        except Exception:
            return str(iso_str)[:16]

    def _normalize_meeting_date(value, fallback=None):
        """Return normalized YYYY-MM-DD string from UI/storage values."""
        if isinstance(value, str):
            v = value.strip()
            if v:
                try:
                    return date.fromisoformat(v).isoformat()
                except Exception:
                    pass
                try:
                    return datetime.fromisoformat(v.replace("Z", "+00:00")).date().isoformat()
                except Exception:
                    pass
        if isinstance(fallback, str) and fallback.strip():
            try:
                return datetime.fromisoformat(fallback.replace("Z", "+00:00")).date().isoformat()
            except Exception:
                pass
        return date.today().isoformat()

    UI_RADIUS = 10
    UI_PAD = 12
    UI_PAD_LG = 16
    COLORS = {
        "sidebar": ("gray88", "gray18"),
        "card": ("gray92", "gray18"),
        "header": ("gray92", "gray18"),
        "primary_fg": ("#3B76FB", "#3B76FB"),
        "primary_hover": ("#2d65e8", "#2d65e8"),
        "danger_fg": ("#c62828", "#b71c1c"),
        "danger_hover": ("#d32f2f", "#c62828"),
        "secondary_fg": ("gray70", "gray35"),
        "secondary_hover": ("gray60", "gray45"),
        "textbox_bg": ("gray97", "gray14"),
        "error_text": ("red", "#f7768e"),
        "prompt_item_bg": ("gray90", "gray22"),
    }
    # Subtle pulsing outline for recording (red) / generating (blue) states (smooth color transition)
    PULSE_BORDER_RED_DIM = "#b44"
    PULSE_BORDER_RED_BRIGHT = "#e88"
    PULSE_BORDER_BLUE_DIM = "#48a"
    PULSE_BORDER_BLUE_BRIGHT = "#8cf"
    PULSE_BORDER_WIDTH = 2
    PULSE_TICK_MS = 40
    PULSE_CYCLE_SEC = 1.8

    def _hex_to_rgb(hex_str):
        h = hex_str.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))

    def _rgb_to_hex(r, g, b):
        return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

    _pulse_rgb_red_dim = _hex_to_rgb(PULSE_BORDER_RED_DIM)
    _pulse_rgb_red_bright = _hex_to_rgb(PULSE_BORDER_RED_BRIGHT)
    _pulse_rgb_blue_dim = _hex_to_rgb(PULSE_BORDER_BLUE_DIM)
    _pulse_rgb_blue_bright = _hex_to_rgb(PULSE_BORDER_BLUE_BRIGHT)

    def _pulse_color(phase_rad, dim_rgb, bright_rgb):
        """Phase in radians; 0.5 + 0.5*sin(phase) gives smooth 0..1 blend."""
        blend = 0.5 + 0.5 * math.sin(phase_rad)
        r = dim_rgb[0] + (bright_rgb[0] - dim_rgb[0]) * blend
        g = dim_rgb[1] + (bright_rgb[1] - dim_rgb[1]) * blend
        b = dim_rgb[2] + (bright_rgb[2] - dim_rgb[2]) * blend
        return _rgb_to_hex(r, g, b)

    def _clear_transcript_pulse(app):
        if getattr(app, "_transcript_pulse_id", None) is not None:
            try:
                app.root.after_cancel(app._transcript_pulse_id)
            except Exception:
                pass
            app._transcript_pulse_id = None
        if getattr(app, "log", None) is not None:
            try:
                app.log.configure(border_width=0)
            except Exception:
                pass

    def _paint_transcript_pulse(app, phase):
        """Draw the red border only when the box on screen is the recording meeting."""
        show = pulse_on_shown_transcript(
            running=bool(getattr(app, "running", False)),
            discreet=is_discreet(getattr(app, "settings", None)),
            recording_meeting_id=getattr(app, "recording_meeting_id", None),
            shown_meeting_id=getattr(app, "current_meeting_id", None),
        )
        if show:
            app.log.configure(
                border_width=PULSE_BORDER_WIDTH,
                border_color=_pulse_color(phase, _pulse_rgb_red_dim, _pulse_rgb_red_bright),
            )
        else:
            app.log.configure(border_width=0)

    def _tick_transcript_pulse(app):
        app._transcript_pulse_id = None
        if not getattr(app, "running", False) or not pulse_allowed(getattr(app, "settings", None)):
            _clear_transcript_pulse(app)
            return
        phase = getattr(app, "_transcript_pulse_phase", 0.0)
        on_recording = pulse_on_shown_transcript(
            running=True,
            discreet=False,
            recording_meeting_id=getattr(app, "recording_meeting_id", None),
            shown_meeting_id=getattr(app, "current_meeting_id", None),
        )
        if not on_recording:
            try:
                app.log.configure(border_width=0)
            except Exception:
                pass
            return
        try:
            _paint_transcript_pulse(app, phase)
        except Exception:
            pass
        app._transcript_pulse_phase = phase + (2 * math.pi * PULSE_TICK_MS / 1000.0 / PULSE_CYCLE_SEC)
        app._transcript_pulse_id = app.root.after(PULSE_TICK_MS, lambda: _tick_transcript_pulse(app))

    def _start_transcript_pulse(app):
        if not pulse_allowed(getattr(app, "settings", None)):
            _clear_transcript_pulse(app)
            return
        # Cancel any in-flight timer so start + apply_discreet_chrome cannot double-schedule.
        if getattr(app, "_transcript_pulse_id", None) is not None:
            try:
                app.root.after_cancel(app._transcript_pulse_id)
            except Exception:
                pass
            app._transcript_pulse_id = None
        app._transcript_pulse_phase = 0.0
        _tick_transcript_pulse(app)

    def _clear_summary_pulse(app):
        if getattr(app, "_summary_pulse_id", None) is not None:
            try:
                app.root.after_cancel(app._summary_pulse_id)
            except Exception:
                pass
            app._summary_pulse_id = None
        if getattr(app, "summary_text", None) is not None:
            try:
                app.summary_text.configure(border_width=0)
            except Exception:
                pass

    def _tick_summary_pulse(app):
        app._summary_pulse_id = None
        if not getattr(app, "_summary_generating", False):
            _clear_summary_pulse(app)
            return
        # Only show blue outline for the meeting that triggered the request (not the one currently selected if user switched)
        if app.current_meeting_id != getattr(app, "_summary_for_meeting_id", None):
            try:
                app.summary_text.configure(border_width=0)
            except Exception:
                pass
        else:
            phase = getattr(app, "_summary_pulse_phase", 0.0)
            try:
                app.summary_text.configure(border_width=PULSE_BORDER_WIDTH, border_color=_pulse_color(phase, _pulse_rgb_blue_dim, _pulse_rgb_blue_bright))
            except Exception:
                pass
            app._summary_pulse_phase = phase + (2 * math.pi * PULSE_TICK_MS / 1000.0 / PULSE_CYCLE_SEC)
        app._summary_pulse_id = app.root.after(PULSE_TICK_MS, lambda: _tick_summary_pulse(app))

    def _start_summary_pulse(app):
        app._summary_pulse_phase = 0.0
        _tick_summary_pulse(app)

    if sys.platform == "win32":
        UI_FONT_FAMILY = "Segoe UI"
        MONO_FONT_FAMILY = "Consolas"
    elif sys.platform == "darwin":
        UI_FONT_FAMILY = "SF Pro Display"
        MONO_FONT_FAMILY = "SF Mono"
    else:
        UI_FONT_FAMILY = "Ubuntu"
        MONO_FONT_FAMILY = "Ubuntu Mono"

    root = ctk.CTk()
    root.title(f"Rapid Scribe v{app_version}")
    if sys.platform == "win32":
        _icon = _base / "icon.ico"
        if _icon.exists():
            try:
                root.iconbitmap(str(_icon))
            except Exception:
                pass
    else:
        # .ico is not supported by Tk on Linux/macOS; use the PNG with iconphoto.
        _icon_png = _base / "assets" / "icons" / "app.png"
        if _icon_png.exists():
            try:
                root._app_icon_photo = PhotoImage(file=str(_icon_png))
                root.iconphoto(True, root._app_icon_photo)
            except Exception:
                pass
    root.geometry("960x480")
    root.minsize(720, 380)

    app = type("App", (), {})()
    app.root = root
    install_error_reporting(root)
    app.running = False
    app._stopping = False
    app.recording_meeting_id = None
    app._poll_generation = 0
    # Use multiprocessing primitives so transcription can run in a subprocess (avoids GIL contention with GUI/Teams).
    app.stop_event = multiprocessing.Event()
    # Separate event for the transcription subprocess — only set when the app closes, NOT on Stop.
    # This keeps the subprocess (and its loaded model) alive between recordings so there's no
    # cold-start delay when the user clicks Record a second time.
    app.transcription_stop_event = multiprocessing.Event()
    # Slight buffering avoids immediate chunk drops during transient CPU spikes.
    app.chunk_queue = multiprocessing.Queue(maxsize=3)
    app.text_queue = multiprocessing.Queue()
    app._transcript_text_backlog = []
    app._transcript_typewriter_after_id = None
    app._transcript_typewriter_buffer = ""
    app._transcript_typewriter_index = 0
    app._transcript_typewriter_segment_tail = "\n"
    app.level_queue = queue.Queue(maxsize=32)
    app.capture_thread = None
    app.transcription_process = None
    app.capture_threads = []
    app.settings = _initial_settings  # already loaded above for scale detection — avoid reading disk twice
    # Kick off the HF model cache scan subprocess immediately so it runs in parallel with widget
    # construction below. The result is polled after _poll_startup_queue is defined (~line 964).
    app._startup_queue = multiprocessing.Queue()
    app._startup_process = multiprocessing.Process(
        target=run_startup_check_worker,
        args=(app._startup_queue,),
        daemon=True,
    )
    app._startup_process.start()
    # Start device enumeration thread early too — runs in parallel with widget construction so
    # the Settings dropdowns are populated (or nearly so) by the time the user can see them.
    app._devices_result = None
    app._devices_poll_id = None
    def _load_devices_worker():
        """Run in background thread; set app._devices_result when done so main thread can update UI."""
        try:
            input_devices, _ = list_audio_devices()
            loopback_devices, lb_err = list_loopback_devices()
            dev_idx, dev_err = get_default_monitor_device()
            mode = app.settings.get("audio_mode") or AUDIO_MODE_DEFAULT
            mode_label = {"default": "Default input", "loopback": "Loopback", "meeting": "Meeting (mic + loopback)", "meeting_ffmpeg": "Meeting (mic + loopback)"}.get(mode, "Default input")
            if dev_err:
                dev_info = f"Capture: {mode_label} — {dev_err}"
            elif dev_idx is not None and input_devices:
                name = next((d["name"] for d in input_devices if d["index"] == dev_idx), f"Device {dev_idx}")
                dev_info = f"Capture: {mode_label} · Input: {name}"
            else:
                dev_info = f"Capture: {mode_label}"
            input_options = ["System Default"] + [f"{d['index']}: {d['name']}" for d in input_devices if d.get("max_input_channels", 0) > 0]
            loopback_options = ["System Default"] + [f"{d['index']}: {d['name']}" for d in loopback_devices]
            if lb_err:
                loopback_options = ["System Default", f"(Error: {lb_err})"]
            meeting_mic_value = "System Default"
            meeting_mic_idx = app.settings.get("meeting_mic_device")
            if meeting_mic_idx is not None:
                for d in input_devices:
                    if d["index"] == meeting_mic_idx:
                        meeting_mic_value = f"{d['index']}: {d['name']}"
                        break
            loopback_value = "System Default"
            lb_idx = app.settings.get("loopback_device_index")
            if lb_idx is not None and loopback_devices:
                for d in loopback_devices:
                    if d["index"] == lb_idx:
                        loopback_value = f"{d['index']}: {d['name']}"
                        break
            app._devices_result = {
                "input_options": input_options,
                "loopback_options": loopback_options,
                "dev_info": dev_info,
                "meeting_mic_value": meeting_mic_value,
                "loopback_value": loopback_value,
            }
        except Exception:
            app._devices_result = {
                "input_options": ["System Default"],
                "loopback_options": ["System Default"],
                "dev_info": "Capture: — (device list failed)",
                "meeting_mic_value": "System Default",
                "loopback_value": "System Default",
            }
    threading.Thread(target=_load_devices_worker, daemon=True).start()
    # Background save: main thread never blocks on file I/O; worker writes a copy of meetings.
    app._save_meetings_queue = queue.Queue()
    def _save_meetings_worker():
        while True:
            try:
                meetings = app._save_meetings_queue.get()
                if meetings is None:
                    break
                save_meetings(meetings)
            except Exception:
                pass
    app._save_meetings_thread = threading.Thread(target=_save_meetings_worker, daemon=True)
    app._save_meetings_thread.start()

    # Meeting instances: load list, ensure at least one, select first
    app.meetings = load_meetings()
    new_one = ensure_at_least_one_meeting(app.meetings)
    if new_one is not None:
        save_meetings(app.meetings)
    app.current_meeting_id = app.meetings[0]["id"] if app.meetings else None
    app._save_meeting_after_id = None

    # Attach pulse helpers to app so module-level start_stop() can call them
    app._start_transcript_pulse = _start_transcript_pulse
    app._clear_transcript_pulse = _clear_transcript_pulse
    app._start_summary_pulse = _start_summary_pulse
    app._clear_summary_pulse = _clear_summary_pulse

    content_frame = ctk.CTkFrame(root, fg_color="transparent")
    content_frame.pack(fill="both", expand=True, padx=UI_PAD, pady=UI_PAD)
    content_frame.grid_rowconfigure(0, weight=1)
    content_frame.grid_columnconfigure(0, weight=0)
    content_frame.grid_columnconfigure(1, weight=1)

    SIDEBAR_WIDTH = 220
    SIDEBAR_COLLAPSED_WIDTH = 40
    app.sidebar_collapsed = False
    app.refresh_sidebar_meetings_list = lambda: None  # set after transcript tab

    sidebar_frame = ctk.CTkFrame(content_frame, width=SIDEBAR_WIDTH, fg_color=COLORS["sidebar"], corner_radius=UI_RADIUS)
    sidebar_frame.grid(row=0, column=0, sticky="nswe", padx=(0, UI_PAD))
    sidebar_frame.grid_propagate(False)
    sidebar_header = ctk.CTkFrame(sidebar_frame, fg_color="transparent")
    sidebar_header.pack(fill="x", padx=UI_PAD, pady=(UI_PAD, 4))
    ctk.CTkLabel(sidebar_header, text="Meetings", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left")
    def _toggle_sidebar():
        app.sidebar_collapsed = not app.sidebar_collapsed
        if app.sidebar_collapsed:
            sidebar_frame.configure(width=SIDEBAR_COLLAPSED_WIDTH)
            sidebar_header.pack_forget()
            app.sidebar_scroll_container.pack_forget()
            app.new_meeting_btn.pack_forget()
            sidebar_expand_btn.pack(fill="x", padx=4, pady=UI_PAD)
        else:
            sidebar_expand_btn.pack_forget()
            sidebar_frame.configure(width=SIDEBAR_WIDTH)
            sidebar_header.pack(fill="x", padx=UI_PAD, pady=(UI_PAD, 4))
            app.sidebar_scroll_container.pack(fill="both", expand=True, padx=UI_PAD, pady=(0, UI_PAD))
            app.new_meeting_btn.pack(fill="x", padx=UI_PAD, pady=(0, UI_PAD))
            app.refresh_sidebar_meetings_list()
    sidebar_collapse_btn = ctk.CTkButton(sidebar_header, text="\u00AB", width=28, height=28, font=ctk.CTkFont(size=F.small), corner_radius=6, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_toggle_sidebar)
    sidebar_collapse_btn.pack(side="right")
    # Scrollable list with scrollbar only when content overflows
    app.sidebar_scroll_container = ctk.CTkFrame(sidebar_frame, fg_color="transparent")
    app.sidebar_scroll_container.pack(fill="both", expand=True, padx=UI_PAD, pady=(0, UI_PAD))
    _sidebar_bg = COLORS["sidebar"][1] if ctk.get_appearance_mode() == "Dark" else COLORS["sidebar"][0]
    app._sidebar_canvas = Canvas(app.sidebar_scroll_container, bg=_sidebar_bg, highlightthickness=0)
    app._sidebar_scrollbar = Scrollbar(app.sidebar_scroll_container)
    app._sidebar_canvas.pack(side="left", fill="both", expand=True)
    app.meetings_scroll = ctk.CTkFrame(app._sidebar_canvas, fg_color="transparent")
    app._sidebar_canvas_window = app._sidebar_canvas.create_window(0, 0, window=app.meetings_scroll, anchor="nw")
    app._sidebar_canvas.configure(yscrollcommand=app._sidebar_scrollbar.set)
    app._sidebar_scrollbar.configure(command=app._sidebar_canvas.yview)

    def _on_sidebar_frame_configure(event, inner=app.meetings_scroll):
        app._sidebar_canvas.itemconfig(app._sidebar_canvas_window, width=event.width)
        inner.update_idletasks()
        app._sidebar_canvas.configure(scrollregion=app._sidebar_canvas.bbox("all"))
        _update_sidebar_scrollbar_visibility()

    def _update_sidebar_scrollbar_visibility():
        app.meetings_scroll.update_idletasks()
        app._sidebar_canvas.update_idletasks()
        req_h = app.meetings_scroll.winfo_reqheight()
        vis_h = app._sidebar_canvas.winfo_height()
        if req_h > vis_h and vis_h > 0:
            app._sidebar_scrollbar.pack(side="right", fill="y")
        else:
            app._sidebar_scrollbar.pack_forget()

    app._sidebar_canvas.bind("<Configure>", _on_sidebar_frame_configure)

    def _on_sidebar_inner_configure(event, c=app._sidebar_canvas):
        c.configure(scrollregion=c.bbox("all"))
        root.after_idle(_update_sidebar_scrollbar_visibility)

    app.meetings_scroll.bind("<Configure>", _on_sidebar_inner_configure)
    app._update_sidebar_scrollbar_visibility = _update_sidebar_scrollbar_visibility
    app.new_meeting_btn = ctk.CTkButton(sidebar_frame, text="New Meeting", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), height=32, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"])
    app.new_meeting_btn.pack(fill="x", padx=UI_PAD, pady=(0, UI_PAD))
    sidebar_expand_btn = ctk.CTkButton(sidebar_frame, text="\u00BB", width=32, height=32, font=ctk.CTkFont(size=F.small), corner_radius=6, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_toggle_sidebar)

    main_content = ctk.CTkFrame(content_frame, fg_color="transparent")
    main_content.grid(row=0, column=1, sticky="nswe")

    _icons_dir = _base / "assets" / "icons"
    _record_path = _icons_dir / "record.png"
    _stop_path = _icons_dir / "stop recording.png"
    _record_img = _stop_img = None
    if PILImage is not None:
        try:
            if _record_path.exists():
                _record_img = PILImage.open(_record_path).convert("RGBA")
            if _stop_path.exists():
                _stop_img = PILImage.open(_stop_path).convert("RGBA")
        except Exception:
            pass
    _use_image_buttons = _record_img is not None and _stop_img is not None

    _btn_max_w, _btn_max_h = 120, 48
    _header_height = 52
    if _use_image_buttons:
        _rw, _rh = _record_img.size
        _sw, _sh = _stop_img.size
        _r_scale = min(_btn_max_w / _rw, _btn_max_h / _rh, 1.0)
        _s_scale = min(_btn_max_w / _sw, _btn_max_h / _sh, 1.0)
        _disp_rw = max(1, int(_rw * _r_scale))
        _disp_rh = max(1, int(_rh * _r_scale))
        _disp_sw = max(1, int(_sw * _s_scale))
        _disp_sh = max(1, int(_sh * _s_scale))
        _header_height = max(52, 2 * UI_PAD + max(_disp_rh, _disp_sh) + 12)
    header = ctk.CTkFrame(main_content, fg_color=COLORS["header"], corner_radius=UI_RADIUS, height=_header_height)
    header.pack(fill="x", pady=(0, UI_PAD))
    header.pack_propagate(False)
    app._header_frame = header
    # Recording banner (device switched / no audio). Packed under the header only while shown.
    app.capture_notice_frame = ctk.CTkFrame(main_content, corner_radius=UI_RADIUS, fg_color=CAPTURE_NOTICE_COLORS["warn"]["bg"])
    app.capture_notice_label = ctk.CTkLabel(
        app.capture_notice_frame,
        text="",
        anchor="w",
        justify="left",
        wraplength=620,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
    )
    app.capture_notice_label.pack(side="left", fill="x", expand=True, padx=UI_PAD, pady=8)
    ctk.CTkButton(
        app.capture_notice_frame,
        text="Reconnect audio",
        width=130,
        height=28,
        corner_radius=UI_RADIUS,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        fg_color=COLORS["secondary_fg"],
        hover_color=COLORS["secondary_hover"],
        command=lambda: reconnect_audio(app),
    ).pack(side="right", padx=UI_PAD, pady=8)
    app._capture_notice = None
    app.status_var = ctk.StringVar(value="Checking…")
    ctk.CTkLabel(header, textvariable=app.status_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left", padx=UI_PAD_LG, pady=UI_PAD)
    app.model_status_var = ctk.StringVar(value="Transcription model: Checking…")
    # Live input volume indicator (small bar, right of status). Hidden in incognito.
    vol_frame = ctk.CTkFrame(header, fg_color="transparent")
    vol_frame.pack(side="right", padx=(0, UI_PAD), pady=UI_PAD)
    app.volume_frame = vol_frame
    app._volume_meter_shown = True
    app.volume_bar = ctk.CTkProgressBar(vol_frame, width=72, height=5, corner_radius=3, progress_color=COLORS["primary_fg"], fg_color=("gray88", "gray28"))
    app.volume_bar.set(0)
    app.volume_bar.pack(side="right")
    btn_frame = ctk.CTkFrame(header, fg_color="transparent")
    app._capture_btn_frame = btn_frame
    btn_frame.pack(side="right", padx=UI_PAD_LG, pady=UI_PAD)
    app.start_btn = None
    app.stop_btn = None
    app._record_ctk = None
    app._stop_ctk = None
    app._icon_btn_size = None
    app._uses_icon_capture_btn = False
    if _use_image_buttons:
        _btn_w = max(_disp_rw, _disp_sw)
        _btn_h = max(_disp_rh, _disp_sh)
        try:
            app._record_ctk = ctk.CTkImage(light_image=_record_img, dark_image=_record_img, size=(_btn_w, _btn_h))
            app._stop_ctk = ctk.CTkImage(light_image=_stop_img, dark_image=_stop_img, size=(_btn_w, _btn_h))
            app._icon_btn_size = (_btn_w, _btn_h)
            app.start_btn = ctk.CTkButton(
                btn_frame,
                image=app._record_ctk,
                text="",
                command=lambda: start_stop(app),
                width=_btn_w,
                height=_btn_h,
                fg_color="transparent",
                hover_color=("gray85", "gray25"),
                state="disabled",
            )
            app.start_btn.pack(side="left")
            app._uses_icon_capture_btn = True
        except Exception as e:
            # Pillow ImageTk / _imagingtk can fail on some Windows + Python builds (e.g. WinError 299, TclError).
            diag("record_stop_icons_fallback", error=str(e))
            app._record_ctk = None
            app._stop_ctk = None
            app.start_btn = None
            app._uses_icon_capture_btn = False
    if app.start_btn is None:
        app.start_btn = ctk.CTkButton(btn_frame, text="Start", command=lambda: start_stop(app), font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold"), width=100, height=36, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], state="disabled")
        app.start_btn.pack(side="left", padx=(0, UI_PAD))
        app.stop_btn = ctk.CTkButton(btn_frame, text="Stop", command=lambda: start_stop(app), state="disabled", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold"), width=100, height=36, corner_radius=UI_RADIUS, fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"])
        app.stop_btn.pack(side="left")

    def _set_volume_meter_visible(show):
        frame = getattr(app, "volume_frame", None)
        if frame is None:
            return
        shown = bool(getattr(app, "_volume_meter_shown", False))
        if show and not shown:
            try:
                frame.pack(side="right", padx=(0, UI_PAD), pady=UI_PAD, before=app._capture_btn_frame)
                app._volume_meter_shown = True
            except Exception:
                pass
        elif not show and shown:
            try:
                frame.pack_forget()
                app._volume_meter_shown = False
            except Exception:
                pass

    def apply_discreet_chrome():
        """Refresh pulse, volume meter, start/stop presentation, and capturing status from discreet_mode."""
        discreet = is_discreet(getattr(app, "settings", None))
        running = bool(getattr(app, "running", False))
        _set_volume_meter_visible(volume_meter_visible(getattr(app, "settings", None)))
        show_capture_notice(app, getattr(app, "_capture_notice", None) if running else None, force=True)
        if discreet or not running:
            _clear_transcript_pulse(app)
        elif getattr(app, "_transcript_pulse_id", None) is None:
            _start_transcript_pulse(app)
        else:
            try:
                _paint_transcript_pulse(app, getattr(app, "_transcript_pulse_phase", 0.0))
            except Exception:
                pass
        # Single icon button: Incognito uses plain Start/Stop text (no mic/record glyph).
        if getattr(app, "_uses_icon_capture_btn", False) and getattr(app, "start_btn", None) is not None and getattr(app, "stop_btn", None) is None:
            try:
                if discreet:
                    app.start_btn.configure(
                        image=None,
                        text="Stop" if running else "Start",
                        width=100,
                        height=36,
                        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold"),
                        fg_color=COLORS["primary_fg"],
                        hover_color=COLORS["primary_hover"],
                        corner_radius=UI_RADIUS,
                    )
                else:
                    iw, ih = getattr(app, "_icon_btn_size", (36, 36))
                    icon = app._stop_ctk if running else app._record_ctk
                    app.start_btn.configure(
                        image=icon,
                        text="",
                        width=iw,
                        height=ih,
                        fg_color="transparent",
                        hover_color=("gray85", "gray25"),
                    )
            except Exception:
                pass
        # Dual text Start/Stop buttons: keep labels; quiet Stop color in Incognito.
        if getattr(app, "stop_btn", None) is not None:
            try:
                if discreet:
                    app.stop_btn.configure(fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"])
                else:
                    app.stop_btn.configure(fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"])
            except Exception:
                pass
        if running and getattr(app, "status_var", None) is not None:
            loud = getattr(app, "_capturing_status_loud", "Recording & transcribing…")
            cur = app.status_var.get()
            # Don't override Stopping… / install prompts
            if cur not in ("Stopping...", "Stopped") and "Install the transcription model" not in cur:
                app.status_var.set(
                    status_for_capture_state(
                        app.settings,
                        running=True,
                        mode_off_capturing=loud,
                        mode_off_ready="Ready to record & transcribe",
                    )
                )
        elif not running and getattr(app, "status_var", None) is not None:
            cur = app.status_var.get()
            if should_refresh_idle_status(cur):
                app.status_var.set(
                    status_for_capture_state(
                        app.settings,
                        running=False,
                        mode_off_capturing="Recording & transcribing…",
                        mode_off_ready="Ready to record & transcribe",
                    )
                )

    app.apply_discreet_chrome = apply_discreet_chrome
    apply_discreet_chrome()

    tabview = ctk.CTkTabview(main_content, fg_color=COLORS["card"], corner_radius=UI_RADIUS)
    tabview.pack(fill="both", expand=True, pady=(0, UI_PAD))
    tab_transcript = tabview.add("Transcript")
    tab_prompts = tabview.add("AI Prompts")
    tab_settings = tabview.add("Settings")
    tab_models = tabview.add("Model")

    # Model tab: single supported model — install if missing, or show installed size + uninstall
    models_card = ctk.CTkFrame(tab_models, fg_color="transparent")
    models_card.pack(fill="both", expand=True)

    # Install block (shown when model is not installed)
    install_card = ctk.CTkFrame(models_card, fg_color=COLORS["card"], corner_radius=UI_RADIUS, border_width=1)
    install_card.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, UI_PAD_LG))
    ctk.CTkLabel(install_card, text="Install the transcription model (required before first recording)", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", padx=UI_PAD_LG, pady=(UI_PAD, 4))
    ctk.CTkLabel(install_card, text="Recording and live transcription require a speech-to-text model. Download the model below once; after that you can start recording. Size: ~650 MB. Est. download time: 5-20 seconds.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=1000, anchor="w", justify="left").pack(anchor="w", padx=UI_PAD_LG, pady=(0, 4))
    ctk.CTkLabel(install_card, text=f"Model: {STANDARD_TRANSCRIPTION_MODEL}", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=600, anchor="w", justify="left").pack(anchor="w", padx=UI_PAD_LG, pady=(0, UI_PAD))
    install_row = ctk.CTkFrame(install_card, fg_color="transparent")
    install_row.pack(fill="x", padx=UI_PAD_LG, pady=(0, UI_PAD))
    def _do_install_standard_model():
        app.install_model_btn.configure(state="disabled")
        if getattr(app, "model_status_var", None) is not None:
            app.model_status_var.set("Transcription model: Downloading… (one-time setup)")
        if getattr(app, "model_status_label", None) is not None:
            app.model_status_label.configure(text_color="gray")
        result_holder = []

        def worker():
            ok, err = download_transcription_model(STANDARD_TRANSCRIPTION_MODEL)
            result_holder.append((ok, err))

        def check_done():
            if not result_holder:
                app.root.after(200, check_done)
                return
            ok, err = result_holder[0]
            app.install_model_btn.configure(state="normal")
            if ok:
                app.settings["transcription_model"] = STANDARD_TRANSCRIPTION_MODEL
                save_settings(app.settings)
                refresh_models_tab()
                update_model_status(app)
            else:
                messagebox.showerror("Install failed", err or "Download failed.", parent=app.root)
        threading.Thread(target=worker, daemon=True).start()
        app.root.after(200, check_done)

    app.install_model_btn = ctk.CTkButton(install_row, text="Download & install", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=140, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=_do_install_standard_model)
    app.install_model_btn.pack(side="left")

    # Installed block (shown when model is installed): status, size, uninstall
    installed_card = ctk.CTkFrame(models_card, fg_color=COLORS["card"], corner_radius=UI_RADIUS, border_width=1)
    app.installed_model_size_var = ctk.StringVar(value="")
    ctk.CTkLabel(installed_card, text="The transcription model is installed.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", padx=UI_PAD_LG, pady=(UI_PAD, 4))
    ctk.CTkLabel(installed_card, textvariable=app.installed_model_size_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", anchor="w").pack(anchor="w", padx=UI_PAD_LG, pady=(0, UI_PAD))
    installed_btn_row = ctk.CTkFrame(installed_card, fg_color="transparent")
    installed_btn_row.pack(fill="x", padx=UI_PAD_LG, pady=(0, UI_PAD))
    def _do_uninstall_model():
        if not messagebox.askyesno("Uninstall model", f"Delete cached model '{STANDARD_TRANSCRIPTION_MODEL}'? This frees disk space; you can re-download from this tab later."):
            return
        models, _ = list_installed_transcription_models()
        m = next((x for x in (models or []) if x["repo_id"] == STANDARD_TRANSCRIPTION_MODEL), None)
        if not m:
            messagebox.showerror("Error", "Model not found in cache.", parent=app.root)
            return
        ok, err = uninstall_transcription_model(STANDARD_TRANSCRIPTION_MODEL, m["revision_hashes"])
        if ok:
            messagebox.showinfo("Uninstalled", "Model removed from cache.")
            refresh_models_tab()
            update_model_status(app)
        else:
            messagebox.showerror("Error", err or "Failed to delete.", parent=app.root)
    ctk.CTkButton(installed_btn_row, text="Uninstall", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=84, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"], command=_do_uninstall_model).pack(side="left")

    def refresh_models_tab(models_err=None):
        """Refresh Model tab. If models_err is provided, use (models, err) instead of calling list_installed_transcription_models() on this thread."""
        if models_err is not None:
            models, err = models_err
        else:
            models, err = list_installed_transcription_models()
        installed_repo_ids = [m["repo_id"] for m in models] if models else []
        standard_installed = STANDARD_TRANSCRIPTION_MODEL in installed_repo_ids
        app.settings["transcription_model"] = STANDARD_TRANSCRIPTION_MODEL
        save_settings(app.settings)
        if standard_installed:
            install_card.pack_forget()
            m = next((x for x in models if x["repo_id"] == STANDARD_TRANSCRIPTION_MODEL), None)
            app.installed_model_size_var.set(f"Model: {STANDARD_TRANSCRIPTION_MODEL}  ·  Size on disk: {m['size_str']}" if m else f"Model: {STANDARD_TRANSCRIPTION_MODEL}")
            installed_card.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, UI_PAD_LG))
        else:
            installed_card.pack_forget()
            install_card.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, UI_PAD_LG))
            app.install_model_btn.configure(state="normal")
        update_model_status(app, models_err=(models, err))

    def _startup_check_done(models_err):
        """Called on main thread after background startup check; refreshes Model tab and enables Record when ready."""
        refresh_models_tab(models_err=models_err)
        # Pre-warm the transcription subprocess now so the model is loaded before the user clicks Record.
        # Uses transcription_stop_event (not stop_event) so it survives across recordings.
        models, _err = models_err
        installed_ids = [m["repo_id"] for m in models] if models else []
        if STANDARD_TRANSCRIPTION_MODEL in installed_ids:
            proc = getattr(app, "transcription_process", None)
            if proc is None or not proc.is_alive():
                app.transcription_stop_event.clear()
                app.transcription_process = start_transcription_subprocess(
                    app.chunk_queue, app.text_queue, app.transcription_stop_event,
                    STANDARD_TRANSCRIPTION_MODEL,
                )

    def _poll_startup_queue():
        """Poll for startup check result from subprocess (avoids GIL contention; main thread stays responsive)."""
        try:
            models_err = app._startup_queue.get_nowait()
            if app._startup_process is not None and app._startup_process.is_alive():
                app._startup_process.terminate()
                app._startup_process.join(timeout=2)
            app._startup_process = None
            _startup_check_done(models_err)
        except queue.Empty:
            app.root.after(100, _poll_startup_queue)

    # Subprocess was started early (before widget construction) to run in parallel.
    # Begin polling now that _poll_startup_queue and refresh_models_tab are defined.
    app.root.after(100, _poll_startup_queue)

    # Transcript tab — meeting name and dates at top, then three equal-width columns: Manual Notes | Transcript | AI Summary
    meeting_name_row = ctk.CTkFrame(tab_transcript, fg_color="transparent")
    meeting_name_row.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 0))
    meeting_name_row.grid_columnconfigure(0, weight=1)
    name_line = ctk.CTkFrame(meeting_name_row, fg_color="transparent")
    name_line.grid(row=0, column=0, sticky="w")
    ctk.CTkLabel(name_line, text="Meeting name:", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small)).pack(side="left", padx=(0, 4), pady=4)
    app.meeting_name_var = ctk.StringVar(value="New Meeting")
    app.meeting_name_entry = ctk.CTkEntry(name_line, textvariable=app.meeting_name_var, width=280, height=28, placeholder_text="e.g. Team standup", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small))
    app.meeting_name_entry.pack(side="left", padx=4, pady=4)
    def _do_generate_meeting_name():
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror("API key required", "Add your OpenAI API key in Settings.", parent=root)
            return
        summary = app.summary_text.get("1.0", "end").strip()
        if not summary:
            return
        app.generate_name_btn.configure(state="disabled")
        result_holder = []
        def worker():
            model = resolve_model(app.settings, "export")
            name_ok, name_result = generate_export_name(api_key, summary[:250], model=model)
            result_holder.append((name_ok, name_result))
        def check_done():
            if not result_holder:
                root.after(200, check_done)
                return
            name_ok, name_result = result_holder[0]
            app.generate_name_btn.configure(state="normal" if (app.summary_text.get("1.0", "end").strip() != "") else "disabled")
            if name_ok and name_result:
                safe = "".join(c if c.isalnum() or c in " ._-" else "-" for c in name_result)
                safe = safe.strip() or name_result
                app.meeting_name_var.set(safe)
            elif not name_ok:
                messagebox.showerror("Generate name failed", name_result, parent=root)
        threading.Thread(target=worker, daemon=True).start()
        root.after(200, check_done)
    app.generate_name_btn = ctk.CTkButton(name_line, text="Generate name", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=100, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_do_generate_meeting_name, state="disabled")
    app.generate_name_btn.pack(side="left", padx=4, pady=4)
    ctk.CTkLabel(name_line, text="Meeting date:", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small)).pack(side="left", padx=(12, 4), pady=4)
    app.meeting_date_var = ctk.StringVar(value=date.today().isoformat())
    app.meeting_date_entry = ctk.CTkEntry(
        name_line,
        textvariable=app.meeting_date_var,
        width=120,
        height=28,
        placeholder_text="YYYY-MM-DD",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
    )
    app.meeting_date_entry.pack(side="left", padx=4, pady=4)
    def _set_meeting_date_today():
        app.meeting_date_var.set(date.today().isoformat())
        schedule_save_meeting()
    ctk.CTkButton(
        name_line,
        text="Today",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        width=64,
        height=28,
        corner_radius=UI_RADIUS,
        fg_color=COLORS["secondary_fg"],
        hover_color=COLORS["secondary_hover"],
        command=_set_meeting_date_today,
    ).pack(side="left", padx=4, pady=4)
    def _on_meeting_date_focus_out(event=None):
        normalized = _normalize_meeting_date(app.meeting_date_var.get())
        if app.meeting_date_var.get() != normalized:
            app.meeting_date_var.set(normalized)
        _do_save_meeting()
    def _on_meeting_date_enter(event=None):
        _on_meeting_date_focus_out()
        return "break"
    app.meeting_date_entry.bind("<FocusOut>", _on_meeting_date_focus_out)
    app.meeting_date_entry.bind("<Return>", _on_meeting_date_enter)
    def _update_generate_name_btn_state():
        has_summary = bool(getattr(app, "summary_text", None) and app.summary_text.get("1.0", "end").strip())
        app.generate_name_btn.configure(state="normal" if has_summary else "disabled")
    app._update_generate_name_btn_state = _update_generate_name_btn_state
    app.meeting_dates_var = ctk.StringVar(value="")
    meeting_dates_lbl = ctk.CTkLabel(meeting_name_row, textvariable=app.meeting_dates_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", anchor="w")
    meeting_dates_lbl.grid(row=1, column=0, sticky="w", padx=0, pady=(0, 4))

    column_toggle_row = ctk.CTkFrame(tab_transcript, fg_color="transparent")
    column_toggle_row.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 4))

    card = ctk.CTkFrame(tab_transcript, fg_color="transparent")
    card.pack(fill="both", expand=True)
    for col in (0, 1, 2, 3):
        card.grid_columnconfigure(col, weight=1, uniform="transcript_cols")
    card.grid_rowconfigure(0, weight=0)
    card.grid_rowconfigure(1, weight=0)
    card.grid_rowconfigure(2, weight=1)

    PAD_BELOW_SUBHEADER = 8   # padding below Transcript (and Manual Notes) sub-header
    PAD_BELOW_AUTO_CHECKBOX = 4   # smaller padding below auto-generate checkbox

    # Manual Notes (left column)
    notes_header = ctk.CTkFrame(card, fg_color="transparent")
    notes_header.grid(row=0, column=0, sticky="ew", padx=(UI_PAD_LG, UI_PAD))
    ctk.CTkLabel(notes_header, text="Manual Notes", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left")
    def clear_manual_notes():
        if messagebox.askyesno("Clear manual notes", "Clear all manual notes? This cannot be undone.", parent=root):
            app.manual_notes.delete("1.0", "end")
    ctk.CTkButton(notes_header, text="Clear", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=50, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=clear_manual_notes).pack(side="right", padx=UI_PAD, pady=4)
    notes_sub = ctk.CTkFrame(card, fg_color="transparent")
    notes_sub.grid(row=1, column=0, sticky="ew", padx=(UI_PAD_LG, UI_PAD), pady=(0, PAD_BELOW_SUBHEADER))
    ctk.CTkLabel(notes_sub, text="Notes will be included in the AI summary.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=400, anchor="w", justify="left").pack(anchor="w")
    app.manual_notes = ctk.CTkTextbox(card, wrap="word", font=ctk.CTkFont(family=MONO_FONT_FAMILY, size=F.body), corner_radius=8, border_width=0, fg_color=COLORS["textbox_bg"], border_spacing=UI_PAD)
    app.manual_notes.grid(row=2, column=0, sticky="nsew", padx=(UI_PAD_LG, UI_PAD), pady=(0, UI_PAD))

    # Transcript (middle column)
    card_header = ctk.CTkFrame(card, fg_color="transparent")
    card_header.grid(row=0, column=1, sticky="ew", padx=UI_PAD)
    ctk.CTkLabel(card_header, text="Transcript", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left")
    def copy_transcript():
        text = _text_for_meeting_action(app, app.current_meeting_id).rstrip()
        if text:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
    def clear_transcript():
        if messagebox.askyesno("Clear transcript", "Clear the entire transcript? This cannot be undone.", parent=root):
            rec_id = getattr(app, "recording_meeting_id", None)
            shown_id = getattr(app, "current_meeting_id", None)
            if rec_id and not must_flush_widget_before_leave(
                recording_meeting_id=rec_id, leaving_meeting_id=shown_id
            ):
                # This box is not the recording. Keep that transcript; clear only this one.
                flush_transcript_typewriter_immediate(app)
            else:
                cancel_transcript_typewriter_discard_pending(app)
            app.log.delete("1.0", "end")
            app._transcript_tail = tail_after_clear(
                shown_meeting_id=shown_id,
                recording_meeting_id=rec_id,
                recording_tail=getattr(app, "_transcript_tail", "") or "",
            )
            if rec_id and rec_id == shown_id:
                _set_recording_transcript(app, "", "")
            if getattr(app, "schedule_save_meeting", None) is not None:
                app.schedule_save_meeting()
    ctk.CTkButton(card_header, text="Copy transcript", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=100, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=copy_transcript).pack(side="left", padx=(UI_PAD, 0), pady=4)
    ctk.CTkButton(card_header, text="Clear", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=50, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=clear_transcript).pack(side="right", padx=UI_PAD, pady=4)
    transcript_sub = ctk.CTkFrame(card, fg_color="transparent")
    transcript_sub.grid(row=1, column=1, sticky="ew", padx=UI_PAD, pady=(0, PAD_BELOW_SUBHEADER))
    ctk.CTkLabel(transcript_sub, text="Transcript will be included in the AI summary.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=400, anchor="w", justify="left").pack(anchor="w")
    app.log = ctk.CTkTextbox(card, wrap="word", font=ctk.CTkFont(family=MONO_FONT_FAMILY, size=F.body), corner_radius=8, border_width=0, fg_color=COLORS["textbox_bg"], border_spacing=UI_PAD)
    app.log.grid(row=2, column=1, sticky="nsew", padx=UI_PAD, pady=(0, UI_PAD))

    # AI Summary (right column)
    summary_header = ctk.CTkFrame(card, fg_color="transparent")
    summary_header.grid(row=0, column=2, sticky="ew", padx=(UI_PAD, UI_PAD_LG))
    ctk.CTkLabel(summary_header, text="AI Summary", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left")
    _prompts_for_summary = load_prompts()
    _prompt_names = [p.get("name", "Unnamed") for p in _prompts_for_summary] or ["(No prompts — add in AI Prompts tab)"]
    app.summary_prompt_var = ctk.StringVar(value=_prompt_names[0])
    app.summary_prompt_menu = ctk.CTkOptionMenu(summary_header, values=_prompt_names, variable=app.summary_prompt_var, width=150, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small))
    app.summary_prompt_menu.pack(side="left", padx=(UI_PAD, 0), pady=4)
    app.summary_status_var = ctk.StringVar(value="")
    app.summary_status_lbl = ctk.CTkLabel(summary_header, textvariable=app.summary_status_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray")

    app.auto_generate_summary_when_stopping_var = ctk.BooleanVar(value=app.settings.get("auto_generate_summary_when_stopping", False))
    def _on_auto_summary_when_stopping_changed():
        app.settings["auto_generate_summary_when_stopping"] = app.auto_generate_summary_when_stopping_var.get()
        save_settings(app.settings)
    summary_options_row = ctk.CTkFrame(card, fg_color="transparent")
    summary_options_row.grid(row=1, column=2, sticky="ew", padx=(UI_PAD, UI_PAD_LG), pady=(0, PAD_BELOW_AUTO_CHECKBOX))
    ctk.CTkCheckBox(
        summary_options_row, text="Auto-generate summary when recording stops", variable=app.auto_generate_summary_when_stopping_var,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=_on_auto_summary_when_stopping_changed,
        border_width=1, corner_radius=3, checkbox_width=18, checkbox_height=18
    ).pack(side="left", padx=0, pady=0)

    def _refresh_summary_prompt_menu():
        prompts_list = load_prompts()
        names = [p.get("name", "Unnamed") for p in prompts_list] or ["(No prompts — add in AI Prompts tab)"]
        app.summary_prompt_menu.configure(values=names)
        if names and (app.summary_prompt_var.get() not in names):
            app.summary_prompt_var.set(names[0])

    def _do_ai_summary(meeting_id=None):
        # key stored in app (Settings tab)
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror(
                "API key required",
                "Add your OpenAI API key in Settings.",
                parent=root,
            )
            return
        prompts_list = load_prompts()
        if not prompts_list:
            messagebox.showinfo("No prompts", "Create at least one prompt in the 'AI Prompts' tab first.", parent=root)
            return
        name = app.summary_prompt_var.get()
        prompt_obj = next((p for p in prompts_list if p.get("name") == name), None)
        if not prompt_obj or name.startswith("("):
            messagebox.showwarning("Select a prompt", "Choose a prompt template from the dropdown.", parent=root)
            return
        target_meeting_id = meeting_id or app.current_meeting_id
        transcript = _text_for_meeting_action(app, target_meeting_id).strip()
        if not transcript:
            messagebox.showwarning("Empty transcript", "Transcript is empty. Record or paste some text first.", parent=root)
            return
        if target_meeting_id == app.current_meeting_id:
            manual_notes = app.manual_notes.get("1.0", "end").strip()
        else:
            target_meeting = get_meeting_by_id(app.meetings, target_meeting_id)
            manual_notes = ((target_meeting or {}).get("manual_notes") or "").strip()
        app._summary_for_meeting_id = target_meeting_id
        app.summary_generate_btn.configure(state="disabled")
        app._summary_generating = True
        _start_summary_pulse(app)
        result_holder = []
        def worker():
            model = resolve_model(app.settings, "summary")
            ok, out = generate_ai_summary(
                api_key, prompt_obj["prompt"], transcript, manual_notes=manual_notes, model=model
            )
            result_holder.append((ok, out))
        def check_done():
            if not result_holder:
                root.after(200, check_done)
                return
            ok, out = result_holder[0]
            app._summary_generating = False
            _clear_summary_pulse(app)
            app.summary_generate_btn.configure(state="normal")
            app.summary_status_var.set("")
            if ok:
                meeting = get_meeting_by_id(app.meetings, target_meeting_id)
                if meeting:
                    update_meeting_fields(meeting, ai_summary=out)
                    app.meetings.sort(key=lambda m: m.get("updated_at") or m.get("created_at") or "", reverse=True)
                    save_meetings(app.meetings)
                if app.current_meeting_id == target_meeting_id:
                    app.summary_text.delete("1.0", "end")
                    app.summary_text.insert("1.0", out)
                    app._update_generate_name_btn_state()
                app.refresh_sidebar_meetings_list()
            else:
                messagebox.showerror("AI Summary failed", out, parent=root)
        threading.Thread(target=worker, daemon=True).start()
        root.after(200, check_done)

    app._do_ai_summary = _do_ai_summary
    app.summary_generate_btn = ctk.CTkButton(summary_header, text="\u27f3", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.body), width=40, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=_do_ai_summary)
    app.summary_generate_btn.pack(side="left", padx=(4, 0), pady=4)
    app.summary_status_lbl.pack(side="left", padx=(UI_PAD, 0), pady=4)

    def _export_markdown():
        summary = app.summary_text.get("1.0", "end").strip()
        transcript = _text_for_meeting_action(app, app.current_meeting_id).strip()
        manual_notes = app.manual_notes.get("1.0", "end").strip()
        if not summary and not transcript and not manual_notes:
            messagebox.showwarning("Nothing to export", "Add an AI summary, transcript, and/or manual notes first.", parent=root)
            return
        name_part = (app.meeting_name_var.get() or "").strip()
        if name_part:
            name_part = "".join(c if c.isalnum() or c in " ._-" else "-" for c in name_part)
            name_part = name_part.strip() or "export"
        else:
            name_part = "export"
        export_meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        meeting_date_for_export = _normalize_meeting_date(
            app.meeting_date_var.get(),
            fallback=(export_meeting or {}).get("created_at"),
        )
        if app.export_prepend_meeting_date_var.get():
            default_name = f"{meeting_date_for_export} {name_part}.md"
        else:
            default_name = f"{name_part}.md"
        path = filedialog.asksaveasfilename(parent=root, defaultextension=".md", filetypes=[("Markdown", "*.md"), ("All files", "*.*")], initialfile=default_name)
        if not path:
            return
        content = build_export_body(summary=summary, manual_notes=manual_notes, transcript=transcript)
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
        except Exception as e:
            messagebox.showerror("Export failed", str(e), parent=root)

    def _copy_export_to_clipboard():
        summary = app.summary_text.get("1.0", "end").strip()
        transcript = _text_for_meeting_action(app, app.current_meeting_id).strip()
        manual_notes = app.manual_notes.get("1.0", "end").strip()
        if not summary and not transcript and not manual_notes:
            messagebox.showwarning(
                "Nothing to copy",
                "Add an AI summary, transcript, and/or manual notes first.",
                parent=root,
            )
            return
        export_meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        meeting_date = _normalize_meeting_date(
            app.meeting_date_var.get(),
            fallback=(export_meeting or {}).get("created_at"),
        )
        text = build_clipboard_markdown(
            meeting_name=app.meeting_name_var.get(),
            meeting_date=meeting_date,
            prepend_date=bool(app.export_prepend_meeting_date_var.get()),
            summary=summary,
            manual_notes=manual_notes,
            transcript=transcript,
        )
        try:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
        except Exception as e:
            messagebox.showerror("Copy failed", str(e), parent=root)
            return
        copy_btn.configure(text="Copied")
        pending = getattr(app, "_copy_export_reset_after", None)
        if pending is not None:
            root.after_cancel(pending)

        def _restore_copy_label():
            copy_btn.configure(text="Copy to Clipboard")
            app._copy_export_reset_after = None

        app._copy_export_reset_after = root.after(1200, _restore_copy_label)

    app.summary_text = ctk.CTkTextbox(card, wrap="word", font=ctk.CTkFont(family=MONO_FONT_FAMILY, size=F.body), corner_radius=8, border_width=0, fg_color=COLORS["textbox_bg"], border_spacing=UI_PAD)
    app.summary_text.grid(row=2, column=2, sticky="nsew", padx=(UI_PAD, UI_PAD), pady=(0, UI_PAD))

    # Ask AI (4th column) — one chat thread per meeting; user can clear with confirmation
    ask_ai_header = ctk.CTkFrame(card, fg_color="transparent")
    ask_ai_header.grid(row=0, column=3, sticky="ew", padx=(UI_PAD, UI_PAD_LG))
    ctk.CTkLabel(ask_ai_header, text="Ask AI", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(side="left")
    ctk.CTkButton(ask_ai_header, text="Clear", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=50, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=lambda: _ask_ai_clear_chat(app)).pack(side="right", padx=UI_PAD, pady=4)
    ask_ai_copy_btn = ctk.CTkButton(ask_ai_header, text="\U0001f4cb", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=36, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=lambda: _ask_ai_copy_chat(app))
    ask_ai_copy_btn.pack(side="right", pady=4)
    _ask_ai_copy_tt = [None, None]  # [tooltip_win, after_id]

    def _ask_ai_show_copy_tooltip(_e=None):
        if _ask_ai_copy_tt[0] is not None:
            return
        def show():
            if _ask_ai_copy_tt[0] is not None:
                return
            tw = Toplevel(root)
            tw.overrideredirect(True)
            tw.attributes("-topmost", True)
            lbl = TkLabel(tw, text="Copy to clipboard", font=(UI_FONT_FAMILY, max(9, F.tiny)), bg="#2b2b2b", fg="#e0e0e0", padx=8, pady=4, relief="flat")
            lbl.pack()
            tw.update_idletasks()
            bx = ask_ai_copy_btn.winfo_rootx()
            by = ask_ai_copy_btn.winfo_rooty() + ask_ai_copy_btn.winfo_height() + 4
            tw.geometry(f"+{bx}+{by}")
            _ask_ai_copy_tt[0] = tw
        _ask_ai_copy_tt[1] = root.after(400, show)

    def _ask_ai_hide_copy_tooltip(_e=None):
        if _ask_ai_copy_tt[1] is not None:
            root.after_cancel(_ask_ai_copy_tt[1])
            _ask_ai_copy_tt[1] = None
        if _ask_ai_copy_tt[0] is not None:
            _ask_ai_copy_tt[0].destroy()
            _ask_ai_copy_tt[0] = None

    ask_ai_copy_btn.bind("<Enter>", _ask_ai_show_copy_tooltip)
    ask_ai_copy_btn.bind("<Leave>", _ask_ai_hide_copy_tooltip)
    app.ask_ai_hint_var = ctk.StringVar(value="Ask questions about this meeting.")
    ask_ai_hint_lbl = ctk.CTkLabel(card, textvariable=app.ask_ai_hint_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=280, anchor="w", justify="left")
    ask_ai_hint_lbl.grid(row=1, column=3, sticky="w", padx=(UI_PAD, UI_PAD_LG), pady=(0, PAD_BELOW_SUBHEADER))
    ask_ai_content = ctk.CTkFrame(card, fg_color="transparent")
    ask_ai_content.grid(row=2, column=3, sticky="nsew", padx=(UI_PAD, UI_PAD_LG), pady=(0, UI_PAD))
    ask_ai_content.grid_rowconfigure(0, weight=1)
    ask_ai_content.grid_rowconfigure(1, weight=0)
    ask_ai_content.grid_columnconfigure(0, weight=1)
    app.ask_ai_messages_scroll = ctk.CTkScrollableFrame(ask_ai_content, fg_color=COLORS["textbox_bg"], corner_radius=8, border_width=0)
    app.ask_ai_messages_scroll.grid(row=0, column=0, sticky="nsew")
    app.ask_ai_messages_scroll.grid_columnconfigure(0, weight=1)
    ask_ai_input_row = ctk.CTkFrame(ask_ai_content, fg_color="transparent")
    ask_ai_input_row.grid(row=1, column=0, sticky="ew", pady=(UI_PAD, 0))
    ask_ai_input_row.grid_columnconfigure(0, weight=1)
    app.ask_ai_input = ctk.CTkTextbox(ask_ai_input_row, wrap="word", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), height=56, corner_radius=8, border_width=0, fg_color=COLORS["textbox_bg"])
    app.ask_ai_input.pack(side="left", fill="x", expand=True, padx=(0, UI_PAD))
    app.ask_ai_send_btn = ctk.CTkButton(ask_ai_input_row, text="\u27a4", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.body), width=40, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=lambda: _ask_ai_send(app))
    app.ask_ai_send_btn.pack(side="right")

    def _ask_ai_meeting_has_content():
        notes = (app.manual_notes.get("1.0", "end") or "").strip()
        transcript = (app.log.get("1.0", "end") or "").strip()
        summary = (app.summary_text.get("1.0", "end") or "").strip()
        return bool(notes or transcript or summary)

    def _ask_ai_input_has_text():
        return bool((app.ask_ai_input.get("1.0", "end") or "").strip())

    def _ask_ai_update_send_state():
        has_meeting_content = _ask_ai_meeting_has_content()
        has_input_text = _ask_ai_input_has_text()
        app.ask_ai_send_btn.configure(state="normal" if (has_meeting_content and has_input_text) else "disabled")
        app.ask_ai_hint_var.set("Ask questions about this meeting." if has_meeting_content else "Add transcript, notes, or summary to use Ask AI.")

    def _ask_ai_scroll_at_bottom():
        try:
            canvas = app.ask_ai_messages_scroll._parent_canvas
            top, bot = canvas.yview()
            return bot >= 0.999
        except (AttributeError, TypeError):
            return True

    def _ask_ai_scroll_to_bottom():
        try:
            app.ask_ai_messages_scroll._parent_canvas.yview_moveto(1.0)
        except AttributeError:
            pass

    def _ask_ai_show_messages(messages):
        was_at_bottom = _ask_ai_scroll_at_bottom()
        for w in app.ask_ai_messages_scroll.winfo_children():
            w.destroy()
        for m in messages or []:
            role = m.get("role") or "user"
            content = (m.get("content") or "").strip()
            if not content:
                continue
            wrap_len = 320
            frame = ctk.CTkFrame(app.ask_ai_messages_scroll, fg_color=COLORS["prompt_item_bg"] if role == "assistant" else ("gray85", "gray28"), corner_radius=8, border_width=0)
            frame.pack(fill="x", pady=4)
            frame.grid_columnconfigure(0, weight=1)
            # Who sent the message: You / AI
            sender_label = "You" if role == "user" else "AI"
            sender_color = ("gray50", "gray55") if role == "user" else ("gray55", "gray50")
            ctk.CTkLabel(frame, text=sender_label, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny, weight="bold"), text_color=sender_color, anchor="w").pack(anchor="w", padx=10, pady=(8, 2))
            # Read-only textbox so user can select and copy; same font/size as label, matches frame bg
            msg_fg = COLORS["prompt_item_bg"] if role == "assistant" else ("gray85", "gray28")
            lines_approx = max(1, 1 + content.count("\n") + len(content) // 45)
            height = min(280, max(36, 22 * lines_approx))
            txt = ctk.CTkTextbox(frame, wrap="word", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), height=int(height), corner_radius=8, border_width=0, fg_color=msg_fg)
            txt.pack(anchor="w", padx=10, pady=(0, 8), fill="x", expand=True)
            txt.insert("1.0", content)
            txt.configure(state="disabled")
        if was_at_bottom:
            root.update_idletasks()
            root.after(10, _ask_ai_scroll_to_bottom)

    def _ask_ai_clear_chat(app):
        meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        if not meeting:
            return
        if not messagebox.askyesno("Clear chat", "Clear all messages in this chat? This cannot be undone.", parent=root):
            return
        clear_ai_chat_messages(meeting)
        save_meetings(app.meetings)
        _ask_ai_show_messages([])
        app._ask_ai_update_send_state()

    def _ask_ai_copy_chat(app):
        meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        messages = (meeting or {}).get("ai_chat_messages") or []
        if not messages:
            return
        parts = []
        for m in messages:
            role = (m.get("role") or "user").capitalize()
            content = (m.get("content") or "").strip()
            if content:
                parts.append(f"{role}:\n{content}")
        if not parts:
            return
        text = "\n\n".join(parts)
        root.clipboard_clear()
        root.clipboard_append(text)

    def _ask_ai_send(app):
        api_key = get_openai_api_key()
        if not api_key:
            messagebox.showerror("API key required", "Add your OpenAI API key in Settings.", parent=root)
            return
        if not _ask_ai_meeting_has_content():
            messagebox.showwarning("No content", "Add transcript, notes, or summary to use Ask AI.", parent=root)
            return
        user_text = (app.ask_ai_input.get("1.0", "end") or "").strip()
        if not user_text:
            return
        meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        if not meeting:
            return
        ensure_meeting_has_ai_chat_messages(meeting)
        app.ask_ai_input.delete("1.0", "end")
        append_ai_chat_message(meeting, "user", user_text)
        save_meetings(app.meetings)
        messages_so_far = list(meeting["ai_chat_messages"])
        _ask_ai_show_messages(messages_so_far)
        app.ask_ai_send_btn.configure(state="disabled")
        result_holder = []
        history_for_api = [{"role": m.get("role"), "content": m.get("content")} for m in messages_so_far[:-1]]
        manual_notes_text = app.manual_notes.get("1.0", "end").strip()
        transcript_text = _text_for_meeting_action(app, app.current_meeting_id).strip()
        summary_text_content = app.summary_text.get("1.0", "end").strip()
        def worker():
            model = resolve_model(app.settings, "ask")
            ok, out = ask_meeting_ai(
                api_key,
                manual_notes_text,
                transcript_text,
                summary_text_content,
                history_for_api,
                user_text,
                model=model,
            )
            result_holder.append((ok, out))
        def check_done():
            if not result_holder:
                root.after(200, check_done)
                return
            ok, out = result_holder[0]
            app.ask_ai_send_btn.configure(state="normal" if (_ask_ai_meeting_has_content() and _ask_ai_input_has_text()) else "disabled")
            if ok:
                append_ai_chat_message(meeting, "assistant", out)
                save_meetings(app.meetings)
                _ask_ai_show_messages(meeting["ai_chat_messages"])
            else:
                messagebox.showerror("Ask AI failed", out, parent=root)
        threading.Thread(target=worker, daemon=True).start()
        root.after(200, check_done)

    app._ask_ai_show_messages = _ask_ai_show_messages
    app._ask_ai_update_send_state = _ask_ai_update_send_state
    app._update_generate_name_btn_state()
    _ask_ai_update_send_state()

    app.ask_ai_input.bind("<KeyRelease>", lambda e: app._ask_ai_update_send_state())

    def _ask_ai_on_return(event):
        if _ask_ai_meeting_has_content() and _ask_ai_input_has_text():
            _ask_ai_send(app)
            return "break"
        return None
    app.ask_ai_input.bind("<Return>", _ask_ai_on_return)

    # Column visibility toggles: list of (widget, grid_kwargs) per column
    app._transcript_column_widgets = [
        [(notes_header, {"row": 0, "column": 0, "sticky": "ew", "padx": (UI_PAD_LG, UI_PAD)}), (notes_sub, {"row": 1, "column": 0, "sticky": "ew", "padx": (UI_PAD_LG, UI_PAD), "pady": (0, PAD_BELOW_SUBHEADER)}), (app.manual_notes, {"row": 2, "column": 0, "sticky": "nsew", "padx": (UI_PAD_LG, UI_PAD), "pady": (0, UI_PAD)})],
        [(card_header, {"row": 0, "column": 1, "sticky": "ew", "padx": UI_PAD}), (transcript_sub, {"row": 1, "column": 1, "sticky": "ew", "padx": UI_PAD, "pady": (0, PAD_BELOW_SUBHEADER)}), (app.log, {"row": 2, "column": 1, "sticky": "nsew", "padx": UI_PAD, "pady": (0, UI_PAD)})],
        [(summary_header, {"row": 0, "column": 2, "sticky": "ew", "padx": (UI_PAD, UI_PAD_LG)}), (summary_options_row, {"row": 1, "column": 2, "sticky": "ew", "padx": (UI_PAD, UI_PAD_LG), "pady": (0, PAD_BELOW_AUTO_CHECKBOX)}), (app.summary_text, {"row": 2, "column": 2, "sticky": "nsew", "padx": (UI_PAD, UI_PAD), "pady": (0, UI_PAD)})],
        [(ask_ai_header, {"row": 0, "column": 3, "sticky": "ew", "padx": (UI_PAD, UI_PAD_LG)}), (ask_ai_hint_lbl, {"row": 1, "column": 3, "sticky": "w", "padx": (UI_PAD, UI_PAD_LG), "pady": (0, PAD_BELOW_SUBHEADER)}), (ask_ai_content, {"row": 2, "column": 3, "sticky": "nsew", "padx": (UI_PAD, UI_PAD_LG), "pady": (0, UI_PAD)})],
    ]

    def _apply_transcript_columns_visibility():
        visible = app.settings.get("transcript_columns_visible", [True, True, True, True])
        if len(visible) < 4:
            visible = visible + [True] * (4 - len(visible))
        for col in range(4):
            is_visible = bool(visible[col])
            if is_visible:
                card.grid_columnconfigure(col, weight=1, minsize=0, uniform="transcript_cols")
            else:
                card.grid_columnconfigure(col, weight=0, minsize=0, uniform=f"_hidden_{col}")
            for widget, kwargs in app._transcript_column_widgets[col]:
                if is_visible:
                    widget.grid(**kwargs)
                else:
                    widget.grid_remove()
        card.update_idletasks()

    def _on_column_toggle(col):
        visible = list(app.settings.get("transcript_columns_visible", [True, True, True, True]))
        if len(visible) < 4:
            visible = visible + [True] * (4 - len(visible))
        new_val = not visible[col]
        if not new_val and sum(visible) <= 1:
            app._column_toggle_vars[col].set(True)
            return
        visible[col] = new_val
        app.settings["transcript_columns_visible"] = visible
        save_settings(app.settings)
        _apply_transcript_columns_visibility()

    app._column_toggle_vars = []
    col_labels = ["Notes", "Transcript", "Summary", "Ask AI"]
    for col in range(4):
        vis = app.settings.get("transcript_columns_visible", [True, True, True, True])
        on = vis[col] if col < len(vis) else True
        var = ctk.BooleanVar(value=on)
        app._column_toggle_vars.append(var)
        sw = ctk.CTkSwitch(column_toggle_row, text=col_labels[col], variable=var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=lambda c=col: _on_column_toggle(c))
        sw.pack(side="left", padx=(0, UI_PAD_LG), pady=2)
    _apply_transcript_columns_visibility()

    # Re-apply column visibility when the card is resized/configured (e.g. moving window to another monitor)
    # so that hidden columns stay hidden and weights stay correct after DPI/layout changes.
    _column_visibility_after_id = [None]  # mutable so nested function can rebind

    def _on_card_configure(_event=None):
        aid = _column_visibility_after_id[0]
        if aid is not None:
            root.after_cancel(aid)

        def _do_apply():
            _apply_transcript_columns_visibility()
            _column_visibility_after_id[0] = None

        _column_visibility_after_id[0] = root.after(50, _do_apply)

    card.bind("<Configure>", _on_card_configure)

    def _open_find_dialog(textbox):
        txt = getattr(textbox, "_textbox", None)
        if not txt:
            return
        # Use a custom tag so the highlight is visible while the dialog has focus (sel is not drawn when widget loses focus)
        txt.tag_configure("find_highlight", background="#2563eb", foreground="white")

        def clear_highlight():
            txt.tag_remove("find_highlight", "1.0", "end")

        d = ctk.CTkToplevel(root)
        d.title("Find")
        d.transient(root)
        d.geometry("320x90")
        entry = ctk.CTkEntry(d, width=280, placeholder_text="Search…", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small))
        entry.pack(padx=12, pady=(12, 6), fill="x")
        d.after(50, entry.focus_set)  # focus after dialog is shown so search field is ready for typing

        def find_next():
            s = entry.get().strip()
            if not s:
                return
            clear_highlight()
            start = txt.index("insert")
            end_idx = txt.index("end")
            pos = txt.search(s, start, end_idx, nocase=1)
            if not pos:
                pos = txt.search(s, "1.0", start, nocase=1)
            if pos:
                end = pos + f"+{len(s)}c"
                txt.tag_add("find_highlight", pos, end)
                txt.see(pos)
                txt.mark_set("insert", end)
            else:
                messagebox.showinfo("Find", "No more matches.", parent=d)

        def close_dialog():
            clear_highlight()
            d.destroy()

        ctk.CTkButton(d, text="Find next", width=90, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=find_next).pack(pady=(0, 12))
        entry.bind("<Return>", lambda e: find_next())
        entry.bind("<Escape>", lambda e: close_dialog())
        d.protocol("WM_DELETE_WINDOW", close_dialog)

    for _tb in (app.manual_notes, app.log, app.summary_text):
        _tb.bind("<Control-f>", lambda e, w=_tb: _open_find_dialog(w))

    export_row = ctk.CTkFrame(tab_transcript, fg_color="transparent")
    export_row.pack(fill="x", pady=(UI_PAD, UI_PAD_LG), padx=UI_PAD_LG)
    _prepend_default = app.settings.get("export_prepend_meeting_date")
    if _prepend_default is None:
        _prepend_default = app.settings.get("export_prepend_date", True)
    app.export_prepend_meeting_date_var = ctk.BooleanVar(value=bool(_prepend_default))
    def _on_prepend_meeting_date_changed():
        app.settings["export_prepend_meeting_date"] = app.export_prepend_meeting_date_var.get()
        save_settings(app.settings)
    ctk.CTkCheckBox(
        export_row, text="Prepend meeting date to export file name", variable=app.export_prepend_meeting_date_var,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=_on_prepend_meeting_date_changed,
        border_width=1, corner_radius=3, checkbox_width=18, checkbox_height=18
    ).pack(side="left", padx=8, pady=4)
    ctk.CTkButton(export_row, text="Export", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=64, height=28, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_export_markdown).pack(side="left", padx=(0, 0), pady=4)
    copy_btn = ctk.CTkButton(
        export_row,
        text="Copy to Clipboard",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        width=148,
        height=28,
        corner_radius=UI_RADIUS,
        fg_color=COLORS["secondary_fg"],
        hover_color=COLORS["secondary_hover"],
        command=_copy_export_to_clipboard,
    )
    copy_btn.pack(side="left", padx=(8, 0), pady=4)

    # ----- Meeting instances: sync UI <-> current meeting, debounced save, sidebar list -----
    app._loading_meeting = False

    def sync_ui_to_current_meeting():
        """Read UI into current meeting dict; only update updated_at and re-sort when something changed."""
        mid = app.current_meeting_id
        if not mid:
            return
        meeting = get_meeting_by_id(app.meetings, mid)
        if not meeting:
            return
        new_name = (app.meeting_name_var.get() or "").strip() or "New Meeting"
        new_meeting_date = _normalize_meeting_date(
            app.meeting_date_var.get(),
            fallback=meeting.get("created_at"),
        )
        new_notes = app.manual_notes.get("1.0", "end").strip()
        if getattr(app, "recording_meeting_id", None) == mid:
            try:
                new_transcript = app.log.get("1.0", "end-1c")
            except Exception:
                new_transcript = app.log.get("1.0", "end").strip()
        else:
            new_transcript = app.log.get("1.0", "end").strip()
        new_summary = app.summary_text.get("1.0", "end").strip()
        if (
            meeting.get("meeting_name") == new_name
            and meeting.get("meeting_date") == new_meeting_date
            and meeting.get("manual_notes") == new_notes
            and meeting.get("transcript") == new_transcript
            and meeting.get("ai_summary") == new_summary
        ):
            return
        update_meeting_fields(
            meeting,
            meeting_name=new_name,
            meeting_date=new_meeting_date,
            manual_notes=new_notes,
            transcript=new_transcript,
            ai_summary=new_summary,
        )
        app.meetings.sort(key=lambda m: m.get("updated_at") or m.get("created_at") or "", reverse=True)
        # Write to disk in background so main thread never blocks on file I/O.
        _queue_meetings_save(app)

    def _do_save_meeting():
        if app._save_meeting_after_id is not None:
            try:
                root.after_cancel(app._save_meeting_after_id)
            except Exception:
                pass
            app._save_meeting_after_id = None
        sync_ui_to_current_meeting()
        meeting = get_meeting_by_id(app.meetings, app.current_meeting_id) if app.current_meeting_id else None
        if meeting:
            _set_meeting_dates_var(meeting)
        app.refresh_sidebar_meetings_list()

    def schedule_save_meeting():
        if app._loading_meeting:
            return
        if app._save_meeting_after_id is not None:
            try:
                root.after_cancel(app._save_meeting_after_id)
            except Exception:
                pass
        def run():
            app._save_meeting_after_id = None
            sync_ui_to_current_meeting()
            app.refresh_sidebar_meetings_list()
        delay_sec = app.settings.get("auto_save_delay_seconds", 1)
        delay_ms = max(1000, min(30000, int(delay_sec * 1000)))
        app._save_meeting_after_id = root.after(delay_ms, run)

    app.schedule_save_meeting = schedule_save_meeting
    app.commit_shown_meeting = _do_save_meeting

    def _set_meeting_dates_var(meeting):
        """Update the meeting date + Created / Updated line from meeting dict."""
        if not meeting:
            app.meeting_dates_var.set("")
            return
        meeting_date = _format_iso_date(meeting.get("meeting_date"))
        created = _format_iso_date(meeting.get("created_at"))
        updated = _format_iso_date(meeting.get("updated_at"))
        parts = [f"Meeting date: {meeting_date}"] if meeting_date else []
        if created:
            parts.append(f"Created: {created}")
        if updated:
            parts.append(f"Updated: {updated}")
        app.meeting_dates_var.set("  ·  ".join(parts))

    def load_meeting_to_ui(meeting):
        if not meeting:
            return
        leaving_id = getattr(app, "current_meeting_id", None)
        recording_id = getattr(app, "recording_meeting_id", None)
        # Commit the box we're leaving before swapping it, including typewriter
        # text that has not been saved yet. Same-meeting reloads (delete of
        # another row) still flush so the recording transcript is not rewound.
        if leaving_id and (
            leaving_id != meeting["id"]
            or must_flush_widget_before_leave(recording_meeting_id=recording_id, leaving_meeting_id=leaving_id)
        ):
            flush_transcript_typewriter_immediate(app)
            sync_ui_to_current_meeting()
        app._loading_meeting = True
        try:
            if not recording_id:
                cancel_transcript_typewriter_discard_pending(app)
            else:
                _cancel_transcript_typewriter_timer(app)
            app.current_meeting_id = meeting["id"]
            app.meeting_name_var.set(meeting.get("meeting_name") or "New Meeting")
            app.meeting_date_var.set(_normalize_meeting_date(meeting.get("meeting_date"), fallback=meeting.get("created_at")))
            _set_meeting_dates_var(meeting)
            app.manual_notes.delete("1.0", "end")
            app.manual_notes.insert("1.0", meeting.get("manual_notes") or "")
            app.log.delete("1.0", "end")
            transcript_content = meeting.get("transcript") or ""
            app.log.insert("1.0", transcript_content)
            app._transcript_tail = tail_after_show(
                recording_meeting_id=recording_id,
                shown_transcript=transcript_content,
                recording_tail=getattr(app, "_transcript_tail", "") or "",
            )
            app.summary_text.delete("1.0", "end")
            app.summary_text.insert("1.0", meeting.get("ai_summary") or "")
            app._update_generate_name_btn_state()
            ensure_meeting_has_ai_chat_messages(meeting)
            app._ask_ai_show_messages(meeting.get("ai_chat_messages", []))
            app._ask_ai_update_send_state()
            if recording_id and getattr(app, "running", False):
                try:
                    _paint_transcript_pulse(app, getattr(app, "_transcript_pulse_phase", 0.0))
                except Exception:
                    pass
                if getattr(app, "_transcript_pulse_id", None) is None and pulse_allowed(getattr(app, "settings", None)):
                    _start_transcript_pulse(app)
        finally:
            app._loading_meeting = False

    def _sidebar_display_name_and_date(m):
        """Return (display_name, date_str) for a meeting for the sidebar."""
        name = (m.get("meeting_name") or "New Meeting").strip()
        if len(name) > 28:
            name = name[:25] + "..."
        updated_str = _format_iso_date(m.get("updated_at"))
        date_str = f"Updated {updated_str}" if updated_str else ""
        return name, date_str

    def _update_sidebar_selection_highlight():
        """Update only the selection border on sidebar rows (no rebuild)."""
        cache = getattr(app, "_sidebar_row_cache", None)
        if not cache:
            return
        # Use frame bg for non-current so border is invisible when width=0
        no_border_color = COLORS["prompt_item_bg"]
        for mid, data in cache.items():
            is_current = mid == app.current_meeting_id
            data["row"].configure(
                border_width=2 if is_current else 0,
                border_color=COLORS["primary_fg"] if is_current else no_border_color,
            )

    def _select_meeting(meeting_id):
        if meeting_id == app.current_meeting_id:
            return
        flush_transcript_typewriter_immediate(app)
        _do_save_meeting()
        m = get_meeting_by_id(app.meetings, meeting_id)
        if m:
            load_meeting_to_ui(m)
        _update_sidebar_selection_highlight()

    def _new_meeting():
        flush_transcript_typewriter_immediate(app)
        _do_save_meeting()
        new_m = create_meeting("New Meeting")
        app.meetings.insert(0, new_m)
        _publish_meetings_now(app)
        load_meeting_to_ui(new_m)
        app.refresh_sidebar_meetings_list()

    def _delete_meeting(meeting_id, event=None):
        if not messagebox.askyesno("Delete meeting", "Delete this meeting? This cannot be undone.", parent=root):
            return
        if (
            deletion_stops_recording(getattr(app, "recording_meeting_id", None), meeting_id)
            and app.running
            and not getattr(app, "_stopping", False)
        ):
            start_stop(app)
        else:
            flush_transcript_typewriter_immediate(app)
        _do_save_meeting()
        delete_meeting_by_id(app.meetings, meeting_id)
        if not app.meetings:
            ensure_at_least_one_meeting(app.meetings)
        _publish_meetings_now(app)
        next_m = app.meetings[0] if app.meetings else None
        if next_m:
            load_meeting_to_ui(next_m)
        app.refresh_sidebar_meetings_list()

    def refresh_sidebar_meetings_list(force_full=False):
        current_ids = [m.get("id") for m in app.meetings]
        cache = getattr(app, "_sidebar_row_cache", None)
        last_ids = getattr(app, "_sidebar_last_ids", [])
        # In-place update when same set of meetings (avoids full rebuild when only order/content changed, e.g. after auto-save)
        if not force_full and cache is not None and set(last_ids) == set(current_ids):
            for mid, data in cache.items():
                m = get_meeting_by_id(app.meetings, mid)
                if m:
                    name, date_str = _sidebar_display_name_and_date(m)
                    data["name_lbl"].configure(text=name)
                    data["date_lbl"].configure(text=date_str)
            _update_sidebar_selection_highlight()
            return
        # Full rebuild when list changed or first load
        for w in app.meetings_scroll.winfo_children():
            w.destroy()
        app._sidebar_row_cache = {}
        app._sidebar_last_ids = current_ids
        for m in app.meetings:
            mid = m.get("id")
            name, date_str = _sidebar_display_name_and_date(m)
            row = ctk.CTkFrame(app.meetings_scroll, fg_color=COLORS["prompt_item_bg"], corner_radius=6, cursor="hand2")
            row.pack(fill="x", pady=2)
            row.grid_columnconfigure(0, weight=1, minsize=0)
            row.grid_columnconfigure(1, weight=0, minsize=32)
            row.grid_rowconfigure(0, weight=0)
            row.grid_rowconfigure(1, weight=0)
            is_current = mid == app.current_meeting_id
            if is_current:
                row.configure(border_width=2, border_color=COLORS["primary_fg"])
            lbl = ctk.CTkLabel(row, text=name, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), anchor="w")
            lbl.grid(row=0, column=0, sticky="ew", padx=(UI_PAD, 4), pady=(4, 0))
            date_lbl = ctk.CTkLabel(row, text=date_str, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), anchor="w", text_color="gray")
            date_lbl.grid(row=1, column=0, sticky="ew", padx=(UI_PAD, 4), pady=(0, 4))
            del_btn = ctk.CTkButton(row, text="\u2715", width=28, height=28, font=ctk.CTkFont(size=F.tiny), corner_radius=4, fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"])
            del_btn.grid(row=0, column=1, rowspan=2, padx=(0, 4), pady=4)
            del_btn.configure(command=lambda mid=mid: _delete_meeting(mid))
            row.bind("<Button-1>", lambda e, mid=mid: _select_meeting(mid))
            lbl.bind("<Button-1>", lambda e, mid=mid: _select_meeting(mid))
            date_lbl.bind("<Button-1>", lambda e, mid=mid: _select_meeting(mid))
            app._sidebar_row_cache[mid] = {"row": row, "name_lbl": lbl, "date_lbl": date_lbl}
        app.new_meeting_btn.configure(command=_new_meeting)
        _update_sidebar_selection_highlight()
        if getattr(app, "_update_sidebar_scrollbar_visibility", None) is not None:
            root.after_idle(app._update_sidebar_scrollbar_visibility)

    app.refresh_sidebar_meetings_list = refresh_sidebar_meetings_list
    refresh_sidebar_meetings_list()
    load_meeting_to_ui(get_meeting_by_id(app.meetings, app.current_meeting_id))

    def _on_meeting_name_changed(*args):
        schedule_save_meeting()
        _refresh_recording_status(app)
    app.meeting_name_var.trace_add("write", _on_meeting_name_changed)

    def _on_manual_notes_changed(event=None):
        schedule_save_meeting()
        app._ask_ai_update_send_state()
    app.manual_notes.bind("<KeyRelease>", _on_manual_notes_changed)
    def _on_transcript_changed(event=None):
        schedule_save_meeting()
        app._ask_ai_update_send_state()
    app.log.bind("<KeyRelease>", _on_transcript_changed)
    def _on_summary_changed(event=None):
        schedule_save_meeting()
        app._update_generate_name_btn_state()
        app._ask_ai_update_send_state()
    app.summary_text.bind("<KeyRelease>", _on_summary_changed)

    # AI Prompts tab
    prompts_header = ctk.CTkFrame(tab_prompts, fg_color="transparent")
    prompts_header.pack(fill="x", padx=UI_PAD_LG, pady=(UI_PAD, 4))
    ctk.CTkLabel(prompts_header, text=f"Custom prompt templates for AI Summary. Use {TRANSCRIPT_PLACEHOLDER} for the transcript and {MANUAL_NOTES_PLACEHOLDER} for manual notes from the Transcript tab.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=1000, anchor="w", justify="left").pack(anchor="w", side="left", fill="x", expand=True, padx=(0, UI_PAD))
    prompts_scroll = ctk.CTkScrollableFrame(tab_prompts, fg_color="transparent")
    prompts_scroll.pack(fill="both", expand=True, padx=UI_PAD_LG, pady=UI_PAD)

    def refresh_prompts_list():
        for w in prompts_scroll.winfo_children():
            w.destroy()
        prompts_list = load_prompts()
        _refresh_summary_prompt_menu()
        if not prompts_list:
            ctk.CTkLabel(prompts_scroll, text="No prompts yet. Click 'Add prompt' to create one.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray").pack(anchor="w", padx=UI_PAD, pady=8)
        for p in prompts_list:
            row = ctk.CTkFrame(prompts_scroll, fg_color=COLORS["prompt_item_bg"], corner_radius=UI_RADIUS)
            row.pack(fill="x", pady=6)
            ctk.CTkLabel(row, text=p.get("name", "Unnamed"), font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.body, weight="bold"), anchor="w").pack(side="left", padx=(UI_PAD_LG, 8), pady=UI_PAD)
            def _edit(pid=p["id"]):
                _open_edit_prompt_dialog(root, pid, refresh_prompts_list, UI_PAD, UI_RADIUS, UI_FONT_FAMILY, F, COLORS)
            def _delete(pid=p["id"], pname=p.get("name", "?")):
                if not messagebox.askyesno("Delete prompt", f"Delete prompt '{pname}'?"):
                    return
                if delete_prompt(pid):
                    refresh_prompts_list()
                    messagebox.showinfo("Deleted", "Prompt deleted.")
            ctk.CTkButton(row, text="Edit", width=60, height=28, font=ctk.CTkFont(family=UI_FONT_FAMILY), corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_edit).pack(side="right", padx=4, pady=UI_PAD)
            ctk.CTkButton(row, text="Delete", width=60, height=28, font=ctk.CTkFont(family=UI_FONT_FAMILY), corner_radius=UI_RADIUS, fg_color=COLORS["danger_fg"], hover_color=COLORS["danger_hover"], command=_delete).pack(side="right", padx=(0, UI_PAD_LG), pady=UI_PAD)

    def add_new_prompt():
        _open_edit_prompt_dialog(root, None, refresh_prompts_list, UI_PAD, UI_RADIUS, UI_FONT_FAMILY, F, COLORS)

    ctk.CTkButton(prompts_header, text="Add prompt", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=add_new_prompt, width=92).pack(side="right")
    refresh_prompts_list()

    # Settings tab
    settings_card = ctk.CTkScrollableFrame(tab_settings, fg_color="transparent")
    settings_card.pack(fill="both", expand=True, padx=UI_PAD_LG, pady=UI_PAD)

    # Interface scale (backup when auto DPI makes UI too large or too small)
    UI_SCALE_OPTIONS = [
        ("Auto (recommended)", None),
        ("70%", 0.7),
        ("80%", 0.8),
        ("90%", 0.9),
        ("100%", 1.0),
        ("110%", 1.1),
        ("125%", 1.25),
        ("150%", 1.5),
    ]
    scale_labels = [t[0] for t in UI_SCALE_OPTIONS]
    label_to_scale = {t[0]: t[1] for t in UI_SCALE_OPTIONS}
    _ui_scale_val = app.settings.get("ui_scale")
    if _ui_scale_val is None:
        _initial_scale_label = "Auto (recommended)"
    else:
        _closest = min(UI_SCALE_OPTIONS[1:], key=lambda t: abs((t[1] or 1.0) - _ui_scale_val))
        _initial_scale_label = _closest[0]
    ctk.CTkLabel(settings_card, text="Interface scale", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(settings_card, text="If the app looks too large or too small on your display, choose a fixed scale. Restart the app for changes to take effect.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=520, anchor="w", justify="left").pack(anchor="w", pady=(0, 6))
    app.ui_scale_var = ctk.StringVar(value=_initial_scale_label)
    def _on_ui_scale_change(choice):
        val = label_to_scale.get(choice)
        app.settings["ui_scale"] = val
        save_settings(app.settings)
        messagebox.showinfo("Scale saved", "Restart the app for the new scale to take effect.", parent=root)
    app.ui_scale_menu = ctk.CTkOptionMenu(settings_card, values=scale_labels, variable=app.ui_scale_var, width=220, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=_on_ui_scale_change)
    app.ui_scale_menu.pack(anchor="w", pady=(0, UI_PAD_LG))

    # Incognito / discreet capture chrome
    ctk.CTkLabel(
        settings_card,
        text="Quieter capture chrome for shared spaces: calm start/stop control, no red recording pulse, bland status. Capture still works the same.",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        text_color="gray",
        wraplength=520,
        anchor="w",
        justify="left",
    ).pack(anchor="w", pady=(0, 6))
    app.discreet_mode_var = ctk.BooleanVar(value=bool(app.settings.get("discreet_mode", False)))

    def _on_discreet_mode_toggle():
        app.settings["discreet_mode"] = bool(app.discreet_mode_var.get())
        save_settings(app.settings)
        _safe_apply_discreet_chrome(app)

    app.discreet_mode_switch = ctk.CTkSwitch(
        settings_card,
        text="Incognito mode",
        variable=app.discreet_mode_var,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        command=_on_discreet_mode_toggle,
    )
    app.discreet_mode_switch.pack(anchor="w", pady=(0, UI_PAD_LG))

    # Auto-save delay
    ctk.CTkLabel(settings_card, text="Auto-save delay", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(settings_card, text="How long to wait after edits before saving the current meeting (notes, transcript, AI summary).", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=520, anchor="w", justify="left").pack(anchor="w", pady=(0, 6))
    _auto_save_options = ["1 second", "2 seconds", "3 seconds", "5 seconds", "10 seconds"]
    _auto_save_seconds = [1, 2, 3, 5, 10]
    _auto_save_val = app.settings.get("auto_save_delay_seconds", 3)
    _closest_i = min(range(len(_auto_save_seconds)), key=lambda i: abs(_auto_save_seconds[i] - _auto_save_val))
    _auto_save_initial = _auto_save_options[_closest_i]
    app.auto_save_delay_var = ctk.StringVar(value=_auto_save_initial)
    def _on_auto_save_delay_change(choice):
        sec = next((s for o, s in zip(_auto_save_options, _auto_save_seconds) if o == choice), 3)
        app.settings["auto_save_delay_seconds"] = sec
        save_settings(app.settings)
    app.auto_save_delay_menu = ctk.CTkOptionMenu(settings_card, values=_auto_save_options, variable=app.auto_save_delay_var, width=160, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=_on_auto_save_delay_change)
    app.auto_save_delay_menu.pack(anchor="w", pady=(0, UI_PAD_LG))

    # OpenAI API key (stored securely in user app data)
    ctk.CTkLabel(settings_card, text="OpenAI API key", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(settings_card, text="Required for AI Summary. Stored on this device only.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=520, anchor="w", justify="left").pack(anchor="w", pady=(0, 6))
    api_key_row = ctk.CTkFrame(settings_card, fg_color="transparent")
    api_key_row.pack(fill="x", pady=(0, UI_PAD_LG))
    app.openai_key_entry = ctk.CTkEntry(api_key_row, width=400, height=32, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), show="•", placeholder_text="Enter key to save, or leave blank to keep existing")
    app.openai_key_entry.pack(side="left", padx=(0, UI_PAD))
    def _save_openai_key():
        key = app.openai_key_entry.get().strip()
        if set_openai_api_key(key):
            app.openai_key_entry.delete(0, "end")
            app.openai_key_entry.configure(placeholder_text="Saved. Key is stored on this device only.")
            app.openai_key_status_label.configure(text="A key is already saved. Enter a new key and click Save key to replace it.")
            _set_openai_models_enabled(True)
            _refresh_openai_models(force=True)
        else:
            messagebox.showerror("Save failed", "Could not save API key. Check write access to app data folder.", parent=root)
    def _clear_openai_key():
        if not messagebox.askyesno("Clear API key", "Remove the stored API key from this device? You can add it again later.", parent=root):
            return
        if clear_openai_api_key():
            app.openai_key_entry.delete(0, "end")
            app.openai_key_entry.configure(placeholder_text="Enter key to save, or leave blank to keep existing")
            app.openai_key_status_label.configure(text="No key saved yet. Get an API key from platform.openai.com and paste it above.")
            if getattr(app, "_set_openai_models_enabled", None):
                app._set_openai_models_enabled(False)
        else:
            messagebox.showerror("Clear failed", "Could not remove the API key file.", parent=root)
    ctk.CTkButton(api_key_row, text="Save key", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=84, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=_save_openai_key).pack(side="left")
    ctk.CTkButton(api_key_row, text="Clear key", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=84, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_clear_openai_key).pack(side="left", padx=(UI_PAD, 0))
    status_text = "A key is already saved. Enter a new key and click Save key to replace it." if get_openai_api_key() else "No key saved yet. Get an API key from platform.openai.com and paste it above."
    app.openai_key_status_label = ctk.CTkLabel(settings_card, text=status_text, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=520, anchor="w", justify="left")
    app.openai_key_status_label.pack(anchor="w", pady=(0, UI_PAD))

    # OpenAI models (per-feature pickers; list cached from models.list)
    ctk.CTkLabel(settings_card, text="AI models", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(UI_PAD, 4))
    ctk.CTkLabel(
        settings_card,
        text="Choose OpenAI models for Summary, Ask AI, and export naming. Recommended models refresh from your API key.",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        text_color="gray",
        wraplength=520,
        anchor="w",
        justify="left",
    ).pack(anchor="w", pady=(0, 6))

    app._openai_model_rows = []
    app._openai_models_refreshing = False
    _openai_feature_defs = (
        ("summary", "openai_model_summary", "openai_model_summary_explicit", "AI Summary"),
        ("ask", "openai_model_ask", "openai_model_ask_explicit", "Ask AI"),
        ("export", "openai_model_export", "openai_model_export_explicit", "Export naming"),
    )
    for _feature, model_key, explicit_key, label in _openai_feature_defs:
        row = ctk.CTkFrame(settings_card, fg_color="transparent")
        row.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(row, text=f"{label}:", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=110, anchor="w").pack(side="left")
        var = ctk.StringVar(value=app.settings.get(model_key, FALLBACK_MODEL))
        menu = ctk.CTkOptionMenu(
            row,
            values=[FALLBACK_MODEL, CUSTOM_OPTION],
            variable=var,
            width=220,
            font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        )
        menu.pack(side="left", padx=(0, UI_PAD))
        custom_entry = ctk.CTkEntry(
            row,
            width=180,
            height=28,
            font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
            placeholder_text="Model ID",
        )
        app._openai_model_rows.append(
            {
                "feature": _feature,
                "model_key": model_key,
                "explicit_key": explicit_key,
                "var": var,
                "menu": menu,
                "custom_entry": custom_entry,
            }
        )

    models_action_row = ctk.CTkFrame(settings_card, fg_color="transparent")
    models_action_row.pack(fill="x", pady=(4, 0))
    app.openai_models_status_var = ctk.StringVar(value="")
    app.openai_models_status_label = ctk.CTkLabel(
        models_action_row,
        textvariable=app.openai_models_status_var,
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny),
        text_color="gray",
        wraplength=400,
        anchor="w",
        justify="left",
    )
    app.openai_models_status_label.pack(side="left", padx=(0, UI_PAD))
    app.openai_models_refresh_btn = ctk.CTkButton(
        models_action_row,
        text="Refresh models",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        width=120,
        height=32,
        corner_radius=UI_RADIUS,
        fg_color=COLORS["primary_fg"],
        hover_color=COLORS["primary_hover"],
    )
    app.openai_models_refresh_btn.pack(side="left")
    ctk.CTkLabel(settings_card, text="", height=8).pack()

    def _openai_models_status_text(error, fetched_at, from_cache):
        parts = []
        if fetched_at:
            try:
                ts = datetime.fromtimestamp(float(fetched_at))
                parts.append(f"Last updated {ts.strftime('%Y-%m-%d %H:%M')}")
            except Exception:
                pass
        if error and from_cache:
            parts.append("Couldn't refresh — using cached list")
        elif error:
            parts.append(f"Couldn't refresh: {error}")
        return ". ".join(parts)

    def _sync_openai_model_menus():
        recommended = getattr(app, "_openai_recommended", None) or [FALLBACK_MODEL]
        settings_changed = False
        for row in app._openai_model_rows:
            current = (app.settings.get(row["model_key"]) or FALLBACK_MODEL).strip()
            if current.startswith("gpt-") and not is_chat_model(current):
                current = recommended[0] if recommended else FALLBACK_MODEL
                app.settings[row["model_key"]] = current
                app.settings[row["explicit_key"]] = False
                settings_changed = True
            values = menu_values_for_model(recommended, current)
            row["menu"].configure(values=values)
            if current in values and current != CUSTOM_OPTION:
                row["var"].set(current)
                row["custom_entry"].pack_forget()
            else:
                row["var"].set(CUSTOM_OPTION)
                row["custom_entry"].pack(side="left", padx=(0, UI_PAD))
                row["custom_entry"].delete(0, "end")
                row["custom_entry"].insert(0, current)
        if settings_changed:
            save_settings(app.settings)

    def _set_openai_models_enabled(enabled):
        state = "normal" if enabled else "disabled"
        for row in app._openai_model_rows:
            row["menu"].configure(state=state)
            row["custom_entry"].configure(state=state)
        app.openai_models_refresh_btn.configure(state=state if not app._openai_models_refreshing else "disabled")
        if not enabled:
            app.openai_models_status_var.set("Add an API key to load models.")

    def _on_openai_model_picker_change(feature, choice):
        row = next(r for r in app._openai_model_rows if r["feature"] == feature)
        if choice == CUSTOM_OPTION:
            row["custom_entry"].pack(side="left", padx=(0, UI_PAD))
            row["custom_entry"].focus()
            return
        row["custom_entry"].pack_forget()
        app.settings[row["model_key"]] = choice
        app.settings[row["explicit_key"]] = True
        save_settings(app.settings)

    def _on_openai_custom_model_commit(feature):
        row = next(r for r in app._openai_model_rows if r["feature"] == feature)
        custom = (row["custom_entry"].get() or "").strip()
        if not custom:
            return
        if custom.startswith("gpt-") and not is_chat_model(custom):
            messagebox.showwarning(
                "Unsupported model",
                f"'{custom}' is not available for Chat Completions in this app "
                "(*-pro models require OpenAI's Responses API). Pick a model from the list "
                "or enter a chat-capable model ID.",
                parent=root,
            )
            return
        app.settings[row["model_key"]] = custom
        app.settings[row["explicit_key"]] = True
        save_settings(app.settings)
        _sync_openai_model_menus()

    for row in app._openai_model_rows:
        feat = row["feature"]

        def _make_picker_cmd(f):
            return lambda choice: _on_openai_model_picker_change(f, choice)

        row["menu"].configure(command=_make_picker_cmd(feat))
        row["custom_entry"].bind("<FocusOut>", lambda _e, f=feat: _on_openai_custom_model_commit(f))
        row["custom_entry"].bind("<Return>", lambda _e, f=feat: _on_openai_custom_model_commit(f))

    def _refresh_openai_models(force=False):
        api_key = get_openai_api_key()
        if not api_key:
            _set_openai_models_enabled(False)
            return
        if app._openai_models_refreshing:
            return
        app._openai_models_refreshing = True
        app.openai_models_refresh_btn.configure(state="disabled")
        app.openai_models_status_var.set("Refreshing…")
        result_holder = []

        def worker():
            result_holder.append(refresh_models(api_key, force=force))

        def check_done():
            if not result_holder:
                root.after(200, check_done)
                return
            model_ids, recommended, error, from_cache, fetched_at = result_holder[0]
            app._openai_recommended = recommended or [FALLBACK_MODEL]
            if apply_auto_upgrade(app.settings, recommended_default(model_ids)):
                save_settings(app.settings)
            app.openai_models_status_var.set(_openai_models_status_text(error, fetched_at, from_cache))
            _sync_openai_model_menus()
            app._openai_models_refreshing = False
            app.openai_models_refresh_btn.configure(state="normal")

        threading.Thread(target=worker, daemon=True).start()
        root.after(200, check_done)

    app._refresh_openai_models = _refresh_openai_models
    app._set_openai_models_enabled = _set_openai_models_enabled
    app.openai_models_refresh_btn.configure(command=lambda: _refresh_openai_models(force=True))

    _cache = load_cache()
    if _cache and _cache.get("model_ids"):
        app._openai_recommended = recommended_models(_cache["model_ids"]) or [FALLBACK_MODEL]
        app.openai_models_status_var.set(_openai_models_status_text(None, _cache.get("fetched_at"), True))
    else:
        app._openai_recommended = [FALLBACK_MODEL]
    _sync_openai_model_menus()
    _set_openai_models_enabled(bool(get_openai_api_key()))

    # Updates: check for new version (GitHub or JSON URL) and prompt to download
    ctk.CTkLabel(settings_card, text="Updates", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(settings_card, text="Check for a newer version and open the download page in your browser.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=520, anchor="w", justify="left").pack(anchor="w", pady=(0, 6))
    update_row = ctk.CTkFrame(settings_card, fg_color="transparent")
    update_row.pack(fill="x", pady=(0, UI_PAD_LG))
    app.update_check_status_var = ctk.StringVar(value="")
    app.update_check_status_label = ctk.CTkLabel(update_row, textvariable=app.update_check_status_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", wraplength=400, anchor="w", justify="left")
    app.update_check_status_label.pack(side="left", padx=(0, UI_PAD))

    def _on_update_check_result(has_update, latest_version, download_url, error, from_startup=False):
        app.update_check_status_var.set("")
        if error:
            if not from_startup:
                messagebox.showerror("Update check", f"Could not check for updates: {error}", parent=root)
            return
        if has_update and latest_version and download_url:
            if messagebox.askyesno("Update available", f"A new version ({latest_version}) is available. Open the download page in your browser?", parent=root):
                try:
                    webbrowser.open(download_url)
                except Exception:
                    messagebox.showerror("Open link", "Could not open the link. Copy it from the release page.", parent=root)
        elif not from_startup:
            messagebox.showinfo("Up to date", f"You're running the latest version (v{app_version}).", parent=root)

    def _do_check_for_updates(from_startup=False):
        app.update_check_status_var.set("Checking…")
        result_holder = [None]

        def on_done():
            app.update_check_status_var.set("")
            r = result_holder[0]
            if r is None:
                return
            has_update, latest_version, download_url, error = r
            _on_update_check_result(has_update, latest_version, download_url, error, from_startup=from_startup)

        def worker():
            result_holder[0] = check_for_updates(app_version)
            try:
                root.after(0, on_done)
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    ctk.CTkButton(update_row, text="Check for updates", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), width=140, height=32, corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=lambda: _do_check_for_updates(from_startup=False)).pack(side="left")

    ctk.CTkLabel(settings_card, text="Problem reporting", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(UI_PAD_LG, 4))
    ctk.CTkLabel(
        settings_card,
        text="After a crash, email focuses on that error (traceback + short log). “Report a problem…” sends a broader log-based report. Uses mailto: (long drafts may be clipped; full text copied to clipboard when clipped). Set RAPID_SCRIBE_REPORT_EMAIL or edit app/error_report.py.",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        text_color="gray",
        wraplength=520,
        anchor="w",
        justify="left",
    ).pack(anchor="w", pady=(0, 6))

    def _report_problem_manual():
        note = simpledialog.askstring(
            "Report a problem",
            "Optional: describe what happened (you can leave this blank):",
            parent=root,
        )
        try:
            open_problem_report(root, user_note=(note or "").strip())
        except Exception as e:
            messagebox.showerror("Report failed", str(e), parent=root)

    report_row = ctk.CTkFrame(settings_card, fg_color="transparent")
    report_row.pack(fill="x", pady=(0, UI_PAD_LG))
    ctk.CTkButton(
        report_row,
        text="Report a problem…",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        width=160,
        height=32,
        corner_radius=UI_RADIUS,
        fg_color=COLORS["secondary_fg"],
        hover_color=COLORS["secondary_hover"],
        command=_report_problem_manual,
    ).pack(side="left")

    # Run update check once in background shortly after startup; only prompt if a newer version exists
    def _run_startup_update_check():
        _do_check_for_updates(from_startup=True)
    root.after(3000, _run_startup_update_check)

    def _run_startup_openai_models_refresh():
        if get_openai_api_key():
            _refresh_openai_models(force=False)
    root.after(4000, _run_startup_openai_models_refresh)

    ctk.CTkLabel(settings_card, text="Audio leveling", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(
        settings_card,
        text="Leveling on/off is a developer toggle — edit app/dev_config.py (LEVELING_ENABLED) and restart. Sensitivity and silence guard below are saved per-device for calibration.",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        text_color="gray",
        wraplength=520,
        anchor="w",
        justify="left",
    ).pack(anchor="w", pady=(0, 6))
    # Hidden var kept for calibration/profile code; on/off controlled by dev_config.LEVELING_ENABLED.
    app.audio_auto_level_var = ctk.BooleanVar(value=True)
    app.input_sensitivity_var = ctk.DoubleVar(value=max(0.5, min(3.0, float(app.settings.get("input_sensitivity", 1.0)))))
    app.input_sensitivity_label_var = ctk.StringVar(value="")
    def _render_input_sensitivity_label():
        app.input_sensitivity_label_var.set(f"Input sensitivity: {int(round(app.input_sensitivity_var.get() * 100))}%")
    _render_input_sensitivity_label()
    ctk.CTkLabel(settings_card, textvariable=app.input_sensitivity_label_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small)).pack(anchor="w")
    app.input_sensitivity_slider = ctk.CTkSlider(settings_card, from_=0.5, to=3.0, number_of_steps=50, variable=app.input_sensitivity_var, width=280)
    app.input_sensitivity_slider.pack(anchor="w", pady=(0, 8))
    app.min_rms_var = ctk.DoubleVar(value=max(0.001, min(0.05, float(app.settings.get("min_rms_transcribe", 0.005)))))
    app.min_rms_label_var = ctk.StringVar(value="")
    def _render_min_rms_label():
        app.min_rms_label_var.set(f"Silence guard (skip below RMS): {app.min_rms_var.get():.4f}")
    _render_min_rms_label()
    ctk.CTkLabel(settings_card, textvariable=app.min_rms_label_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small)).pack(anchor="w")
    app.min_rms_slider = ctk.CTkSlider(settings_card, from_=0.001, to=0.02, number_of_steps=38, variable=app.min_rms_var, width=280)
    app.min_rms_slider.pack(anchor="w", pady=(0, UI_PAD_LG))

    ctk.CTkLabel(settings_card, text="Capture mode", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.header, weight="bold")).pack(anchor="w", pady=(0, 4))
    ctk.CTkLabel(settings_card, text="Meeting = in-process mic + system audio (WASAPI loopback on Windows; PulseAudio/PipeWire monitor source on Linux). Loopback device below applies to Meeting mode.", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), text_color="gray", wraplength=520, anchor="w", justify="left").pack(anchor="w", pady=(0, UI_PAD))
    mode_values = ["Default input", "Loopback (system audio)", "Meeting (mic + loopback)"]
    mode_to_val = {AUDIO_MODE_DEFAULT: mode_values[0], AUDIO_MODE_LOOPBACK: mode_values[1], AUDIO_MODE_MEETING: mode_values[2]}
    val_to_mode = {v: k for k, v in mode_to_val.items()}
    app.audio_mode_var = ctk.StringVar(value=mode_to_val.get(app.settings.get("audio_mode")) or ("Meeting (mic + loopback)" if app.settings.get("audio_mode") == "meeting_ffmpeg" else mode_values[0]))
    app.audio_mode_menu = ctk.CTkOptionMenu(settings_card, values=mode_values, variable=app.audio_mode_var, width=320, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=lambda v: _apply_settings(app))
    app.audio_mode_menu.pack(anchor="w", pady=(0, 6))

    ctk.CTkLabel(
        settings_card,
        text="Chunking pathway and noise leveling are developer settings — edit app/dev_config.py and restart to change.",
        font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small),
        text_color="gray",
        wraplength=520,
        anchor="w",
        justify="left",
    ).pack(anchor="w", pady=(0, UI_PAD_LG))

    ctk.CTkLabel(settings_card, text="Meeting microphone (used when Capture mode = Meeting)", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small, weight="bold")).pack(anchor="w", pady=(UI_PAD, 4))
    # Device lists loaded in background so main thread never blocks on enumeration.
    app.meeting_mic_var = ctk.StringVar(value="System Default")
    app.meeting_mic_menu = ctk.CTkOptionMenu(settings_card, values=["System Default", "Loading…"], variable=app.meeting_mic_var, width=400, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=lambda v: _apply_settings(app))
    app.meeting_mic_menu.pack(anchor="w", pady=(0, UI_PAD_LG))

    profile_row = ctk.CTkFrame(settings_card, fg_color="transparent")
    profile_row.pack(fill="x", pady=(0, UI_PAD_LG))
    app.calibration_status_var = ctk.StringVar(value="")
    app.calibration_status_label = ctk.CTkLabel(profile_row, textvariable=app.calibration_status_var, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.tiny), text_color="gray", anchor="w")
    app.calibration_status_label.pack(side="left", padx=(0, UI_PAD))

    def _profile_key_for_selected_mic():
        v = app.meeting_mic_var.get().strip() if getattr(app, "meeting_mic_var", None) else "System Default"
        return f"meeting:{v or 'System Default'}"

    def _save_profile_from_current_controls():
        key = _profile_key_for_selected_mic()
        profiles = dict(app.settings.get("audio_device_profiles", {}))
        profiles[key] = {
            "input_sensitivity": max(0.5, min(3.0, float(app.input_sensitivity_var.get()))),
            "min_rms_transcribe": max(0.001, min(0.05, float(app.min_rms_var.get()))),
            "audio_auto_level": bool(app.audio_auto_level_var.get()),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        app.settings["audio_device_profiles"] = profiles

    def _apply_saved_profile_for_selected_mic():
        profiles = app.settings.get("audio_device_profiles", {})
        p = profiles.get(_profile_key_for_selected_mic())
        if not isinstance(p, dict):
            messagebox.showinfo("No profile", "No saved profile for this microphone yet.", parent=root)
            return
        app.audio_auto_level_var.set(bool(p.get("audio_auto_level", app.audio_auto_level_var.get())))
        app.input_sensitivity_var.set(max(0.5, min(3.0, float(p.get("input_sensitivity", app.input_sensitivity_var.get())))))
        app.min_rms_var.set(max(0.001, min(0.05, float(p.get("min_rms_transcribe", app.min_rms_var.get())))))
        _render_input_sensitivity_label()
        _render_min_rms_label()
        _apply_settings(app)
        app.calibration_status_var.set("Applied saved profile.")

    def _run_mic_calibration():
        if app.running:
            messagebox.showwarning("Stop recording first", "Stop the current recording before calibration.", parent=root)
            return
        dev_idx = None
        meeting_val = app.meeting_mic_var.get()
        if meeting_val and meeting_val != "System Default" and ":" in meeting_val:
            try:
                dev_idx = int(meeting_val.split(":")[0].strip())
            except ValueError:
                dev_idx = None
        if not messagebox.askyesno(
            "Mic calibration",
            "Calibration takes about 13 seconds.\n\n1) Stay silent for 5 seconds.\n2) Speak normally for 8 seconds.\n\nStart now?",
            parent=root,
        ):
            return
        app.calibration_status_var.set("Calibrating: measuring silence (5s)...")

        def worker():
            try:
                silence = sd.rec(int(SAMPLE_RATE * 5), samplerate=SAMPLE_RATE, channels=1, dtype=np.float32, device=dev_idx, blocking=True)
                silence_rms = float(np.sqrt(np.mean(np.asarray(silence, dtype=np.float64) ** 2)))
                root.after(0, lambda: app.calibration_status_var.set("Calibrating: speak normally (8s)..."))
                speech = sd.rec(int(SAMPLE_RATE * 8), samplerate=SAMPLE_RATE, channels=1, dtype=np.float32, device=dev_idx, blocking=True)
                speech_rms = float(np.sqrt(np.mean(np.asarray(speech, dtype=np.float64) ** 2)))
                if speech_rms <= 1e-6:
                    raise RuntimeError("No usable microphone signal detected.")
                target = 0.06
                sensitivity = max(0.5, min(3.0, target / max(speech_rms, 1e-6)))
                min_rms = max(0.001, min(0.02, max(0.0012, silence_rms * 3.0)))

                def done():
                    app.input_sensitivity_var.set(sensitivity)
                    app.min_rms_var.set(min_rms)
                    app.audio_auto_level_var.set(True)
                    _render_input_sensitivity_label()
                    _render_min_rms_label()
                    _save_profile_from_current_controls()
                    _apply_settings(app)
                    app.calibration_status_var.set(
                        f"Calibration saved. Silence RMS={silence_rms:.4f}, Speech RMS={speech_rms:.4f}"
                    )

                root.after(0, done)
            except Exception as e:
                root.after(0, lambda: app.calibration_status_var.set(f"Calibration failed: {e}"))

        threading.Thread(target=worker, daemon=True).start()

    ctk.CTkButton(profile_row, text="Calibrate mic", width=106, height=30, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), corner_radius=UI_RADIUS, fg_color=COLORS["primary_fg"], hover_color=COLORS["primary_hover"], command=_run_mic_calibration).pack(side="right")
    ctk.CTkButton(profile_row, text="Apply saved profile", width=130, height=30, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), corner_radius=UI_RADIUS, fg_color=COLORS["secondary_fg"], hover_color=COLORS["secondary_hover"], command=_apply_saved_profile_for_selected_mic).pack(side="right", padx=(0, 8))

    ctk.CTkLabel(settings_card, text="Loopback device (used for Loopback mode and for Meeting mode)", font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small, weight="bold")).pack(anchor="w", pady=(UI_PAD, 4))
    app.loopback_device_var = ctk.StringVar(value="System Default")
    app.loopback_device_menu = ctk.CTkOptionMenu(settings_card, values=["System Default", "Loading…"], variable=app.loopback_device_var, width=400, font=ctk.CTkFont(family=UI_FONT_FAMILY, size=F.small), command=lambda v: _apply_settings(app))
    app.loopback_device_menu.pack(anchor="w", pady=(0, UI_PAD))

    def _populate_devices_ui():
        """Run on main thread after background device enumeration; update menus and capture info label."""
        r = getattr(app, "_devices_result", None)
        if r is None:
            return
        app.meeting_mic_menu.configure(values=r["input_options"])
        if r.get("meeting_mic_value"):
            app.meeting_mic_var.set(r["meeting_mic_value"])
        app.loopback_device_menu.configure(values=r["loopback_options"])
        if r.get("loopback_value"):
            app.loopback_device_var.set(r["loopback_value"])
        app.capture_dev_info_var.set(r["dev_info"])
        if app._devices_poll_id is not None:
            try:
                root.after_cancel(app._devices_poll_id)
            except Exception:
                pass
            app._devices_poll_id = None

    def _poll_devices_ready():
        if getattr(app, "_devices_result", None) is not None:
            _populate_devices_ui()
            return
        app._devices_poll_id = root.after(100, _poll_devices_ready)

    # Thread was started early (before widget construction). Begin polling now that
    # _populate_devices_ui and the Settings widgets it references are fully defined.
    app._devices_poll_id = root.after(100, _poll_devices_ready)

    def _apply_settings(app):
        mode_str = app.audio_mode_var.get()
        mode = val_to_mode.get(mode_str, AUDIO_MODE_DEFAULT)
        meeting_val = app.meeting_mic_var.get()
        meeting_idx = None
        if meeting_val and meeting_val != "System Default" and ":" in meeting_val:
            try:
                meeting_idx = int(meeting_val.split(":")[0].strip())
            except ValueError:
                pass
        loopback_val = app.loopback_device_var.get()
        loopback_idx = None
        if loopback_val and loopback_val != "System Default" and ":" in loopback_val and not loopback_val.startswith("(Error:"):
            try:
                loopback_idx = int(loopback_val.split(":")[0].strip())
            except ValueError:
                pass
        _render_input_sensitivity_label()
        _render_min_rms_label()
        app.settings = {
            **app.settings,
            "audio_mode": mode,
            "meeting_mic_device": meeting_idx,
            "loopback_device_index": loopback_idx,
            "input_sensitivity": max(0.5, min(3.0, float(app.input_sensitivity_var.get()))),
            "min_rms_transcribe": max(0.001, min(0.05, float(app.min_rms_var.get()))),
            "adaptive_audio_gating": True,
        }
        _save_profile_from_current_controls()
        save_settings(app.settings)

    app.input_sensitivity_slider.configure(command=lambda _v: _apply_settings(app))
    app.min_rms_slider.configure(command=lambda _v: _apply_settings(app))

    # Keep vars for internal status updates, but hide footer lines in the Transcript page UI.
    app.capture_dev_info_var = ctk.StringVar(value="Capture: … (loading…)")
    app.model_status_warning_color = COLORS["error_text"][1]
    app.model_status_label = None
    # Model status and Record button are updated by _startup_check_done after background check (and optional load).

    def _on_app_close():
        """Flush the recording transcript and stop capture before the window goes away."""
        try:
            flush_transcript_typewriter_immediate(app)
        except Exception:
            pass
        commit = getattr(app, "commit_shown_meeting", None)
        if callable(commit):
            try:
                commit()
            except Exception:
                pass
        try:
            # Drop stale snapshots already queued, then write the final list
            # and stop the writer so it cannot overwrite that write.
            save_q = getattr(app, "_save_meetings_queue", None)
            if save_q is not None:
                _drain_meetings_save_queue(app)
                save_q.put(copy.deepcopy(app.meetings))
                save_q.put(None)
                writer = getattr(app, "_save_meetings_thread", None)
                if writer is not None:
                    writer.join(timeout=2.0)
            else:
                save_meetings(app.meetings)
        except Exception:
            try:
                save_meetings(app.meetings)
            except Exception:
                pass
        try:
            app.stop_event.set()
        except Exception:
            pass
        try:
            app.transcription_stop_event.set()
        except Exception:
            pass
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_app_close)
    root.mainloop()


if __name__ == "__main__":
    main()
