"""
Recording: start and stop capture, run the transcription process, and bring its text back.

A recording belongs to the meeting that was on screen at Start, also when another one is selected.
"""
import multiprocessing
import queue
import sys
import threading
import time
from pathlib import Path
from tkinter import messagebox

import numpy as np
import sounddevice as sd

from .audio_buffers import rms_level
from .audio_leveler import build_leveler_config
from .capture import (
    CAPTURE_SAMPLE_RATE_MEETING,
    FRAMES_PER_READ_MEETING,
    MIXER_GAIN_MEETING,
    SAMPLE_RATE,
    STOP_DRAIN_SEC,
    capture_worker,
    capture_worker_loopback,
    meeting_chunk_ready,
    pause_splitter,
)
from .capture_health import capture_notice
from .chunk_recorder import ChunkRecorder
from .devices import get_default_monitor_device, get_effective_audio_device
from .diagnostic import write as diag
from .meetings_storage import update_meeting_fields
from .recording_route import DEST_STORE, DEST_WIDGET, route_transcript_segment, start_recording_meeting
from .settings import AUDIO_MODE_DEFAULT, AUDIO_MODE_LOOPBACK, AUDIO_MODE_MEETING
from .transcription import (
    STANDARD_TRANSCRIPTION_MODEL,
    EndOfRecording,
    is_model_installed,
    start_transcription_subprocess,
)

if sys.platform == "win32":
    from .audio_mixer import AudioMixer
else:
    from .audio_mixer_sd import AudioMixerSD as AudioMixer

POLL_MS = 50
LEVEL_STALE_SEC = 0.5
HEALTH_CHECK_SEC = 0.5


def _empty_queue(q):
    items = []
    try:
        while True:
            items.append(q.get_nowait())
    except queue.Empty:
        return items


def _discard_pending_chunks(chunk_queue):
    """Drop audio that can no longer be transcribed, so it does not end up in the next recording."""
    chunks = _empty_queue(chunk_queue)
    for item in chunks:
        # (wav_path, rms), a bare wav_path, ("error", message) or EndOfRecording
        path = item[0] if isinstance(item, tuple) else item
        if isinstance(path, str) and path != "error":
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                pass
    if chunks:
        diag("chunk_queue_drained", discarded=len(chunks))


def _discard_pending_text(text_queue):
    discarded = len(_empty_queue(text_queue))
    if discarded:
        diag("text_queue_drained", discarded=discarded)


class Recording:
    def __init__(self, app):
        self.app = app
        self.running = False
        self.stopping = False  # from Stop until the last words are in
        self.stopped = False  # a recording has ended since the app started
        self.meeting_id = None  # the meeting being recorded
        self.status = ""  # what the status line says while recording
        self.session = 0  # goes up with every Start
        self.tail = ""  # last character of the transcript, to join new text to

        # The queues to the transcription process and its stop event have to work across processes.
        self.chunk_queue = multiprocessing.Queue(maxsize=3)  # some room, so a busy moment does not drop audio
        self.text_queue = multiprocessing.Queue()
        self.stop_event = multiprocessing.Event()
        # Set only when the app closes. The process stays alive between recordings with the model
        # loaded, so the next Start does not have to wait for it.
        self.transcription_stop_event = multiprocessing.Event()
        self.transcription_process = None
        self.level_queue = queue.Queue(maxsize=32)

        self.mixer = None
        self.recorder = None
        self.capture_threads = []

        self._stop_deadline = 0.0
        self._capture_ended = False
        self._summarize_after = None  # meeting to summarize once stopped
        self._level_at = 0.0
        self._health_checked_at = float("-inf")

    def start_transcription_process(self):
        if self.transcription_process is None or not self.transcription_process.is_alive():
            self.transcription_stop_event.clear()
            self.transcription_process = start_transcription_subprocess(
                self.chunk_queue, self.text_queue, self.transcription_stop_event, STANDARD_TRANSCRIPTION_MODEL
            )

    def close(self):
        """The app is closing: end capture and the transcription process."""
        self.stop_event.set()
        self.transcription_stop_event.set()

    def start_stop(self):
        if self.running:
            self.stop()
        elif not self.stopping:
            self.start()

    # ----- Start -----

    def start(self):
        app = self.app
        self.stop_event.clear()
        # Normally both are empty. If the last Stop gave up waiting, drop what it left behind.
        _discard_pending_chunks(self.chunk_queue)
        _discard_pending_text(self.text_queue)
        self.tail = app.transcript.log_text()[-1:]
        app.transcript.follow()
        if not is_model_installed():
            messagebox.showinfo(
                "Transcription model required",
                "Before your first recording, you need to install the transcription model.\n\n"
                "Go to the Model tab and click \"Download & install\" to download the recommended model (one-time setup, about 650 MB).",
                parent=app.root,
            )
            return
        mode, mic_index, loopback_index = get_effective_audio_device(app.settings)
        diag("start_recording", mode=mode, mic_idx=mic_index, loopback_idx=loopback_index)
        if mode == AUDIO_MODE_DEFAULT:
            started = self._start_default_input()
        elif mode == AUDIO_MODE_LOOPBACK:
            started = self._start_loopback(loopback_index)
        elif mode == AUDIO_MODE_MEETING:
            started = self._start_meeting(mic_index, loopback_index)
        else:
            app.transcript.append(f"[Unknown mode] {mode}\n")
            started = False
        if not started:
            return
        self.start_transcription_process()
        self.meeting_id = start_recording_meeting(app.current_meeting_id)
        self.session += 1
        self.running = True
        self._refresh_window()
        self.poll(self.session)

    def _start_thread(self, target, *args):
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    def _start_default_input(self):
        device, error = get_default_monitor_device()
        if error or device is None:
            self.app.transcript.append(f"[No input device] {error or 'No monitor device found'}\n")
            return False
        self._start_thread(_level_monitor_worker, device, self.level_queue, self.stop_event)
        self.capture_threads = [self._start_thread(capture_worker, device, self.chunk_queue, self.stop_event, self.app.settings)]
        self.status = "Recording & transcribing…"
        return True

    def _start_loopback(self, loopback_index):
        self.capture_threads = [
            self._start_thread(capture_worker_loopback, loopback_index, self.chunk_queue, self.stop_event, self.level_queue)
        ]
        self.status = "Recording loopback & transcribing…"
        return True

    def _start_meeting(self, mic_index, loopback_index):
        try:
            self.mixer = AudioMixer(
                sample_rate=CAPTURE_SAMPLE_RATE_MEETING,
                frames_per_read=FRAMES_PER_READ_MEETING,
                gain=MIXER_GAIN_MEETING,
                mic_leveler_config=build_leveler_config(self.app.settings),
            )
            self.mixer.set_level_callback(self._push_level)
            self.mixer.start(loopback_device_index=loopback_index, mic_device_index=mic_index)
            self.recorder = ChunkRecorder(
                sample_rate=self.mixer.sample_rate,
                splitter=pause_splitter(),
                asr_sample_rate=SAMPLE_RATE,
                on_chunk_ready=lambda wav_path, rms: meeting_chunk_ready(self.chunk_queue, wav_path, rms),
            )
            self.mixer.set_stereo_callback(self.recorder.push_stereo)
        except Exception as e:
            diag("meeting_start_failed", error=str(e))
            self.app.transcript.append(f"[Meeting] Start failed: {e}\n")
            if self.mixer is not None:
                try:
                    self.mixer.stop()
                except Exception:
                    pass
            self.mixer = self.recorder = None
            return False
        self.status = "Meeting (mic + loopback) — recording…"
        diag(
            "meeting_started",
            mixer_ok=True,
            mic_name=getattr(self.mixer, "_mic_name", None),
            loopback_name=getattr(self.mixer, "_loopback_name", None),
            mic_hz=getattr(self.mixer, "_mic_sample_rate", None),
            loopback_hz=getattr(self.mixer, "_loopback_sample_rate", None),
        )
        return True

    def _push_level(self, level):
        try:
            self.level_queue.put_nowait(level)
        except queue.Full:
            pass

    # ----- Stop -----

    def stop(self):
        """End capture. poll() finishes the stop once the last words have been transcribed."""
        self.running = False
        self.stopping = True
        self.stop_event.set()
        self._capture_ended = False
        self._stop_deadline = time.monotonic() + STOP_DRAIN_SEC
        self._summarize_after = self.meeting_id if self.app.summary.auto_var.get() else None
        self._start_thread(self._end_capture, self.mixer, self.recorder, self.capture_threads, self.session, self._stop_deadline)
        self.mixer = self.recorder = None
        self.capture_threads = []
        self._refresh_window()
        self.app.transcript.commit()

    def _end_capture(self, mixer, recorder, capture_threads, session, deadline):
        """Runs on its own thread: closing the audio devices can take a while."""
        def left():
            return max(0.1, deadline - time.monotonic())

        if mixer is not None:
            try:
                mixer.stop()
            except Exception as e:
                diag("mixer_stop_failed", error=str(e))
        if recorder is not None:
            try:
                # The last chunk holds the final words, so wait for room in the queue.
                recorder.on_chunk_ready = lambda path, rms: meeting_chunk_ready(self.chunk_queue, path, rms, wait_sec=left())
                recorder.flush()
            except Exception as e:
                diag("recorder_flush_failed", error=str(e))
        for thread in capture_threads:
            thread.join(timeout=left())
        # Capture has ended, so this lands behind the last chunk. The worker hands it back after
        # that chunk's text.
        try:
            self.chunk_queue.put(EndOfRecording(session), timeout=left())
        except queue.Full:
            pass  # poll() gives up at the deadline
        self._capture_ended = True

    def _stop_wait_over(self):
        """After Stop: True when the rest of the text cannot be expected any more."""
        if time.monotonic() > self._stop_deadline:
            return True
        if self.transcription_process is not None and self.transcription_process.is_alive():
            return False
        # Nobody is reading the queue. Empty it so a last chunk waiting for room can finish.
        _discard_pending_chunks(self.chunk_queue)
        return self._capture_ended

    def _finish_stop(self, all_text_in):
        """The last text has been delivered, or given up on."""
        if not all_text_in:
            diag("stop_text_incomplete")
            _discard_pending_chunks(self.chunk_queue)
        self.stopping = False
        self.stopped = True
        self.meeting_id = None  # so that later text cannot reach a meeting the user has stopped
        self.app.header.show_notice(None)
        self.app.header.show_level(0)
        self._refresh_window()
        self.app.transcript.commit()
        if self.app.meeting(self._summarize_after):
            self.app.root.after(200, self.app.summary.generate, self._summarize_after)

    # ----- While recording -----

    def poll(self, session):
        """Every 50 ms from Start until the last text is in: show new text and the input level."""
        if session != self.session:
            return
        items = _empty_queue(self.text_queue)
        all_text_in = EndOfRecording(session) in items
        items = [i for i in items if not isinstance(i, EndOfRecording)]
        if items:
            self.deliver(items)
            self.app.transcript.schedule_save()
        self._show_level()
        if self.running:
            self.check_health()
        elif all_text_in or self._stop_wait_over():
            self._finish_stop(all_text_in)
            return
        else:
            self.app.header.show_notice(None)
        self.app.root.after(POLL_MS, self.poll, session)

    def deliver(self, items):
        """Join new text from the transcription process and add it to the recording's meeting.

        items are (text, pause_sec) from the worker, or plain strings with an error message.
        """
        app = self.app
        meeting = app.meeting(self.meeting_id)
        shown = self.meeting_id == app.current_meeting_id
        routed = route_transcript_segment(
            items=items,
            tail=self.tail,
            recording_meeting_id=self.meeting_id,
            shown_meeting_id=app.current_meeting_id,
            recording_transcript=(meeting.get("transcript") or "") if meeting else "",
            shown_widget_text=app.transcript.log_text() if shown else "",
            recording_meeting_exists=meeting is not None,
        )
        if routed.destination == DEST_WIDGET:
            self.tail = routed.tail
            app.transcript.append(routed.combined)
        elif routed.destination == DEST_STORE and routed.combined:
            self.set_stored_transcript(routed.recording_transcript, routed.tail)

    def set_stored_transcript(self, transcript, tail):
        """Change the saved transcript of the meeting being recorded, without going through the text box."""
        self.tail = tail
        update_meeting_fields(self.app.meeting(self.meeting_id), transcript=transcript)
        self.app.save_meetings()

    def _show_level(self):
        # This poll runs more often than audio blocks arrive, so an empty queue is normal.
        # Only a longer gap means the audio stopped.
        levels = _empty_queue(self.level_queue)
        now = time.monotonic()
        if levels:
            self._level_at = now
            self.app.header.show_level(levels[-1])
        elif now - self._level_at > LEVEL_STALE_SEC:
            self.app.header.show_level(0)

    def check_health(self, now=None):
        """Show or hide the audio warning, every 0.5 s."""
        now = time.monotonic() if now is None else now
        if self.mixer is None or now - self._health_checked_at < HEALTH_CHECK_SEC:
            return
        self._health_checked_at = now
        try:
            notice = capture_notice(self.mixer.health_snapshot())
        except Exception:
            notice = None  # a problem with the warning must not end poll(), which delivers the text
        self.app.header.show_notice(notice)

    def reconnect_audio(self):
        """Reconnect audio button: reopen both capture devices now."""
        if self.mixer is None:
            return
        diag("user_reconnect_clicked")
        self.mixer.request_reconnect()
        self.app.header.notice_label.configure(text="Reconnecting audio…")

    def _refresh_window(self):
        self.app.header.refresh()
        self.app.transcript.refresh_border()


def _level_monitor_worker(device_index, level_queue, stop_event):
    """Run a lightweight input stream and push RMS levels to level_queue."""
    def callback(indata, _frames, _time, status):
        if status:
            return
        try:
            level_queue.put_nowait(rms_level(indata))
        except queue.Full:
            pass

    try:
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
    except Exception as e:
        diag("level_monitor_failed", error=str(e))
