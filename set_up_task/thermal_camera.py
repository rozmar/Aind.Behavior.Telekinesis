"""Thermal camera (Topdon TC001, USB 2BDF:0102) capture and recording.

Camera
------
The camera is a UVC device. In its 392x256 YUYV mode, read through Media
Foundation with RGB conversion off, every frame is a 256 x 392 uint16 array:

    cols   0-3    metadata
    cols   4-195  192 x 256 display image (8-bit in the low byte, AGC-scaled)
    cols 196-199  metadata
    cols 200-391  192 x 256 raw thermal counts  <- the measurement

The sensor runs at a fixed 25 fps. The counts are converted to temperature with
a linear calibration, celsius = raw * RAW_SCALE + RAW_OFFSET. The defaults
(1/32 °C per count, -137.25 °C) come from a room (24 °C) / palm reading and
should be refined with a water bath and a thermometer. Recordings keep the raw
counts, so the calibration can be changed afterwards.

Recording layout  (<session>/behavior-videos/ThermalCamera/)
------------------------------------------------------------
    video_000.mkv   full 392x256 frames, FFV1 lossless gray16le, every frame a
                    keyframe (a crash loses at most the last frame). Without
                    ffmpeg: video_000.u16, raw little-endian uint16 frames.
    metadata.csv    one row per saved frame:
                    frame (global index), file, frame_in_file,
                    host_time (s, see below), harp_time_est (s),
                    trial (last TrialNumber from Bonsai), last_event,
                    duplicate (1 if the thermal data equals the previous camera
                    frame: the shutter / flat-field correction freezes frames),
                    raw_min, raw_max, raw_mean
    events.csv      every Bonsai ZMQ event: host_time_received, harp_time,
                    name, data. Fit harp_time against host_time_received
                    offline for the best clock mapping.
    recording.json  settings, calibration, frame layout, start/stop times.

host_time is one clock for frames and events: seconds since the Unix epoch,
advanced with perf_counter so it is monotonic and sub-microsecond. Frame times
are taken when the frame arrives from the driver, so they lag exposure by a
roughly constant USB / driver latency.

harp_time_est = host_time + max(harp_time - host_time_received) over the
events of the last 60 s. ZMQ delivery only ever adds delay, so the event with
the smallest delay gives the best offset. It stays empty until the first event.
"""

from __future__ import annotations

import collections
import csv
import datetime
import json
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

FRAME_W, FRAME_H = 392, 256
THERMAL_COLS = slice(200, 392)
IMAGE_COLS = slice(4, 196)
SENSOR_FPS = 25.0
SENSOR_SHAPE = (FRAME_H, THERMAL_COLS.stop - THERMAL_COLS.start)  # (256, 192)

DEFAULT_SETTINGS: dict = {
    "device_index": 0,
    "frame_rate": SENSOR_FPS,
    "raw_scale": 1 / 32,
    "raw_offset": -137.25,
    "new_file_every_n_trials": 0,  # 0 = one file per session
    "record_with_task": True,
}

_EPOCH0 = time.time()
_PC0 = time.perf_counter()


def host_clock() -> float:
    """Shared clock for frames and Bonsai events (see module docstring)."""
    return _EPOCH0 + (time.perf_counter() - _PC0)


def thermal_raw(frame: np.ndarray) -> np.ndarray:
    """The 256 x 192 raw thermal counts of one full frame (or a stack of frames)."""
    return frame[..., THERMAL_COLS]


def raw_to_celsius(raw, scale: float = DEFAULT_SETTINGS["raw_scale"],
                   offset: float = DEFAULT_SETTINGS["raw_offset"]):
    return np.asarray(raw, dtype=np.float32) * scale + offset


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg")


# ═══════════════════════════════════════════════════════════════════════════════
# Video writers
# ═══════════════════════════════════════════════════════════════════════════════

class _FfmpegWriter:
    """Pipes uint16 frames to ffmpeg for lossless FFV1 in Matroska."""

    ext = ".mkv"

    def __init__(self, path: Path, fps: float, ffmpeg: str):
        self.path = path
        self._log = open(path.with_suffix(".ffmpeg.log"), "wb")
        self._proc = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
             "-f", "rawvideo", "-pix_fmt", "gray16le",
             "-s", f"{FRAME_W}x{FRAME_H}", "-r", f"{fps:g}", "-i", "-",
             "-c:v", "ffv1", "-level", "3", "-g", "1",
             "-slices", "4", "-slicecrc", "1", str(path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def write(self, frame: np.ndarray):
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype="<u2").tobytes())

    def close(self):
        try:
            self._proc.stdin.close()
            self._proc.wait(timeout=30)
        finally:
            self._log.close()
        log = self.path.with_suffix(".ffmpeg.log")
        if log.exists() and log.stat().st_size == 0:
            log.unlink()
        if self._proc.returncode:
            raise RuntimeError(f"ffmpeg exited with {self._proc.returncode}; "
                               f"see {self.path.with_suffix('.ffmpeg.log')}")


class _RawWriter:
    """Fallback without ffmpeg: frames appended as little-endian uint16."""

    ext = ".u16"

    def __init__(self, path: Path, fps: float, ffmpeg=None):
        self.path = path
        self._f = open(path, "wb")

    def write(self, frame: np.ndarray):
        self._f.write(np.ascontiguousarray(frame, dtype="<u2").tobytes())

    def close(self):
        self._f.close()


def load_frames(path) -> np.ndarray:
    """Read a recorded file back as an (n, 256, 392) uint16 array."""
    path = Path(path)
    if path.suffix == ".u16":
        return np.fromfile(path, dtype="<u2").reshape(-1, FRAME_H, FRAME_W)
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is needed to read .mkv thermal videos")
    out = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-f", "rawvideo", "-pix_fmt", "gray16le", "-"],
        capture_output=True, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout
    return np.frombuffer(out, dtype="<u2").reshape(-1, FRAME_H, FRAME_W)


def load_celsius(path, scale: float | None = None, offset: float | None = None) -> np.ndarray:
    """Read a recorded file as (n, 256, 192) float32 °C, using the calibration in
    recording.json next to it unless scale / offset are given."""
    path = Path(path)
    meta_path = path.parent / "recording.json"
    if (scale is None or offset is None) and meta_path.exists():
        cal = json.loads(meta_path.read_text(encoding="utf-8"))["calibration"]
        scale = cal["raw_scale"] if scale is None else scale
        offset = cal["raw_offset"] if offset is None else offset
    scale = DEFAULT_SETTINGS["raw_scale"] if scale is None else scale
    offset = DEFAULT_SETTINGS["raw_offset"] if offset is None else offset
    return raw_to_celsius(thermal_raw(load_frames(path)), scale, offset)


# ═══════════════════════════════════════════════════════════════════════════════
# Recorder
# ═══════════════════════════════════════════════════════════════════════════════

_CSV_FIELDS = ["frame", "file", "frame_in_file", "host_time", "harp_time_est",
               "trial", "last_event", "duplicate", "raw_min", "raw_max", "raw_mean"]


class Recorder:
    """Writes frames, per-frame metadata and Bonsai events for one session.

    add_frame() is called from the capture thread, on_event() from the ZMQ
    thread; all file I/O happens on the recorder's own writer thread.
    """

    OFFSET_WINDOW_S = 60.0

    def __init__(self, folder: Path, settings: dict, session_folder: Path | None = None,
                 camera_uptime_s: float | None = None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.settings = dict(settings)
        self._fps = min(float(settings.get("frame_rate", SENSOR_FPS)), SENSOR_FPS)
        self._every_n = int(settings.get("new_file_every_n_trials", 0) or 0)
        self._ffmpeg = find_ffmpeg()
        self._writer_cls = _FfmpegWriter if self._ffmpeg else _RawWriter

        self._lock = threading.Lock()
        self._trial: int | None = None
        self._last_event = ""
        self._offsets: collections.deque = collections.deque()  # (t_recv, harp - t_recv)
        self._file_idx = 0
        self._file_start_trial: int | None = None
        self._next_due: float | None = None

        self.frames_written = 0
        self.duplicates = 0
        self.events_logged = 0
        self.error: str | None = None
        self.current_file = ""
        self.started_at = host_clock()

        self._meta = {
            "camera": "Topdon TC001 (USB 2BDF:0102), UVC 392x256 YUYV via Media Foundation",
            "frame_layout": {
                "shape": [FRAME_H, FRAME_W], "dtype": "uint16 little-endian",
                "thermal_cols": [THERMAL_COLS.start, THERMAL_COLS.stop],
                "image_cols": [IMAGE_COLS.start, IMAGE_COLS.stop],
                "metadata_cols": [[0, 4], [196, 200]],
            },
            "calibration": {
                "formula": "celsius = raw * raw_scale + raw_offset",
                "raw_scale": float(settings["raw_scale"]),
                "raw_offset": float(settings["raw_offset"]),
            },
            "sensor_fps": SENSOR_FPS,
            "requested_fps": self._fps,
            "new_file_every_n_trials": self._every_n,
            "writer": "ffv1/mkv" if self._ffmpeg else "raw uint16 (.u16)",
            "host_clock": "Unix epoch seconds, advanced with perf_counter",
            "session_folder": str(session_folder) if session_folder else None,
            "camera_uptime_at_start_s": camera_uptime_s,
            "start_time": datetime.datetime.now().astimezone().isoformat(),
        }
        self._write_meta()

        self._q: queue.Queue = queue.Queue()
        self._frames_csv = open(self.folder / "metadata.csv", "w", newline="", encoding="utf-8")
        self._frames_w = csv.writer(self._frames_csv)
        self._frames_w.writerow(_CSV_FIELDS)
        self._events_csv = open(self.folder / "events.csv", "w", newline="", encoding="utf-8")
        self._events_w = csv.writer(self._events_csv)
        self._events_w.writerow(["host_time_received", "harp_time", "name", "data"])

        self._writer = None
        self._open_file(0)
        self._thread = threading.Thread(target=self._run, daemon=True, name="thermal-writer")
        self._thread.start()

    # ── called from other threads ────────────────────────────────────────────

    def add_frame(self, frame: np.ndarray, t_host: float, duplicate: bool):
        # Keep the frame nearest each tick of a 1/fps grid; half a sensor period of
        # slack so that at 25 fps every frame is kept despite arrival jitter.
        period = 1.0 / self._fps
        if self._next_due is not None and t_host < self._next_due - 0.5 / SENSOR_FPS:
            return
        if self._next_due is None or t_host - self._next_due > period:
            self._next_due = t_host + period   # first frame, or fell behind: resync
        else:
            self._next_due += period
        with self._lock:
            harp_est = self._harp_offset()
            harp_est = "" if harp_est is None else f"{t_host + harp_est:.6f}"
            trial = "" if self._trial is None else self._trial
            last_event = self._last_event
        self._q.put(("frame", frame, t_host, harp_est, trial, last_event, duplicate))

    def on_event(self, name: str, harp_ts: float, payload, t_recv: float):
        rotate = None
        with self._lock:
            self._last_event = name
            if harp_ts is not None:
                self._offsets.append((t_recv, float(harp_ts) - t_recv))
                while self._offsets and t_recv - self._offsets[0][0] > self.OFFSET_WINDOW_S:
                    self._offsets.popleft()
            if name == "TrialNumber":
                try:
                    self._trial = int(payload)
                except (TypeError, ValueError):
                    self._trial = (self._trial or 0) + 1
                if self._file_start_trial is None:
                    self._file_start_trial = self._trial
                elif (self._every_n > 0
                      and self._trial - self._file_start_trial >= self._every_n):
                    self._file_start_trial = self._trial
                    rotate = True
        try:
            data = json.dumps(payload)
        except (TypeError, ValueError):
            data = str(payload)
        self._q.put(("event", t_recv, harp_ts, name, data))
        if rotate:
            self._q.put(("rotate",))

    def harp_offset(self) -> float | None:
        with self._lock:
            return self._harp_offset()

    def close(self):
        self._q.put(("close",))
        self._thread.join(timeout=60)

    # ── writer thread ────────────────────────────────────────────────────────

    def _harp_offset(self) -> float | None:
        return max(o for _, o in self._offsets) if self._offsets else None

    def _open_file(self, idx: int):
        self._file_idx = idx
        self._frame_in_file = 0
        path = self.folder / f"video_{idx:03d}{self._writer_cls.ext}"
        self._writer = self._writer_cls(path, self._fps, self._ffmpeg)
        self.current_file = path.name

    def _run(self):
        while True:
            item = self._q.get()
            kind = item[0]
            try:
                if kind == "frame":
                    self._write_frame(*item[1:])
                elif kind == "event":
                    t_recv, harp_ts, name, data = item[1:]
                    self._events_w.writerow([f"{t_recv:.6f}",
                                             "" if harp_ts is None else f"{harp_ts:.6f}",
                                             name, data])
                    self.events_logged += 1
                elif kind == "rotate":
                    self._writer.close()
                    self._frames_csv.flush()
                    self._events_csv.flush()
                    self._open_file(self._file_idx + 1)
                elif kind == "close":
                    break
            except Exception as exc:  # keep going; report in the GUI
                self.error = f"{type(exc).__name__}: {exc}"
        self._finish()

    def _write_frame(self, frame, t_host, harp_est, trial, last_event, duplicate):
        self._writer.write(frame)
        raw = frame[:, THERMAL_COLS]
        self._frames_w.writerow([
            self.frames_written, self.current_file, self._frame_in_file,
            f"{t_host:.6f}", harp_est, trial, last_event, int(duplicate),
            int(raw.min()), int(raw.max()), f"{raw.mean():.2f}",
        ])
        self.frames_written += 1
        self._frame_in_file += 1
        self.duplicates += int(duplicate)
        if self.frames_written % 250 == 0:
            self._frames_csv.flush()
            self._events_csv.flush()

    def _finish(self):
        for close in (self._writer.close, self._frames_csv.close, self._events_csv.close):
            try:
                close()
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
        self._meta.update({
            "stop_time": datetime.datetime.now().astimezone().isoformat(),
            "frames_written": self.frames_written,
            "duplicate_frames": self.duplicates,
            "events_logged": self.events_logged,
            "files": self._file_idx + 1,
            "error": self.error,
        })
        self._write_meta()

    def _write_meta(self):
        with open(self.folder / "recording.json", "w", encoding="utf-8") as f:
            json.dump(self._meta, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# Capture thread
# ═══════════════════════════════════════════════════════════════════════════════

class CaptureThread(threading.Thread):
    """Reads the camera continuously; keeps the latest frame for the preview and
    hands every frame to the attached Recorder, if any."""

    def __init__(self, device_index: int = 0):
        super().__init__(daemon=True, name="thermal-capture")
        self.device_index = device_index
        self.recorder: Recorder | None = None
        self.status = "opening"          # opening | running | error | stopped
        self.error: str | None = None
        self.opened_at: float | None = None
        self.frames_read = 0
        self.gaps = 0                    # inter-frame intervals > 1.5 sensor periods
        self._latest: tuple | None = None
        self._intervals: collections.deque = collections.deque(maxlen=50)
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def latest(self):
        """(frame, host_time) of the newest frame, or None."""
        with self._lock:
            return self._latest

    def measured_fps(self) -> float | None:
        with self._lock:
            if len(self._intervals) < 5:
                return None
            return 1.0 / (sum(self._intervals) / len(self._intervals))

    def uptime(self) -> float | None:
        return None if self.opened_at is None else host_clock() - self.opened_at

    def stop(self):
        self._stop.set()

    def run(self):
        import cv2
        cap = cv2.VideoCapture(self.device_index, cv2.CAP_MSMF)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"no camera at index {self.device_index}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            ok, f = cap.read()
            if not ok or f is None or f.size != FRAME_W * FRAME_H * 2:
                got = None if f is None else f"{f.size} bytes"
                raise RuntimeError(
                    f"camera {self.device_index} did not deliver raw {FRAME_W}x{FRAME_H} "
                    f"frames (got {got}); is it the thermal camera?")
            self.opened_at = host_clock()
            self.status = "running"
            prev_t = None
            prev_raw = None
            misses = 0
            while not self._stop.is_set():
                ok, f = cap.read()
                t = host_clock()
                if not ok or f is None or f.size != FRAME_W * FRAME_H * 2:
                    misses += 1
                    if misses > 50:
                        raise RuntimeError("camera stopped delivering frames (unplugged?)")
                    time.sleep(0.02)
                    continue
                misses = 0
                frame = f.reshape(-1).view("<u2").reshape(FRAME_H, FRAME_W).copy()
                raw = frame[:, THERMAL_COLS]
                duplicate = prev_raw is not None and np.array_equal(raw, prev_raw)
                prev_raw = raw
                with self._lock:
                    if prev_t is not None:
                        dt = t - prev_t
                        self._intervals.append(dt)
                        if dt > 1.5 / SENSOR_FPS:
                            self.gaps += 1
                    self._latest = (frame, t)
                prev_t = t
                self.frames_read += 1
                rec = self.recorder
                if rec is not None:
                    rec.add_frame(frame, t, duplicate)
        except Exception as exc:
            self.error = str(exc)
            self.status = "error"
        finally:
            cap.release()
            if self.status != "error":
                self.status = "stopped"
