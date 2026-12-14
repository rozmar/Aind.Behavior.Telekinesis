"""Fetch force trajectories of earlier sessions from the NDNF DataJoint pipeline,
to overlay them on the target LUT in the task GUI.

The pipeline repository is not imported: the tables are read through DataJoint
virtual modules, so only `datajoint` and `pymysql` are needed (the `dj` extra of
this package) and table changes in the pipeline are picked up automatically.

Force traces in the pipeline (experiment.TrialForceTrace.TrialForceAxis) are in
grams, per load-cell channel, raw Harp sign, baseline subtracted. Bonsai samples
the LUT with Action = (raw - baseline) * rig_slope, so a trace in grams goes back
onto the LUT through:  action = grams / (grams per raw unit) * rig_slope.
"""
from __future__ import annotations

import json
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SCHEMA_PREFIX = "pipeline_"   # ndnf_pipeline.utils.pipeline_tools.get_schema_name

# Where the NDNF behavior GUI keeps the path of the DataJoint credentials file.
_NDNF_GUI_CONFIG = Path(r"C:\Scripts\NDNF-pipeline\GUIs\gui_config.json")
_FALLBACK_CONFIGS = [Path(r"C:\Secrets\dj_local_conf.json")]

LAST_WINDOW_S = 3.0   # "last seconds before reward" window
FILTER_SIGMA_S = 0.003  # SD of the optional Gaussian filter on the force traces


def gaussian_filter(trace: np.ndarray, sigma_samples: float) -> np.ndarray:
    """Gaussian smoothing (kernel truncated at 4 SD, edges padded by reflection, or with the
    edge values for traces shorter than the kernel)."""
    if sigma_samples <= 0 or len(trace) < 2:
        return trace.copy()
    half = int(np.ceil(4 * sigma_samples))
    k = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma_samples) ** 2)
    k /= k.sum()
    mode = "reflect" if len(trace) > half else "edge"
    padded = np.pad(trace.astype(float), half, mode=mode)
    return np.convolve(padded, k, mode="valid").astype(trace.dtype)


def default_config_path() -> str | None:
    """Best guess for the DataJoint config: the one the NDNF GUI uses, else a known location."""
    try:
        p = json.loads(_NDNF_GUI_CONFIG.read_text(encoding="utf-8")).get("dj_config_path")
        if p and Path(p).exists():
            return str(p)
    except Exception:
        pass
    for p in _FALLBACK_CONFIGS:
        if p.exists():
            return str(p)
    return None


@dataclass
class TrialSegment:
    """Response part of one trial: from the go cue to threshold crossing (hits) or trial end."""
    trial: int
    outcome: str
    t_to_end: np.ndarray            # (s) sample time relative to the end of the response (<= 0)
    force: dict[int, np.ndarray]    # load-cell channel -> grams (raw sign, baseline subtracted)
    force_filtered: dict[int, np.ndarray]  # same, Gaussian-filtered (FILTER_SIGMA_S) over the whole trial


@dataclass
class BlockData:
    subject_id: str
    session: int
    block: int
    session_date: str
    feedback_type: str
    grams_per_raw: dict[int, float]  # load-cell calibration valid for this session (pipeline's own)
    directions: dict[int, str]       # load-cell channel -> 'LR'/'RL'/'AP'/'PA' in that session
    trials: list[TrialSegment] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"s{self.session} b{self.block}"


class DJClient:
    """Lazily connected, thread-safe (serialized) access to the pipeline tables."""

    def __init__(self, config_path: str):
        self.config_path = config_path
        self._lock = threading.Lock()
        self._exp = None
        self._lab = None

    def _connect(self):
        if self._exp is not None:
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # datajoint 0.14 imports pkg_resources
            try:
                import datajoint as dj
            except ImportError as e:
                raise RuntimeError(
                    "datajoint is not installed in this environment: run "
                    "'uv sync --extra gui --extra dj --inexact'") from e
        dj.config.load(self.config_path)
        dj.config["loglevel"] = "WARNING"
        dj.conn(reset=True)
        self._exp = dj.create_virtual_module("experiment", SCHEMA_PREFIX + "experiment")
        self._lab = dj.create_virtual_module("lab", SCHEMA_PREFIX + "lab")

    def list_blocks(self, subject_id: str) -> list[dict]:
        """Every block of the subject, newest session first, with trial and hit counts."""
        with self._lock:
            self._connect()
            exp = self._exp
            key = {"subject_id": subject_id}
            counts = exp.Block.aggr(
                exp.BehaviorTrial, "feedback_type", n_trials="count(*)", n_hits="sum(outcome='hit')", keep_all_rows=True,
            )
            rows = (exp.Session * counts & key).fetch(
                "session", "session_date", "rig", "block", "feedback_type", "n_trials", "n_hits",
                as_dict=True, order_by="session desc, block",
            )
        for r in rows:
            r["session"], r["block"] = int(r["session"]), int(r["block"])
            r["n_trials"], r["n_hits"] = int(r["n_trials"] or 0), int(r["n_hits"] or 0)
            r["session_date"] = str(r["session_date"])
        return rows

    def fetch_blocks(self, subject_id: str, session: int, blocks: list[int]) -> list[BlockData]:
        """Response-part force traces of the given blocks of one session."""
        with self._lock:
            self._connect()
            exp, lab = self._exp, self._lab
            skey = {"subject_id": subject_id, "session": int(session)}
            sess = (exp.Session & skey).fetch1()
            block_cond = "block in ({})".format(",".join(str(int(b)) for b in blocks))
            trials_q = exp.BehaviorTrial & skey & block_cond

            trial_ids, trial_blocks, outcomes = trials_q.fetch("trial", "block", "outcome", order_by="trial")
            t_start, t_end, st_trials = (exp.SessionTrial & trials_q).fetch(
                "trial_start_time", "trial_end_time", "trial", order_by="trial")
            ev_trial, ev_type, ev_time = (
                exp.TrialEvent & trials_q & "trial_event_type in ('go', 'threshold crossing')"
            ).fetch("trial", "trial_event_type", "trial_event_time", order_by="trial, trial_event_id")
            tr_trial, tr_time = (exp.TrialForceTrace & trials_q).fetch("trial", "force_trace_time")
            ax_trial, ax_idx, ax_val = (exp.TrialForceTrace.TrialForceAxis & trials_q).fetch(
                "trial", "force_axis_idx", "force_trace_value")
            feedback = dict(zip(*(exp.Block & skey & block_cond).fetch("block", "feedback_type")))
            grams_per_raw, directions = self._session_calibration(lab, sess)

        length = {int(t): float(e) - float(s) for t, s, e in zip(st_trials, t_start, t_end)}
        go, cross = {}, {}
        for t, typ, tm in zip(ev_trial, ev_type, ev_time):
            (go if typ == "go" else cross).setdefault(int(t), float(tm))   # first of each
        times = {int(t): np.asarray(tm, dtype=float) for t, tm in zip(tr_trial, tr_time)}
        forces: dict[int, dict[int, np.ndarray]] = {}
        for t, i, v in zip(ax_trial, ax_idx, ax_val):
            forces.setdefault(int(t), {})[int(i)] = np.asarray(v, dtype=np.float32)

        out = {int(b): BlockData(subject_id, int(session), int(b), str(sess["session_date"]),
                                 str(feedback.get(b, "")), grams_per_raw, directions) for b in blocks}
        for t, b, oc in zip(trial_ids, trial_blocks, outcomes):
            t = int(t)
            if t not in times or t not in forces:
                continue
            start = go.get(t, 0.0)
            end = cross[t] if (oc == "hit" and t in cross) else length.get(t, np.inf)
            tm = times[t]
            m = (tm >= start) & (tm <= end)
            if m.sum() < 2:
                continue
            # filter the whole trial before cutting out the response, so its ends are not edge-affected
            sigma = FILTER_SIGMA_S / float(np.median(np.diff(tm)))
            out[int(b)].trials.append(TrialSegment(
                trial=t, outcome=str(oc), t_to_end=(tm[m] - min(end, tm[-1])).astype(np.float32),
                force={ch: f[m] for ch, f in forces[t].items()},
                force_filtered={ch: gaussian_filter(f, sigma)[m] for ch, f in forces[t].items()},
            ))
        return [out[int(b)] for b in blocks]

    @staticmethod
    def _session_calibration(lab, sess: dict) -> tuple[dict[int, float], dict[int, str]]:
        """(grams per raw unit, direction) per channel, from the calibration the pipeline used for
        this session (latest LoadCell calibration of the rig before the session date, as ingestion does)."""
        cal_q = lab.Device.DeviceCalibration & {"rig": sess["rig"], "device": "LoadCell"} \
            & f"calibration_date < '{sess['session_date']}'"
        if not len(cal_q):
            return {}, {}
        cal = cal_q.fetch("calibration_dict", order_by="calibration_date desc", limit=1)[0]
        gpr, dirs = {}, {}
        for ch, c in cal.items():
            try:
                gpr[int(ch)] = float(np.polyfit(np.asarray(c["vals"], float), np.asarray(c["g"], float), 1)[0])
                if c.get("direction"):
                    dirs[int(ch)] = str(c["direction"]).strip().upper()
            except Exception:
                pass
        return gpr, dirs


# ── Mapping onto the LUT ──────────────────────────────────────────────────────

def select_samples(seg: TrialSegment, last_second: bool) -> np.ndarray | None:
    """Mask of the samples to show; None if the trial is not shown at all.
    'Last seconds' keeps only hits, and only the last LAST_WINDOW_S before threshold crossing
    (never before the go cue: segments hold only the response period)."""
    if not last_second:
        return np.ones(len(seg.t_to_end), dtype=bool)
    if seg.outcome != "hit":
        return None
    m = seg.t_to_end >= -LAST_WINDOW_S
    return m if m.sum() >= 2 else None


_REVERSE = {"LR": "RL", "RL": "LR", "AP": "PA", "PA": "AP"}


@dataclass
class ActionAxis:
    """How the current rig feeds one LUT axis."""
    channel: int                 # load-cell channel feeding the action
    slope: float                 # rig slope applied by Bonsai: Action = (raw - baseline) * slope
    direction: str | None = None  # direction of that channel per the current calibration
    grams_per_raw: float | None = None  # current calibration of that channel


def forces_to_actions(bd: BlockData, seg: TrialSegment, axes: tuple[ActionAxis, ActionAxis],
                      filtered: bool = False):
    """(action0, action1) the current rig would compute for the forces of an earlier trial.

    The physical force is matched by direction, so a session recorded on another rig (or with
    other channel wiring) still lands right: the earlier channel that measured the same direction
    is used, negated if it was calibrated the opposite way. Without directions on either side the
    channel number is assumed to measure the same thing. Grams are turned back into raw units with
    the current calibration of the channel (the earlier one if there is none), then the rig slope."""
    out = []
    for ax in axes:
        src, sign = ax.channel, 1.0
        if ax.direction and bd.directions:
            same = [c for c, d in bd.directions.items() if d == ax.direction]
            opposite = [c for c, d in bd.directions.items() if d == _REVERSE.get(ax.direction)]
            if same:
                src = same[0]
            elif opposite:
                src, sign = opposite[0], -1.0
            else:
                raise KeyError(f"no channel measured {ax.direction} in session {bd.session}")
        force = seg.force_filtered if filtered else seg.force
        if src not in force:
            raise KeyError(f"no force trace for load-cell channel {src}")
        gpr = ax.grams_per_raw or bd.grams_per_raw.get(src)
        if not gpr:
            raise KeyError(f"no load-cell calibration for channel {ax.channel}")
        out.append(sign * force[src].astype(float) / gpr * ax.slope)
    return out[0], out[1]


def actions_to_plot(a: np.ndarray, rng: tuple[float, float], disp: tuple[float, float]) -> np.ndarray:
    """Place an action value on the LUT axes the way the LUT image is placed: linearly between
    the display coordinates of the range ends (matches imshow's extent and the hover readout)."""
    lo, hi = rng
    return disp[0] + (a - lo) / (hi - lo) * (disp[1] - disp[0])
