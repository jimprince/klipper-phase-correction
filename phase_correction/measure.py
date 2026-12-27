# Phase correction measurements: motion planning, accelerometer capture,
# lock-in and the shared Runner used by calibration and verification.
#
# Motion planning is generic (like Klippain Shake&Tune): the bed centre comes
# from [resonance_tester] probe_points or the axis limits, the move length is
# fitted into the bed, the motor direction is solved from the kinematics and
# the accelerometer is chosen per axis from [resonance_tester].
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import json
import logging
import math
import os
import sys
import time

import numpy as np

from . import accel, groups, idex, legacy_compat
from .actuators import has_field
from .plots import plot
from .raw import RawStore
from .speeds import MAX_SPEEDS, default_speeds

# noise floor of the lock-in: the same demodulation at orders between the
# motor harmonics, where the motor itself puts nothing
NOISE_ORDERS = (1.5, 2.5, 3.5, 5.5, 7.5)
FMAX_FRACTION = 0.375  # usable accelerometer band (1200 Hz @ 3200 Hz ODR)
FMAX_DEFAULT = 1200.0
CRUISE_S = 1.0         # s of cruise wanted
MIN_PERIODS = 30       # electrical periods of cruise wanted
CROSS_PERIODS = 1.25   # move after a table write (the driver reseeds at 0)
MIN_PERIODS_HARD = 15  # below this the speed is skipped
MIN_CRUISE_TIME = 0.08  # s
CRUISE_MAX = 300.0     # motor mm
# s: a cruise must end well inside klippy's step history (about 30 s), from
# which its electrical angle is rebuilt; slower speeds get shorter cruises
# down to MIN_PERIODS_HARD, below that they are skipped
MAX_CRUISE_TIME = 10.0
# standstill around a stroke.  The lock-in only uses the cruise (after the
# ramp and with 10 % of it trimmed at both ends), so the ringing of the move
# before only has to decay by then: measured on black2 it drops below 2x the
# floor within 36 ms (p50) / 154 ms (p99) of a stop.  Was 3 x 0.2 s.
SETTLE_TRAVEL = 0.1    # s after the travel to the start, before the capture
SETTLE_PRE = 0.1       # s in the capture before the stroke (sensor start)
SETTLE_POST = 0.05     # s in the capture after the stroke
SPEC_EDGES = np.geomspace(15.0, 1500.0, 101)  # log bins of saved spectra
VEL_HALF_WINDOW = 0.005  # s, speed estimate for the cruise detection
# Harmonics below this frequency are read with a linear detrend and a Hann
# window: with only 20-40 cycles in a cruise, slow motion of the toolhead
# (start transient, frame sway) leaks into a rectangular lock-in.  Replayed
# on raw strokes (black2): H1 at 20 / 30 mm/s (25 / 38 Hz) scatters 3.5x /
# 1.8x less between the two halves of a cruise; above ~45 Hz the window
# only costs noise bandwidth.  The noise estimate stays rectangular (the
# gates stay conservative).
WINDOW_BELOW_HZ = 45.0
CS_POLL = 0.025       # s between DRV_STATUS reads while a cruise runs
MODE_POLL = 0.25      # s between reads when only the chopper mode is read
                      # (no CoolStep possible: the current cannot change)
PREFLIGHT_S = 0.4     # s of accelerometer data read before a measurement
PREFLIGHT_MIN_RATE = 400.0   # samples/s below which the data is unusable

# axes check: the motor error moves the toolhead along the motor's direction,
# so its harmonics show up mostly along it.  Much more of them across that
# direction, or in Z, points to a wrong axes_map of the accelerometer
# Ratios of the displacement over all usable strokes (RSS, so the strong
# low-speed strokes count most).  On the test printer every correct map gave
# at most 0.92, every one of the 40 wrong maps that matter at least 1.62 on
# one motor
AXES_ACROSS_WARN = 1.5   # across/along ratio that warns
AXES_Z_WARN = 1.5        # z/along ratio that warns
AXES_SNR = 3.0           # a point counts when a direction stands above noise
AXES_MIN_POINTS = 3


# report format: 3 is the first public one.  Readers check it: a verify
# report needs exactly 3; calibration reports are unchanged since 2
REPORT_SCHEMA = 3


# probe fits of the calibrations: a point is usable when the probe response
# |G| * probe stands SNR_PROBE x above the lock-in noise and the fit residual
# stays below FIT_RMS_MAX x that response
SNR_PROBE = 4.0
FIT_RMS_MAX = 0.5


def response_axis(d, G, u):
    """Unit vector (complex, 3 axes) to read a harmonic along: the direction
    the probes moved the accelerometer (G = response per rad of correction,
    3 axes), phased so the projected G keeps the phase it has along the
    motor direction u (continuity with the 1-axis reports).  None if the
    probes did not move it."""
    G = np.asarray(G, dtype=complex)
    n = float(np.linalg.norm(G))
    if n <= 0.0:
        return None
    uu = np.array([u[0], u[1], 0.0], dtype=float)
    nu = float(np.linalg.norm(uu))
    along = complex(np.dot(uu / nu, G)) if nu > 0 else 0j
    rot = along / abs(along) if abs(along) > 0 else 1.0
    return G / n * np.conj(rot)


def project(z, e):
    """A 3-axis lock-in value read along the unit vector e."""
    return complex(np.vdot(e, z))


def fit_line(xs, zs):
    """Least squares z = a + G*x over probe offsets x (real or complex),
    complex z: (a, G, rms residual)."""
    A = np.array([[1.0, x] for x in xs], dtype=complex)
    b = np.array(zs, dtype=complex)
    (a, G), *_ = np.linalg.lstsq(A, b, rcond=None)
    rms = float(np.sqrt(np.mean(np.abs(b - A @ np.array([a, G])) ** 2)))
    return a, G, rms


def _finite_json(x):
    """Plain JSON values: numpy scalars/arrays converted, non-finite floats
    -> null (browsers cannot parse bare NaN)."""
    if isinstance(x, (np.generic, np.ndarray)):
        x = x.tolist()
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {(k.item() if isinstance(k, np.generic) else k):
                _finite_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite_json(v) for v in x]
    return x


def _json_fallback(x):
    # anything else is a bug in the report data; keep the measurement
    logging.warning("phase_correction: report value %r (%s) written as a "
                    "string", x, type(x).__name__)
    return str(x)


def parse_speeds(gcmd, key, cfg_value, table=False):
    """Speeds from SPEEDS= or the config: finite, > 0, distinct.  table:
    they become table points (a calibration), which are stored to
    0.01 mm/s - two that round to the same one are refused.  A
    verification, TRIM or the MSLUT calibration only measure at them."""
    raw = gcmd.get(key, None)
    if raw is None:
        vals = cfg_value
        if vals is None:
            return None
    else:
        try:
            vals = [float(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            raise gcmd.error("%s: comma separated speeds in mm/s" % key)
    if not vals:
        raise gcmd.error("%s: no speeds given" % key)
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise gcmd.error("%s: speeds must be positive numbers" % key)
    vals = sorted(set(vals))
    if table and len(set(round(v, 2) for v in vals)) < len(vals):
        # tables store speeds to 0.01 mm/s: both would be measured and the
        # table then refused ("speeds must ascend")
        raise gcmd.error("%s: speeds closer than 0.01 mm/s are the same "
                         "speed" % key)
    if len(vals) > MAX_SPEEDS:
        raise gcmd.error("%s: at most %d speeds" % (key, MAX_SPEEDS))
    return vals


def accel_mcu(chip):
    """The accelerometer's MCU when it may drop out and come back (Kalico
    is_non_critical), else None."""
    mcu = getattr(chip, "mcu", None) or getattr(chip, "_mcu", None)
    return mcu if getattr(mcu, "is_non_critical", False) else None


def mcu_down(mcu):
    return bool(getattr(mcu, "non_critical_disconnected", False)
                or getattr(mcu, "_reconnecting", False))


def sample_gap(t, lo, hi):
    """Largest gap between accelerometer samples in [lo, hi] against the
    usual sample interval -> (gap s, median s)."""
    t = np.asarray(t)
    s = t[(t >= lo) & (t <= hi)]
    if len(s) < 3:
        return 0.0, 0.0
    d = np.diff(s)
    return float(d.max()), float(np.median(d))


def past_positions(stepper, t, v, convention):
    """MCU step positions at the times t of a cruise at motor speed v: the
    last step emitted at each sample (the driver's electrical angle).  A
    nearest-edge step history (Kalico bleeding-edge-v2,
    core.history_convention) already reports the next step after the
    midpoint between two steps, half a step interval ahead: it is asked
    half an interval earlier, which gives the last emitted step again at
    constant speed (the cruise; the ramps are not used)."""
    back = 0.5 * stepper.get_step_dist() / v \
        if convention == "nearest-edge" else 0.0
    return np.array([stepper.get_past_mcu_position(x - back) for x in t],
                    dtype=float)


class CaptureData:
    def __init__(self, t, acc, theta, pos):
        self.t, self.acc, self.theta, self.pos = t, acc, theta, pos
        self.fs = 1.0 / np.median(np.diff(t))

    def velocity(self, half_window):
        """Motor speed from the step position, +-half_window seconds."""
        t, pos = self.t, self.pos
        n = max(2, int(half_window * self.fs))
        idx = np.arange(len(t))
        i0 = np.clip(idx - n, 0, len(t) - 1)
        i1 = np.clip(idx + n, 0, len(t) - 1)
        dt = np.maximum(t[i1] - t[i0], 1e-6)
        return (pos[i1] - pos[i0]) / dt


class NotAlone(ValueError):
    """The motor cannot turn while the other motion motors hold (four-motor
    hybrid CoreXY): only joint moves can measure it."""


def motor_vector(kin, name, center, members=None):
    """Toolhead displacement (x, y, z) per 1 mm of motor 'name' with all
    other motion steppers fixed.  Generic for linear kinematics: solved
    from the steppers' own position functions.  members: the motor group
    that turns together (default: name and the motors of its rail).
    ValueError if the motor cannot be measured on its own."""
    steppers = [s for s in kin.get_steppers() if s.get_trapq() is not None]
    c = np.asarray(center, dtype=float)
    names = []

    def grad(s, at):
        p0 = s.calc_position_from_coord(list(at))
        return [s.calc_position_from_coord(
            list(at + np.eye(3)[i])) - p0 for i in range(3)]
    rows, targets = [], []
    for s in steppers:
        g = np.array(grad(s, c))
        g2 = np.array(grad(s, c + np.array([7.0, -5.0, 0.0])))
        if np.max(np.abs(g - g2)) > 1e-6:
            raise ValueError("non-linear kinematics (%s) are not supported "
                             "by the phase correction calibration"
                             % s.get_name())
        if np.max(np.abs(g)) < 1e-12:
            continue
        rows.append(g)
        names.append(s.get_name())
        targets.append(1.0 if s.get_name() == name else 0.0)
    target_row = [r for r, t in zip(rows, targets) if t]
    if not target_row:
        raise ValueError("%s is not a motion stepper" % name)
    # the other motors of its group or rail (AWD) move with it; a motor of
    # another rail with the same row (hybrid IDEX: b = u+y and y while u
    # waits) must stay still, else the measurement mixes both
    for i, r in enumerate(rows):
        same = names[i] in (members or ()) or \
            groups.rail_of(names[i]) == groups.rail_of(name)
        if same and np.allclose(r, target_row[0]):
            targets[i] = 1.0
    G = np.array(rows)
    e = np.array(targets)
    u, *_ = np.linalg.lstsq(G, e, rcond=None)
    if np.max(np.abs(G @ u - e)) > 1e-6:
        raise NotAlone("%s cannot move on its own with this kinematics"
                       % name)
    if abs(u[2]) > 1e-6:
        raise ValueError("%s moves Z (CoreXZ-like); only motors moving in "
                         "the XY plane can be calibrated" % name)
    return u


def move_vector(rows, name):
    """Toolhead direction per motor mm for a motor that cannot turn alone
    (joint calibration, move verification): the X or Y move in which it
    turns the most.  rows: {stepper: (dx, dy, dz)} (groups.kin_rows).
    ValueError if it does not turn in X or Y."""
    row = rows.get(name)
    best = None
    for d in ((1.0, 0.0), (0.0, 1.0)):
        r = row[0] * d[0] + row[1] * d[1] if row else 0.0
        if abs(r) > 1e-9 and (best is None or abs(r) > abs(best[1])):
            best = (d, r)
    if best is None:
        raise ValueError("%s does not move with X or Y" % name)
    (dx, dy), r = best
    return np.array([dx / r, dy / r, 0.0])


def detrend(a):
    """Samples (n, or n x 3) minus their straight-line fit: the offset
    (gravity on Z: ~9.8 m/s^2) leaks into a lock-in over a non-integer
    number of periods; on raw black2 strokes it was 2/3 of the Z harmonic
    value (median) above 45 Hz, 8x the half-to-half scatter (audit #19).
    Along the motor's direction it changes the values by ~0.1 noise."""
    a = np.asarray(a, dtype=float)
    if len(a) < 3:
        return a
    x = np.arange(len(a), dtype=float)
    k = np.polyfit(x, a, 1)
    return a - (np.outer(x, k[0]) + k[1] if a.ndim == 2 else k[0] * x + k[1])


def harmonic_lockin(a, theta, hs, fe):
    """{h: complex lock-in amplitude} of the samples a (n, or n x 3) at the
    electrical angle theta, detrended; harmonics below WINDOW_BELOW_HZ also
    Hann weighted (unit mean, so the amplitude scale is unchanged)."""
    ad = detrend(a)
    col = (lambda x: x[:, None]) if ad.ndim == 2 else (lambda x: x)
    w = None
    out = {}
    for h in hs:
        e = np.exp(-1j * h * theta)
        if h * fe < WINDOW_BELOW_HZ and len(ad) > 2:
            if w is None:
                w = np.hanning(len(ad) + 2)[1:-1]
                w = w / w.mean()
            out[h] = 2.0 * np.mean(ad * col(w * e), axis=0)
        else:
            out[h] = 2.0 * np.mean(ad * col(e), axis=0)
    return out


def displacement_um(z, h, v, period):
    f = h * v / period
    return 1000.0 * abs(z) / (2 * math.pi * f) ** 2


def axes_lockin(xyz, theta, u, harmonics, v, period, fmax):
    """The measurable motor harmonics in three directions: along the
    toolhead motion of the motor, across it in the XY plane, and Z.
    -> {"along", "across", "z": displacement RSS over the harmonics [um],
    "<dir>_noise": the same at the in-between orders}"""
    e = np.asarray(u[:2], dtype=float)
    e = e / np.linalg.norm(e)
    xyz = np.asarray(xyz, dtype=float)
    dirs = (("along", xyz[:, 0] * e[0] + xyz[:, 1] * e[1]),
            ("across", -xyz[:, 0] * e[1] + xyz[:, 1] * e[0]),
            ("z", xyz[:, 2]))
    fe = v / period
    hs = [h for h in harmonics if h * fe <= fmax]
    qs = [q for q in NOISE_ORDERS if q * fe <= fmax]
    out = {}
    for name, a in dirs:
        a = a - np.mean(a)

        def disp(order):
            return displacement_um(2.0 * np.mean(a * np.exp(
                -1j * order * theta)), order, v, period)
        out[name] = float(math.sqrt(sum(disp(h) ** 2 for h in hs)))
        out[name + "_noise"] = float(math.sqrt(
            len(hs) * np.mean([disp(q) ** 2 for q in qs]))) if qs else 0.0
    return out


def axes_verdict(points):
    """Summary of axes_lockin() points of uncorrected strokes of one motor,
    None with too few usable points.  "warn": the directions that point to
    a wrong axes_map ("across", "z")."""
    use = [p for p in points
           if any(p[k] > AXES_SNR * p[k + "_noise"]
                  for k in ("along", "across", "z"))]
    if len(use) < AXES_MIN_POINTS:
        return None

    def rms(k):
        return float(math.sqrt(sum(p[k] ** 2 for p in use) / len(use)))
    along = max(rms("along"), 1e-9)
    r_across, r_z = rms("across") / along, rms("z") / along
    warn = [k for k, r, lim in (("across", r_across, AXES_ACROSS_WARN),
                                ("z", r_z, AXES_Z_WARN)) if r > lim]
    return {"points": len(use),
            "along_um": round(rms("along"), 4),
            "across_um": round(rms("across"), 4),
            "z_um": round(rms("z"), 4),
            "across_ratio": round(r_across, 3), "z_ratio": round(r_z, 3),
            "warn": warn}


def current_source(tmc):
    """(register, actual current field, run current field) of the
    driver's actual current scale, or None."""
    if has_field(tmc, "cs_actual"):
        return ("DRV_STATUS", "cs_actual", "irun")
    if has_field(tmc, "se"):                  # TMC2660: READRSP@RDSEL2
        return (tmc.fields.lookup_register("se"), "se", "cs")
    return None


def driver_temps(pc, names):
    """{stepper: driver die temperature degC} for drivers whose Klipper
    status reports one (TMC2240: read once a second by Klipper itself; no
    extra bus traffic)."""
    out = {}
    for n in names:
        try:
            t = pc.steppers[n].tmc.get_status(None).get("temperature")
        except Exception:
            continue
        if isinstance(t, (int, float)):
            out[n] = round(float(t), 1)
    return out


def coolstep_possible(st):
    """Can CoolStep lower this motor's current?  semin > 0, and on the
    TMC2209/2226 only in stealthChop (en_spreadcycle off)."""
    tmc = st.tmc
    if not has_field(tmc, "semin") or not tmc.fields.get_field("semin"):
        return False
    if st.driver_name() == "tmc2209" and has_field(tmc, "en_spreadcycle") \
            and tmc.fields.get_field("en_spreadcycle"):
        return False
    # CoolStep acts only while TSTEP <= TCOOLTHRS; Klipper leaves it 0
    # without coolstep_threshold (the TMC2660 has no such register)
    if has_field(tmc, "tcoolthrs") and not tmc.fields.get_field("tcoolthrs"):
        return False
    return True


class Motor:
    """Per-motor calibration geometry.  A motor group (groups.py) is
    measured as one Motor: its leader's angle is the lock-in reference and
    every member gets the same correction (frames: {member: (frame, rel,
    offset)} of the members after the leader)."""

    def __init__(self, name, ps_stepper, u, chip_name, chip, members=None,
                 frames=None):
        self.name = name
        self.members = list(members or [name])
        self.frames = dict(frames or {})
        self.label = groups.label(self.members)
        self.st = ps_stepper
        self.u = u                       # toolhead xyz per motor mm
        self.un = float(np.linalg.norm(u))
        self.chip_name = chip_name
        self.chip = chip
        self.period = ps_stepper.period()
        self.fs = None
        # False: the motor cannot turn alone on this machine (four-motor
        # hybrid CoreXY, IDEX in COPY); only joint moves measure it
        self.isolated = True
        # where it is measured: centre and (lo, hi) of the toolhead, and on
        # an IDEX the carriage modes and positions (idex.py)
        self.center = self.limits = None
        self.setup = self.targets = None
        self.where_center = None      # a joint move's centre (report)

    def where(self):
        """IDEX: carriage modes and positions for the report, else None."""
        if self.setup is None:
            return None
        c = self.center if self.center is not None else self.where_center
        return {"carriages": idex.label(self.setup),
                "positions": {k: round(v, 2) for k, v in
                              sorted(self.targets.items())},
                "center": [round(float(x), 2) for x in c]}

    def fmax(self):
        return FMAX_FRACTION * self.fs if self.fs else FMAX_DEFAULT

    def measurable(self, h, v):
        return h * v / self.period <= self.fmax()

    def member_cs(self, member, cs):
        """A constant correction {h: complex} of the group for one member."""
        if member == self.name:
            return dict(cs)
        frame, rel, off = self.frames[member]
        return {h: groups.member_const(c, h, frame, rel, off)
                for h, c in cs.items()}

    def member_tables(self, member, tables):
        """Tables {d: {h: pts}} of the group for one member."""
        if member == self.name:
            return tables
        frame, rel, off = self.frames[member]
        return groups.member_tables(tables, frame, rel, off)

    def group_entry(self, member):
        """Provenance "group" of a member (None for a single motor)."""
        if len(self.members) < 2:
            return None
        frame, rel, off = self.frames.get(member, ("own", 1, None))
        return {"members": list(self.members), "leader": self.name,
                "frame": frame, "rel": rel,
                "offset": None if off is None else round(off, 6)}


class Runner:
    """Shared motion + capture helpers."""

    # standard calibration / verification: every motor (group) must turn
    # alone.  A joint calibration or move verification sets it False:
    # motors that cannot are measured in X / Y moves together with others.
    isolate = True
    # also during a print with ALLOW_PRINT=1 (TRIM in PRINT_START: the
    # print's own G-code moves the head anyway)
    PRINT_OK = False

    def __init__(self, pc, gcmd):
        self.pc = pc
        self.gcmd = gcmd
        # CARRIAGES=COPY (JOINT=1 / VERIFY MOVES=1 on an IDEX): every
        # measurement with both carriages moving together
        self.carriages = gcmd.get("CARRIAGES", "").strip().upper() or None
        self.fixed_setup = None
        self.rows = {}        # motor mm per toolhead mm, as measured
        self.printer = pc.printer
        self.toolhead = pc.toolhead
        self.cfg = pc.cal_cfg
        pc.check_not_printing(gcmd, allow=self.PRINT_OK)
        if pc.calibrating is not None:
            raise gcmd.error("phase correction measurement already running")
        # every cruise of a calibration with its 3-axis lock-in (report
        # "runs"): replay / analysis of the measuring method offline
        self.run_log = []
        self.names = pc.get_names(gcmd)
        # motor groups among them: one measurement per group, by its leader
        self.groups = [list(g) for g in pc.groups if g[0] in self.names]
        self.leaders = [g[0] for g in self.groups]
        self.session = time.strftime("%Y%m%d-%H%M%S")
        self.max_speed = gcmd.get_float("MAX_SPEED", self.cfg["max_speed"],
                                        above=10.0)
        self.accel = gcmd.get_float("ACCEL", self.cfg["accel"], above=0.0)
        self.travel_speed = gcmd.get_float(
            "TRAVEL_SPEED", self.cfg["travel_speed"], above=0.0)
        # (stepper, speed) -> lowest CS_ACTUAL seen in a cruise (CoolStep)
        self.cs_min = {}
        # stepper -> speeds at which the driver reported stealthChop
        self.stealth_seen = {}
        # stepper -> axes_lockin() points of uncorrected strokes
        self.axes = {}
        # accelerometer -> samples/s seen before the measurement
        self.accel_rates = {}
        keep = gcmd.get_int("RAW", 1 if pc.keep_raw else 0, minval=0,
                            maxval=1)
        self.raw = RawStore() if keep else None
        self.idex = None      # Idex on a printer with [dual_carriage]

    def info(self, msg):
        self.gcmd.respond_info(msg)   # also lands in klippy.log

    # live progress ---------------------------------------------------------
    def progress_start(self, mode, total):
        self.p_mode, self.p_total, self.p_done = mode, total, 0
        self.p_t0 = time.time()
        self.pc.clear_recent()
        self.pc.set_live(None)        # a new run replaces the live view

    def progress(self, stepper, speed, sgn, **extra):
        """Announce the next point; a stop request (API
        phase_correction/stop) ends the measurement here, before the
        point, through the normal error path (the caller's cleanup
        restores the tables and the correction state).  The live view
        checks the request itself and ends normally."""
        self.check_stop()
        el = time.time() - self.p_t0
        eta = (el / self.p_done * (self.p_total - self.p_done)
               if self.p_done else None)
        self.pc.set_progress(mode=self.p_mode, stepper=stepper,
                             index=self.p_done + 1, total=self.p_total,
                             speed=speed, dir=sgn, elapsed=round(el, 1),
                             eta=None if eta is None else round(eta, 1),
                             **extra)

    def check_stop(self):
        """A stop request (API phase_correction/stop) ends the measurement
        through the normal error path.  Also called after the last point,
        before results are installed: a stop that came during the last
        point keeps the previous state, as the console promises."""
        if not self.pc.stop_request or self.p_mode == "live":
            return
        raise self.gcmd.error(
            "phase correction %s stopped on request after %d of %d "
            "points%s" % (self.p_mode, self.p_done, self.p_total, {
                "calibration": " - the previous calibration is kept",
                "verification": " - no report; the correction state is "
                                "restored"}.get(self.p_mode, "")))

    def progress_step(self, item):
        self.p_done += 1
        self.pc.push_recent(item)

    def now(self):
        return self.printer.get_reactor().monotonic()

    # setup -----------------------------------------------------------------
    def check_ready(self):
        st = self.toolhead.get_status(self.now())
        if any(a not in st["homed_axes"] for a in "xyz"):
            raise self.gcmd.error("home all axes first (G28)")
        self.pc.check_not_printing(self.gcmd, allow=self.PRINT_OK)
        # the machine's own limits: never exceed them, restore them after
        self.orig_limits = (
            st["max_accel"],
            st.get("minimum_cruise_ratio", st.get("max_accel_to_decel")),
        )
        self.machine_accel = float(st["max_accel"])
        self.machine_velocity = float(st["max_velocity"])
        self.pc.idle()
        # the angles between the motors of each group at the start (the
        # report also keeps them at its end)
        self.temps_start = driver_temps(self.pc, self.names)
        self.offsets_start = (self.pc.group_offsets()
                              if hasattr(self.pc, "group_offsets") else None)
        self.pc.measure_fine_all()
        for n in self.names:
            why = self.pc.steppers[n].ref_problem()
            if why is not None:
                raise self.gcmd.error("%s: no electrical angle reference "
                                      "(%s)" % (n, why))
        self.limits = ([float(x) for x in st["axis_minimum"][:3]],
                       [float(x) for x in st["axis_maximum"][:3]])
        self.center, self.z = self._center_z()
        self.motors = {}
        try:
            self.idex = idex.Idex.find(self.printer, self.toolhead)
        except idex.IdexError as e:
            raise self.gcmd.error(str(e))
        if self.idex is not None:
            self.idex.save()
        self._fix_carriages()
        gframes = self.pc.group_frames()
        for g in self.groups:
            n = g[0]
            u, setup, isolated = self._vector(n, g)
            chip_name, source = self._accel_chip(n, accel.motor_axis(u))
            if accel.ambiguous(source):
                self.info("%s: accelerometer %s chosen alphabetically "
                          "(%s) - set accel_chip_%s (panel: Settings) if "
                          "that is not the one on the toolhead" % (
                              n, chip_name, source, n.replace(" ", "_")))
            chip = self.printer.lookup_object(chip_name, None)
            if chip is None or not hasattr(chip, "start_internal_client"):
                raise self.gcmd.error("accelerometer '%s' not found"
                                      % chip_name)
            self._watch_mcu(chip)
            frames = {}
            for mb in g[1:]:
                frame, rel = gframes[mb]
                off = self.pc.group_offset(n, mb, rel)
                if off is None:
                    why = (self.pc.steppers[mb].ref_problem()
                           or self.pc.steppers[n].ref_problem())
                    raise self.gcmd.error("%s: no electrical angle "
                                          "reference (%s)" % (mb, why))
                frames[mb] = (frame, rel, off)
            m = Motor(n, self.pc.steppers[n], u, chip_name, chip, g, frames)
            m.isolated = isolated
            self._place(m, setup)
            # requested accel is in motor mm/s^2; cap the toolhead accel of
            # the cruise at what the kinematics allow in this direction
            # (max_accel; Kalico limited_corexy / limited_cartesian: per
            # axis limits, and max_velocity as a motor speed limit)
            m.vlim, alim, limited = self.kin_limits(m)
            m.accel = min(self.accel, alim / m.un)
            self.motors[n] = m
            self.info("%s: %s (%.3f, %.3f) per motor mm, "
                      "accelerometer [%s], electrical period %.3f mm%s%s%s"
                      % (m.label, "moves toolhead" if isolated else
                         "does not turn alone - measured in joint moves, "
                         "reference move", u[0], u[1], chip_name, m.period,
                         ", accel limited to %.0f mm/s^2 by %s" % (
                             m.accel * m.un, "the kinematics' per-axis "
                             "limits" if limited else "max_accel")
                         if m.accel < self.accel else "",
                         "".join("; %s: %s frame, angle offset %.3f rad" % (
                             mb, f[0], f[2]) for mb, f in frames.items()),
                         "" if setup is None else
                         "; measured with carriages %s (%s), centre %.1f,"
                         "%.1f" % (idex.label(setup), ", ".join(
                             "%s at %.1f" % kv for kv in sorted(
                                 m.targets.items())), m.center[0],
                             m.center[1])))
        self.accel_preflight()

    def accel_preflight(self):
        """Read each accelerometer for a moment at standstill: fail early
        (before anything moves) when it delivers nothing, and know its real
        sample rate (the measurable band) from the start."""
        for m in self.motors.values():
            if m.chip_name not in self.accel_rates:
                self.accel_rates[m.chip_name] = self._sample_rate(m)
            m.fs = self.accel_rates[m.chip_name]
        for name, fs in sorted(self.accel_rates.items()):
            self.info("accelerometer [%s]: %.0f samples/s, harmonics up to "
                      "%.0f Hz are measured" % (name, fs, FMAX_FRACTION * fs))

    def _sample_rate(self, m):
        th = self.toolhead
        th.wait_moves()
        client = m.chip.start_internal_client()
        try:
            th.dwell(PREFLIGHT_S)
        finally:
            client.finish_measurements()
        th.wait_moves()
        samples = client.get_samples()
        t = sorted(s[0] for s in samples or [])
        if len(t) < 50 or t[-1] <= t[0]:
            raise self.gcmd.error(
                "no accelerometer data from [%s] (%d samples in %.1f s) - "
                "check it with ACCELEROMETER_QUERY CHIP=%s" % (
                    m.chip_name, len(t), PREFLIGHT_S,
                    m.chip_name.split()[-1]))
        fs = (len(t) - 1) / (t[-1] - t[0])
        if fs < PREFLIGHT_MIN_RATE:
            raise self.gcmd.error(
                "accelerometer [%s] delivers only %.0f samples/s (at least "
                "%.0f needed)" % (m.chip_name, fs, PREFLIGHT_MIN_RATE))
        return float(fs)

    def _center_z(self):
        lo, hi = self.limits
        rt = self.printer.lookup_object("resonance_tester", None)
        point = None
        if rt is not None and getattr(rt, "probe_points", None):
            p = list(rt.probe_points[0])
            if not all(x == -1 for x in p):
                point = p
        cx = self.gcmd.get_float("CENTER_X", None)
        cy = self.gcmd.get_float("CENTER_Y", None)
        if (cx is None) != (cy is None):
            raise self.gcmd.error("give both CENTER_X and CENTER_Y")
        if cx is None:
            if self.cfg["center"] is not None:
                cx, cy = self.cfg["center"]
            elif point is not None:
                cx, cy = point[0], point[1]
            else:
                cx, cy = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0
        z = self.gcmd.get_float("Z_HEIGHT", None)
        if z is None:
            z = self.cfg["z_height"]
        if z is None:
            z = point[2] if point is not None else 20.0
        if not lo[2] <= z <= hi[2]:
            raise self.gcmd.error("Z_HEIGHT %.1f outside the Z range" % z)
        margin = self.cfg["margin"]
        for i, (a, c) in enumerate((("X", cx), ("Y", cy))):
            if not lo[i] + margin <= c <= hi[i] - margin:
                raise self.gcmd.error(
                    "calibration centre %s=%.1f is outside %.1f..%.1f (axis "
                    "limits minus calibration_margin)" % (
                        a, c, lo[i] + margin, hi[i] - margin))
        return np.array([cx, cy, z]), z

    def _watch_mcu(self, chip):
        """Count the disconnects of a non-critical accelerometer MCU
        (Kalico) so that a stroke spanning one is refused (once per MCU
        and klippy run: the handlers stay registered)."""
        mcu = accel_mcu(chip)
        if mcu is None:
            return
        drops = getattr(self.pc, "mcu_drops", None)
        if drops is None:
            drops = self.pc.mcu_drops = {}
        name = mcu.get_name()
        if name in drops:
            return
        drops[name] = 0

        def bump(*args):
            drops[name] += 1
        for ev in ("disconnected", "reconnected"):
            self.printer.register_event_handler(
                "danger:non_critical_mcu_%s:%s" % (name, ev), bump)

    def _drops(self, chip):
        mcu = accel_mcu(chip)
        if mcu is None:
            return None
        return (getattr(self.pc, "mcu_drops", {}) or {}).get(mcu.get_name())

    def _accel_chip(self, name, axis):
        """-> (chip, source); see accel.py for the order."""
        g = self.gcmd.get
        key = "ACCEL_CHIP_" + name.upper().replace(" ", "_")
        chip, source = self.pc.accel_for(name, axis, [
            (g(key, None), key + "="),
            (g("ACCEL_CHIP", None), "ACCEL_CHIP=")])
        if not chip:
            raise self.gcmd.error(
                "no accelerometer found - set accel_chip (or accel_chip_%s) "
                "in [phase_correction], in the web panel's Settings, or "
                "ACCEL_CHIP=" % name)
        return chip, source

    def _fix_carriages(self):
        """CARRIAGES=COPY: the carriage modes of the whole measurement, and
        the motor rows in them (switched without moving, then restored;
        enter() sets them for real)."""
        kin = self.toolhead.get_kinematics()
        if self.carriages is None:
            self.rows = groups.kin_rows(kin.get_steppers(), self.center)
            return
        if self.isolate:
            raise self.gcmd.error("CARRIAGES= is for JOINT=1 and VERIFY "
                                  "MOVES=1")
        if self.idex is None:
            raise self.gcmd.error("CARRIAGES=: no [dual_carriage]")
        if self.carriages != idex.COPY:
            raise self.gcmd.error("CARRIAGES=COPY is the only choice")
        self.fixed_setup = idex.copy_setup(self.idex.pairs(),
                                           self.idex.order())
        try:
            self.idex.modes(self.fixed_setup)
            self.rows = groups.kin_rows(kin.get_steppers(), self.center)
        finally:
            self.idex.restore(move=False)
        self.info("CARRIAGES=COPY: each move is read by one accelerometer "
                  "(its reference motor's); motors that drive the other "
                  "carriage are seen only through the frame (often 'weak'). "
                  "A test mode - per-carriage calibration stays the "
                  "standard on an IDEX")

    def _vector(self, name, members):
        """-> (toolhead direction per motor mm, IDEX setup or None,
        isolated).  A joint run (isolate False) measures a motor that
        cannot turn alone in X / Y moves (move_vector)."""
        if self.isolate:
            u, setup = self._motor_vector(name, members)
            return u, setup, True
        if self.fixed_setup is None and self.idex is None:
            try:
                return motor_vector(self.toolhead.get_kinematics(), name,
                                    self.center, members), None, True
            except NotAlone:
                pass            # measured in joint moves below
            except ValueError as e:
                raise self.gcmd.error(str(e))
        elif self.fixed_setup is None:
            raise self.gcmd.error("on an IDEX, JOINT=1 and VERIFY MOVES=1 "
                                  "need CARRIAGES=COPY")
        try:
            return move_vector(self.rows, name), self.fixed_setup, False
        except ValueError as e:
            raise self.gcmd.error(str(e))

    def _motor_vector(self, name, members=None):
        """-> (toolhead direction per motor mm, IDEX setup or None).  On an
        IDEX the carriage modes are tried (without moving) until the motor
        turns alone; the saved modes are back afterwards."""
        kin = self.toolhead.get_kinematics()
        if self.idex is None:
            try:
                return motor_vector(kin, name, self.center, members), None
            except ValueError as e:
                if isinstance(e, NotAlone):
                    raise self.gcmd.error(
                        "%s. On this machine motors only turn together "
                        "(e.g. a four-motor hybrid CoreXY): calibrate with "
                        "PHASE_CORRECTION_CALIBRATE JOINT=1 POSITIONS=2, "
                        "verify with PHASE_CORRECTION_VERIFY MOVES=1"
                        % e)
                raise self.gcmd.error(str(e))
        why = []
        try:
            for setup in idex.candidates(self.idex.pairs()):
                self.idex.modes(setup)
                try:
                    return (motor_vector(kin, name, self.center, members),
                            setup)
                except ValueError as e:
                    why.append("%s: %s" % (idex.label(setup), e))
        finally:
            self.idex.restore(move=False)
        raise self.gcmd.error("%s cannot move on its own in any carriage "
                              "mode (%s)" % (name, "; ".join(why)))

    def _place(self, m, setup):
        """Centre and range of motor m (and the carriage positions on an
        IDEX)."""
        if setup is None:
            m.center, m.limits = self.center, self.limits
            return
        try:
            pos, axes = self.idex.plan(setup, self.center,
                                       self.cfg["margin"])
        except idex.IdexError as e:
            raise self.gcmd.error("%s: %s" % (m.label, e))
        c = np.array(self.center, dtype=float)
        lo, hi = list(self.limits[0]), list(self.limits[1])
        for axis, (x, (a, b)) in axes.items():
            c[axis], lo[axis], hi[axis] = x, a, b
        m.center, m.limits = c, (lo, hi)
        m.setup, m.targets = setup, pos

    def kin_limits(self, m):
        """(toolhead speed, toolhead accel, limited) the kinematics allow
        for a move along this motor's direction: a trial Move through
        kin.check_move(), as the toolhead would limit it.  Plain
        kinematics give max_velocity / max_accel; Kalico's limited_corexy
        / limited_cartesian apply per-axis limits (max_velocity is a motor
        speed there: 1/sqrt(2) of it on a CoreXY diagonal).  limited: the
        kinematics lowered something."""
        vm = getattr(self, "machine_velocity", float("inf"))
        am = self.machine_accel
        try:
            th = self.toolhead
            move_cls = sys.modules[type(th).__module__].Move
            start = list(th.get_position())
            c = m.center if m.center is not None else self.center
            start[:3] = [float(c[0]), float(c[1]), float(start[2])]
            end = list(start)
            end[0] += float(m.u[0])
            end[1] += float(m.u[1])
            mv = move_cls(th, start, end, vm)
            th.get_kinematics().check_move(mv)
            v, a = math.sqrt(mv.max_cruise_v2), float(mv.accel)
        except Exception as e:      # not homed, other firmware: no limits
            logging.info("phase_correction: kinematic limits of %s not "
                         "read (%s)", m.name, e)
            return vm, am, False
        if not (math.isfinite(v) and math.isfinite(a)) or v <= 0 or a <= 0:
            return vm, am, False
        v, a = min(v, vm), min(a, am)
        return v, a, v < vm - 1e-6 or a < am - 1e-6

    # motion ------------------------------------------------------------------
    def plan(self, m, v, cruise_s=CRUISE_S):
        """Motor travel (mm) of one cruise at v, or (None, reason).
        cruise_s: seconds of cruise wanted (as far as the bed allows)."""
        kv = getattr(m, "vlim", None) or self.machine_velocity
        vlim = min(self.max_speed, kv)
        if v * m.un > vlim + 1e-6:
            return None, "toolhead speed %.0f > %s %.0f" % (
                v * m.un, "MAX_SPEED" if vlim == self.max_speed
                else "max_velocity" if kv >= self.machine_velocity - 1e-6
                else "the kinematics' limit in this direction", vlim)
        lo, hi = m.limits or self.limits
        center = self.center if m.center is None else m.center
        margin = self.cfg["margin"]
        half = float("inf")
        for i in (0, 1):
            if abs(m.u[i]) > 1e-9:
                room = min(center[i] - lo[i], hi[i] - center[i])
                half = min(half, (room - margin) / abs(m.u[i]))
        ramp = v * v / m.accel
        if MIN_PERIODS_HARD * m.period / v > MAX_CRUISE_TIME:
            return None, (
                "too slow: %d electrical periods take more than %.0f s at "
                "%g mm/s (at least %.1f mm/s)" % (
                    MIN_PERIODS_HARD, MAX_CRUISE_TIME, v,
                    MIN_PERIODS_HARD * m.period / MAX_CRUISE_TIME))
        cruise = min(max(cruise_s * v, MIN_PERIODS * m.period), CRUISE_MAX,
                     2.0 * half - ramp, MAX_CRUISE_TIME * v)
        if cruise < MIN_PERIODS_HARD * m.period or \
                cruise / v < MIN_CRUISE_TIME:
            need = ramp + max(MIN_PERIODS_HARD * m.period,
                              MIN_CRUISE_TIME * v)
            return None, (
                "not enough travel on this bed: %.0f mm of motor travel "
                "around the centre X%.0f Y%.0f (axis limits minus "
                "calibration_margin %.0f), %.0f mm needed" % (
                    max(2.0 * half, 0.0), center[0], center[1], margin,
                    need))
        return ramp + cruise, None

    def begin(self):
        self.travel_accel = min(5000.0, self.machine_accel)
        legacy_compat.set_max_velocities(
            self.toolhead, None, self.travel_accel, None, 0.0)
        self.toolhead.manual_move([None, None, self.z], 10.0)
        if self.idex is None:
            self.toolhead.manual_move([float(self.center[0]),
                                       float(self.center[1]), None],
                                      self.travel_speed)

    def enter(self, m):
        """IDEX: carriages to motor m's mode and positions, toolhead to its
        centre (strokes then start there).  Nothing to do otherwise."""
        if self.idex is None or m.setup is None:
            return
        self.center, self.limits = m.center, m.limits
        if self.idex.now is None or \
                idex.label(self.idex.now) != idex.label(m.setup):
            self.idex.go(m.setup, m.targets, self.travel_speed)
        self.toolhead.manual_move([float(m.center[0]), float(m.center[1]),
                                   None], self.travel_speed)

    def end(self):
        try:
            self.toolhead.wait_moves()
            if self.idex is not None:
                # the carriages back where they were, in their old modes;
                # not when a cleanup step failed to restore a driver (MSLUT)
                # or the tables: then nothing more moves
                # ... or a motor was moved alone and its place is not
                # confirmed (SPLIT=1, split_calibrate.Shifter)
                broken = getattr(self.pc, "broken", None) or getattr(
                    self, "hold_carriages", None)
                if broken:
                    self.idex.restore(move=False)
                    self.info("carriages NOT moved back (%s); their modes "
                              "are restored" % broken)
                else:
                    self.idex.restore(move=True, speed=self.travel_speed)
                self.toolhead.wait_moves()
        finally:
            legacy_compat.set_max_velocities(
                self.toolhead, None, self.orig_limits[0], None,
                self.orig_limits[1])

    @staticmethod
    def cleanup(steps, raising):
        """Run every cleanup step even if an earlier one fails.  raising:
        re-raise the first failure (False while the measurement's own
        error propagates, which is the one the user should see)."""
        first = None
        for step in steps:
            try:
                step()
            except Exception as e:
                logging.exception("phase_correction: cleanup step failed")
                if first is None:
                    first = e
        if first is not None and raising:
            raise first

    def reseed(self, m, start, sgn, span):
        """Move motor m from start over span (toolhead mm along its
        direction) and back: more than a whole electrical period, so the
        driver passes MSCNT 0 and reloads START_SIN / START_SIN90 (after a
        table write the coil currents are off until then).  A dwell at
        each end lets a shaped move reach its endpoint (input shaping
        smooths a short reversing move below its nominal length)."""
        th, u = self.toolhead, m.u[:2]
        p = start + u * sgn * span
        for q in (start, p, start):
            th.manual_move([float(q[0]), float(q[1]), None],
                           self.travel_speed)
            th.dwell(SETTLE_TRAVEL)
        th.wait_moves()
        unseeded = getattr(self.pc, "lut_unseeded", None)
        if unseeded:
            unseeded.difference_update(m.members)

    def reseed_restored(self, m):
        """After restoring a motor's table at the end of a measurement:
        pass MSCNT 0 around the centre, so the original currents are back
        before the printer is handed over."""
        span = min(CROSS_PERIODS * m.period,
                   getattr(self, "last_delta", 0.0) / 2.0)
        if span <= 0:
            return
        c = self.center[:2]
        self.reseed(m, c - m.u[:2] * span / 2.0, 1, span)

    def cruise(self, m, v, sgn, delta, tag=None):
        """Constant speed cruise of motor m at v (motor mm/s).  tag: what
        the caller measured (kept with the raw data, RAW=1)."""
        u = m.u[:2]
        un = m.un
        c = self.center[:2]
        s0 = c - u * sgn * delta / 2.0
        s1 = c + u * sgn * delta / 2.0
        th = self.toolhead
        self.last_delta = delta
        unseeded = getattr(self.pc, "lut_unseeded", None)
        if unseeded and unseeded & set(m.members):
            # a rewritten table: pass MSCNT 0 inside this stroke first
            self.reseed(m, s0, sgn, min(delta, CROSS_PERIODS * m.period))
        # no travel when the toolhead is already there (the previous stroke
        # ended at this start: + and - points measured in turn)
        th.manual_move([float(s0[0]), float(s0[1]), None], self.travel_speed)
        th.dwell(SETTLE_TRAVEL)
        th.wait_moves()
        tx0 = self.tx_bytes(m)
        mcu, drops0 = accel_mcu(m.chip), self._drops(m.chip)
        if mcu is not None and mcu_down(mcu):
            raise self.gcmd.error("the MCU of [%s] (%s) is disconnected"
                                  % (m.chip_name, mcu.get_name()))
        client = m.chip.start_internal_client()
        cs, stop_cs = self.poll_current(m)
        try:
            try:
                th.dwell(SETTLE_PRE)
                legacy_compat.set_max_velocities(
                    th, None, m.accel * un, None, None)
                th.manual_move([float(s1[0]), float(s1[1]), None], v * un)
                th.dwell(SETTLE_POST)
            finally:
                client.finish_measurements()
                legacy_compat.set_max_velocities(
                    th, None, self.travel_accel, None, None)
            th.wait_moves()
        finally:
            stop_cs()
        tx1 = self.tx_bytes(m)
        if mcu is not None and (mcu_down(mcu)
                                or self._drops(m.chip) != drops0):
            raise self.gcmd.error(
                "the MCU of [%s] (%s) disconnected during the stroke - its "
                "data is not usable; run again once it is back"
                % (m.chip_name, mcu.get_name()))
        samples = client.get_samples()
        if not samples or len(samples) < 50:
            raise self.gcmd.error("no accelerometer samples from [%s]"
                                  % m.chip_name)
        arr = np.array([(s[0], s[1], s[2], s[3]) for s in samples])
        arr = arr[np.argsort(arr[:, 0], kind="stable")]
        t = arr[:, 0]
        stepper = m.st.stepper
        mcu = past_positions(stepper, t, v,
                             getattr(self.pc, "step_history", None))
        ref = m.st.reference()
        sign = m.st.dir_sign()
        theta = ref[1] + sign * 2.0 * math.pi * (mcu - ref[0]) / \
            m.st.phases()
        pos = (mcu - mcu[0]) * stepper.get_step_dist()
        acc = (arr[:, 1] * u[0] + arr[:, 2] * u[1]) / np.linalg.norm(u)
        cap = CaptureData(t, acc, theta, pos)
        cap.xyz = arr[:, 1:4]
        cap.cs = cs
        cap.tx_bytes = (tx1 - tx0) if tx0 is not None and tx1 is not None \
            else None
        m.fs = cap.fs
        if self.raw is not None:
            self.raw.add({"stepper": m.name, "members": m.members,
                          "speed": v, "dir": sgn,
                          "u": [float(x) for x in m.u],
                          "period_mm": m.period, "chip": m.chip_name,
                          "fs": cap.fs, "tag": tag or {}},
                         t, cap.xyz, theta, pos)
        return cap

    def poll_current(self, m):
        """Read the drivers' actual current scale (CS_ACTUAL / the 2660's
        SE, lowered by CoolStep) and chopper mode (stealth bit) of every
        member while the motor moves: ({member: [(print_time, cs or None,
        stealth or None)]}, stop).  Each driver regulates on its own.  The
        current is read every CS_POLL only where CoolStep can act; else
        only the mode, every MODE_POLL (a UART bus is slow)."""
        out = {}
        reactor = self.printer.get_reactor()
        timers = []
        for name in m.members:
            st = self.pc.steppers[name]
            tmc = st.tmc
            src = current_source(tmc)
            cool = src is not None and coolstep_possible(st)
            mode = has_field(tmc, "stealth")
            if not cool and not mode:
                continue
            reg = src[0] if cool else tmc.fields.lookup_register("stealth")
            mcu = st.stepper.get_mcu()
            pts = out.setdefault(name, [])

            def poll(eventtime, tmc=tmc, mcu=mcu, pts=pts, reg=reg,
                     cool=cool, mode=mode, src=src):
                try:
                    val = tmc.mcu_tmc.get_register(reg)
                except self.printer.command_error:
                    return reactor.NEVER
                now = reactor.monotonic()
                # CS_ACTUAL also from a mode read of the same register
                # (a SPREAD pin can put a TMC2209 into stealthChop with
                # CoolStep while en_spreadcycle says otherwise)
                pts.append((
                    mcu.estimated_print_time(now),
                    tmc.fields.get_field(src[1], val)
                    if src is not None and src[0] == reg else None,
                    tmc.fields.get_field("stealth", val)
                    if mode and tmc.fields.lookup_register("stealth") == reg
                    else None))
                return now + (CS_POLL if cool else MODE_POLL)
            timers.append(reactor.register_timer(poll, reactor.NOW))

        def stop():
            for t in timers:
                reactor.unregister_timer(t)
        return out, stop

    def current_scale(self, m, v, cap, idx):
        """[lowest, median] CS_ACTUAL of the leader inside the cruise window
        (None if not read); remembers the lowest per member and speed."""
        t0, t1 = cap.t[idx[0]], cap.t[idx[-1]]
        out = None
        cap.stealth = None
        for name, pts in (getattr(cap, "cs", None) or {}).items():
            modes = [s for t, c, s in pts if t0 <= t <= t1 and s is not None]
            if modes and any(modes):
                self.stealth_seen.setdefault(name, set()).add(v)
            if name == m.name and modes:
                cap.stealth = [sum(1 for s in modes if s), len(modes)]
            xs = sorted(c for t, c, s in pts
                        if t0 <= t <= t1 and c is not None)
            if not xs:
                continue
            key = (name, v)
            self.cs_min[key] = min(self.cs_min.get(key, xs[0]), xs[0])
            if name == m.name:
                out = [xs[0], xs[len(xs) // 2]]
        return out

    def mode_note(self):
        """Console note if a driver reported stealthChop inside a measured
        cruise (the profile expects spreadCycle or the mode the motor was
        calibrated in; a SPREAD pin or a threshold can switch it), else
        None."""
        # a motor set to stealthChop at every speed is expected there
        seen = sorted((n, vs) for n, vs in self.stealth_seen.items()
                      if not getattr(self.pc.steppers.get(n),
                                     "stealth_everywhere", lambda: False)())
        if not seen:
            return None
        return self._warn(
            "note: the driver reported stealthChop while measuring: %s. "
            "The motor error differs between stealthChop and spreadCycle; "
            "see docs/troubleshooting.md (stealthChop)" % "; ".join(
                "%s at %s mm/s" % (n, ", ".join("%g" % v for v in sorted(vs)))
                for n, vs in seen))

    def driver_note(self):
        """Console note on driver settings the data sheets warn against
        (also listed by PHASE_CORRECTION_STATUS), else None."""
        text = getattr(self.pc, "driver_note_text", lambda: "")()
        return self._warn("advice: %s" % text) if text else None

    def current_note(self):
        """Console note if CoolStep lowered a motor's current below IRUN
        during the measurement, else None."""
        low = []
        for n in self.names:
            tmc = self.pc.steppers[n].tmc
            src = current_source(tmc)
            if src is None or not has_field(tmc, src[2]):
                continue
            irun = tmc.fields.get_field(src[2])
            pts = sorted((v, c) for (s, v), c in self.cs_min.items()
                         if s == n and c < irun)
            if pts:
                low.append("%s %s (of %d)" % (n, ", ".join(
                    "%d at %g mm/s" % (c, v) for v, c in pts), irun))
        if not low:
            return None
        return self._warn("note: CoolStep lowered the coil current while measuring: "
                "CS_ACTUAL %s. The motor error changes with the current; "
                "see docs/troubleshooting.md (CoolStep)" % "; ".join(low))

    def tx_bytes(self, m):
        """Bytes sent to the motor's MCU so far, from the MCU's serial
        statistics text - the cost of the correction in host->MCU traffic
        (queue_step messages).  None if the text has no bytes_write."""
        mcu = m.st.stepper.get_mcu()
        txt = mcu.stats(self.printer.get_reactor().monotonic())[1]
        for part in txt.split():
            if part.startswith("bytes_write="):
                try:
                    return int(part.split("=", 1)[1])
                except ValueError:
                    return None
        return None

    def lockin(self, m, cap, v, hs, axes=False):
        """Lock-in of the harmonics hs in the cruise part of a stroke:
        ({h: complex}, noise, sample indices).  axes: the stroke ran
        without correction; also feed the axes check."""
        # cruise = samples at the commanded speed.  The speed comes from the
        # step position, averaged over at least half an electrical period:
        # at low speed a short window sees few steps (quantization) and the
        # correction's own velocity ripple, and no sample would pass
        vel = cap.velocity(max(VEL_HALF_WINDOW, 0.5 * m.period / v))
        ok = np.flatnonzero(np.abs(np.abs(vel) - v) < 0.02 * v)
        if len(ok) < 40:
            raise self.gcmd.error("cruise too short (%d samples)" % len(ok))
        k = int(0.1 * len(ok))
        idx = ok[k: len(ok) - k]
        gap, med = sample_gap(cap.t, cap.t[idx[0]], cap.t[idx[-1]])
        warned = self.__dict__.setdefault("_gap_warned", set())
        if med > 0 and gap > max(10.0 * med, 0.005) and \
                m.name not in warned:
            # lost samples (overflow, a busy bus): the lock-in counts
            # samples, not time - the reading is less certain
            warned.add(m.name)
            self.info(self._warn(
                "%s: accelerometer [%s] dropped data during a stroke (first "
                "at %g mm/s: %.1f ms gap, samples every %.2f ms) - check "
                "its wiring / bus load" % (m.label, m.chip_name, v,
                                           1000.0 * gap, 1000.0 * med)))
        cap.cs_scale = self.current_scale(m, v, cap, idx)
        a = cap.acc[idx]
        th = cap.theta[idx]
        fe = v / m.period
        out = harmonic_lockin(a, th, hs, fe)
        ad = detrend(a)
        noise = [abs(2.0 * np.mean(ad * np.exp(-1j * q * th)))
                 for q in NOISE_ORDERS if q * fe <= m.fmax()] or [0.0]
        if axes:
            pt = axes_lockin(cap.xyz[idx], th, m.u, self.pc.harmonics, v,
                             m.period, m.fmax())
            pt["speed"] = v
            self.axes.setdefault(m.name, []).append(pt)
        return out, float(np.sqrt(np.mean(np.square(noise)))), idx

    def lockin3(self, m, cap, v, hs, axes=False, per_axis=False):
        """lockin() on all three accelerometer axes: ({h: complex[3]},
        noise per direction, sample indices).  For reading a harmonic along
        the direction the motor actually moves the accelerometer, whatever
        the axes_map is.  per_axis: the noise as an array (x, y, z)."""
        _, _, idx = self.lockin(m, cap, v, hs, axes=axes)
        xyz = np.asarray(cap.xyz, dtype=float)[idx]
        th = cap.theta[idx]
        fe = v / m.period
        out = harmonic_lockin(xyz, th, hs, fe)
        xyz = detrend(xyz)
        noise = [np.abs(2.0 * np.mean(
            xyz * np.exp(-1j * q * th)[:, None], axis=0)) ** 2
            for q in NOISE_ORDERS if q * fe <= m.fmax()] or [np.zeros(3)]
        sig = np.sqrt(np.mean(noise, axis=0))
        if per_axis:
            return out, sig, idx
        return out, float(np.sqrt(np.mean(sig ** 2))), idx

    def log_run(self, m, v, sgn, cap, idx, cs, nz, kind=None, **extra):
        """Keep one cruise: corrections per stepper {name: {h: c}}, the
        3-axis lock-in of every measurable harmonic, noise, timing."""
        hs = [h for h in self.pc.harmonics if m.measurable(h, v)]
        xyz = detrend(np.asarray(cap.xyz, dtype=float)[idx])
        th = cap.theta[idx]
        z3 = {str(h): [[round(float(x.real), 6), round(float(x.imag), 6)]
                       for x in 2.0 * np.mean(
                           xyz * np.exp(-1j * h * th)[:, None], axis=0)]
              for h in hs}
        t = cap.t
        entry = {"stepper": m.name, "speed": v, "dir": sgn, "kind": kind,
                 "cs": {s: {str(h): [round(c.real, 7), round(c.imag, 7)]
                            for h, c in c2.items()} for s, c2 in cs.items()},
                 "z3": z3, "noise": nz, "u": [float(x) for x in m.u],
                 "samples": int(len(idx)), "fs": cap.fs,
                 "t_capture": [float(t[0]), float(t[-1])],
                 "t_cruise": [float(t[idx[0]]), float(t[idx[-1]])],
                 "wall": time.time()}
        entry.update(extra)
        self.run_log.append(entry)

    def axes_report(self):
        """{stepper: axes_verdict()} for the report."""
        return {n: axes_verdict(pts) for n, pts in sorted(self.axes.items())}

    def axes_note(self):
        """Console note when the axes check points to a wrong axes_map,
        else None."""
        lines = []
        for n, r in sorted(self.axes_report().items()):
            if not r or not r["warn"]:
                continue
            m = self.motors[n]
            what = []
            if "across" in r["warn"]:
                what.append("%.1fx stronger across the motor's direction "
                            "than along it" % r["across_ratio"])
            if "z" in r["warn"]:
                what.append("%.1fx stronger in Z than along the motor's "
                            "direction" % r["z_ratio"])
            lines.append(
                "WARNING: %s: the motor harmonics are %s (%d strokes "
                "without correction). The accelerometer's axes_map "
                "of [%s] may be wrong, which makes the measurement see the "
                "wrong direction - check it (docs/troubleshooting.md, "
                "axes check) and calibrate again" % (
                    n, " and ".join(what), r["points"], m.chip_name))
        return self._warn("\n".join(lines)) if lines else None

    def save_result(self):
        """Save the profile after a calibration -> (saved, text for the
        console).  A failed write (disk full, permissions) must not hide
        the report: the new tables work until Klipper restarts, the file
        keeps the old ones, and the console says so."""
        try:
            return True, self.pc.save_profile({"calibration": self.session})
        except Exception as e:
            # a command error (disk full ...) or anything else: the
            # measurement is done, the console must get its result
            if not isinstance(e, self.printer.command_error):
                logging.exception("phase_correction: saving the profile")
                e = "%s: %s" % (type(e).__name__, e)
            self._warn("profile NOT SAVED (%s): the new tables work until "
                       "Klipper restarts; PHASE_CORRECTION_SAVE retries" % e)
            return False, "NOT SAVED (%s - the new tables work until "\
                "Klipper restarts, PHASE_CORRECTION_SAVE retries)" % e

    def _warn(self, note):
        """A note of the run, also kept for the panels (last_run)."""
        if note not in self.pc.run_warnings:
            self.pc.run_warnings.append(note)
        return note

    def speeds_for(self, m, given, default_fe):
        if given:
            speeds = sorted(given)
        else:
            speeds = default_speeds(m.period, default_fe)
        out, whys = [], []
        for v in speeds:
            delta, why = self.plan(m, v)
            if delta is None:
                self.info("%s: skipping %.0f mm/s - %s" % (m.name, v, why))
                whys.append(why)
                continue
            out.append((v, delta))
        if not out:
            first = whys[0] if whys else "no speeds given"
            hint = ("move the centre away from the edge (calibration_center "
                    "or CENTER_X=/CENTER_Y=; without them the first "
                    "[resonance_tester] probe_points entry is used), lower "
                    "calibration_margin or raise ACCEL="
                    if first.startswith("not enough travel") else
                    "lower the speeds or raise MAX_SPEED= / max_velocity")
            raise self.gcmd.error(
                "%s: no usable calibration speed - all %d speeds skipped, "
                "the lowest one (%.0f mm/s) because: %s. Fix: %s "
                "(docs/troubleshooting.md)" % (
                    m.name, len(speeds), speeds[0] if speeds else 0, first,
                    hint))
        return out

    def write_json(self, prefix, data):
        try:
            os.makedirs(self.pc.results_dir, exist_ok=True)
        except OSError as e:
            raise self.gcmd.error("cannot create %s: %s"
                                  % (self.pc.results_dir, e))
        path = os.path.join(self.pc.results_dir,
                            "%s-%s.json" % (prefix, self.session))
        data = dict(data, schema=REPORT_SCHEMA)
        data.setdefault("type", prefix)
        data.setdefault("session", self.session)
        data.setdefault("meta", self.pc.meta())
        data.setdefault("accel_rates", {k: round(v, 1) for k, v in
                                        self.accel_rates.items()})
        data.setdefault("axes_check", self.axes_report())
        # the tables loaded when the report is written: after a calibration
        # the new ones, after a verification the ones its "on" arm used
        # (restored by then), so a panel can tell whether a report belongs
        # to the tables in use (status tables_id)
        data.setdefault("tables_id", self.pc.tables_ids())
        offsets = getattr(self.pc, "group_offsets", None)
        end = offsets() if offsets is not None else None
        if end or getattr(self, "offsets_start", None):
            data.setdefault("group_offsets", {
                "start": getattr(self, "offsets_start", None), "end": end})
        # driver die temperatures (TMC2240 and others that report one):
        # context for drift between sessions
        t_end = driver_temps(self.pc, getattr(self, "names", []))
        if t_end or getattr(self, "temps_start", None):
            data.setdefault("driver_temp_c", {
                "start": getattr(self, "temps_start", None), "end": t_end})
        if self.raw is not None and self.raw.cruises:
            raw_path = os.path.join(self.pc.results_dir, "raw-%s-%s.npz"
                                    % (prefix, self.session))
            try:
                # in a thread: compressing it in the reactor stalls klippy
                # for seconds (MCU clock sync lost -> "Timer too close")
                self.raw.write(raw_path, prefix, self.session, data["meta"],
                               background=True)
                data["raw"] = {"file": os.path.basename(raw_path),
                               "strokes": len(self.raw.cruises),
                               "truncated": self.raw.truncated}
            except OSError as e:
                self.info("raw data NOT WRITTEN (%s)" % e)
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(_finite_json(data), f, indent=1,
                          default=_json_fallback,
                          allow_nan=False)
            os.replace(tmp, path)
        except OSError as e:
            try:
                os.remove(tmp)      # no half-written file left behind
            except OSError:
                pass
            raise self.gcmd.error("cannot write report %s: %s" % (path, e))
        self.pc.last_report = os.path.basename(path)
        plot(path)
        return path

