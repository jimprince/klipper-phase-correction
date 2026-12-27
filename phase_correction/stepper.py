# Phase correction: per-stepper state, electrical angle reference and the
# native wrapper lifecycle (attach / detach / table push)
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import logging
import math

from . import core, legacy_compat, mslut
from .actuators import has_field
from .links import trouble

MAXH = 8                 # harmonic slots (C side: PS_MAXH)
STOCK_MAX_ERROR = 0.000025
FP_FIELDS = ("mres", "intpol", "toff", "hstrt", "hend", "tbl", "tpfd", "chm",
             "vhighchm", "vhighfs", "en_pwm_mode", "en_spreadcycle",
             "tpwmthrs", "shaft", "semin",
             # the current scaling behind run_current: the same amps can
             # come from another IRUN / GLOBALSCALER / range (Kalico's
             # driver_CS, the TMC2240 / 5262 current_range)
             "irun", "globalscaler", "current_range",
             # TMC5262 current / angle regulator
             "cur_p", "cur_i", "angle_p", "angle_i",
             # step filter (TMC22xx), TMC2130 / 2660 chopper details;
             # not dedge: Klipper sets it from the MCU build's step-on-both-
             # edges support, a reflash may flip it (driver_notes reads it)
             "multistep_filt", "rndtf", "hdec", "sync", "vsense")
# only recorded while stealthChop can run (en_pwm_mode): the TMC2240's
# phase carry-over into spreadCycle and the TMC5262's regulator (Klipper
# PR #7408 would set them also for spreadCycle, where they do nothing)
FP_STEALTH_FIELDS = ("sg4_angle_offset", "cur_p", "cur_i", "angle_p",
                     "angle_i")
# changed by the driver's idle current on the TMC2660, not a setup change
FP_SKIP = {"tmc2660": ("vsense",)}
# vhighfs/vhighchm switch to full steps / constant off time above THIGH;
# THIGH itself only counts when one of them is on (otherwise it just ends
# the CoolStep window, and autotune recomputes it)
# semin > 0 = CoolStep on (klipper_tmc_autotune enables it on X/Y above
# ~0.75 rotation distance per second): the driver may lower the coil
# current with the load, and the motor error depends on the current
# Microstep wave table (MSLUT) fields: a custom table changes the current
# vector on every MSCNT, so all tables calibrated on another wave are void.
# TMC2240 offset_sin90 trims coil quadrature the same way.
WAVE_FIELDS = mslut.LUT_FIELDS + ("offset_sin90",)
# Klipper/Kalico defaults (klippy/extras/tmc.py TMCWaveTableHelper)
WAVE_DEFAULT = dict(mslut.DEFAULT, offset_sin90=0)
# Drivers with MSCNT/MSTEP readback (Kalico/Klipper TMC phase tracking)
TMC_DRIVERS = ("tmc5160", "tmc5262", "tmc2240", "tmc2130", "tmc2209",
               "tmc2208", "tmc2660")
# Speed-dependent defaults expressed as electrical frequency (Hz), converted
# with the motor's electrical period (4 full steps of travel). Full
# correction from 3 Hz (2.4 mm/s at 0.8 mm): on black2 (0.13.1, two
# accelerometers) it removed 60-80 % of H2/H8 at 5-6 mm/s where the old
# 2.5-12.5 Hz ramp removed 20-40 %, and changed nothing from 10 mm/s up;
# the simulation showed no step timing problems at reversals.
F_MIN, F_FULL, F_BAND = 0.625, 3.0, 3.0
# standstill MSCNT reads that count against the steps before a driver is
# reported as counting the other way (one could be a lost-step accident)
OPPOSITE_CONFIRM = 2
# standstill MSCNT reads that did not move although the motor did, before
# the counter is reported as stuck
STUCK_CONFIRM = 2
# drivers whose IOIN register carries the chip version in bits 31..24
# (the tmc2208 module also drives the 2225, tmc2209 the 2226; the 2660 has
# no IOIN, the 5262 no version field)
IOIN_VERSION_DRIVERS = ("tmc2130", "tmc2208", "tmc2209", "tmc2240",
                        "tmc5160")


# a shift that changes while the motor moves (a TRIM gain while printing, a
# correction that ends or starts mid-move): largest change per step
# generation, in microsteps
RAMP_STEPS = 0.25
# an angle reference this close to the one in use is the same (MSCNT counts of
# 1024 per electrical period): no shift moves by RAMP_STEPS for it
REF_SAME = 2.0


def _wrap(c):
    """MSCNT counts wrapped to -512..512."""
    return (c + 512.0) % 1024.0 - 512.0


def counting_verdict(prev, cur, sign, phases):
    """Do two standstill reads (mcu_pos, mscnt) follow the steps?

    "same": MSCNT moved with the steps (the normal case); "opposite": it
    moved the same amount the other way - the [tmc] section reads a driver
    that counts against this stepper (cs_pin / uart_pin of another driver,
    e.g. swapped within an AWD pair, or an inverted driver direction);
    "stuck": the motor moved but the counter read the same value (the
    section reads a driver that gets no step pulses, or reads that do not
    come back from the driver: issue Discord 10. 12. 2026, MSCNT 0 at every
    homing); "mismatch": neither (lost steps, a driver reset); None: the two
    positions cannot tell (less than two microsteps away from a multiple of
    half the electrical period, where both directions land on the same
    count; a stuck counter shows also at half a period)."""
    q = 1024.0 / phases
    tol = q / 2.0 + 0.5
    exp = sign * q * (cur[0] - prev[0])
    d = cur[1] - prev[1]
    if abs(_wrap(d)) < 0.5 and abs(_wrap(exp)) >= q - 0.5:
        # moved at least a microstep (not a whole period), counter did not
        return "stuck"
    if abs(_wrap(2.0 * exp)) <= 4.0 * tol:
        # the two hypotheses need a clear gap (at least two microsteps)
        return None
    if abs(_wrap(d - exp)) <= tol:
        return "same"
    if abs(_wrap(d + exp)) <= tol:
        return "opposite"
    return "mismatch"


LAYOUT_MISMATCH = (
    "stepper_kinematics layout mismatch - the plugin does not match this "
    "firmware. Update the plugin and Klipper. %s"
    % trouble("correction-disabled-firmware-mismatch"))


def merge_motor_notes(per_motor):
    """[(motor, text)] -> ["motor, motor: text"], one line per text in the
    order first seen (four AWD motors with the same note: one line)."""
    order, who = [], {}
    for n, t in per_motor:
        if t not in who:
            order.append(t)
            who[t] = []
        if n not in who[t]:
            who[t].append(n)
    return ["%s: %s" % (", ".join(who[t]), t) for t in order]


def wave_label(wave):
    """'default' for the stock sine table, else a short stable hash."""
    if all(WAVE_DEFAULT.get(k) == v for k, v in wave.items()):
        return "default"
    h = 0
    for k in sorted(wave):
        for ch in "%s=%d;" % (k, wave[k]):
            h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return "custom-%08x" % h


# internal clock (Hz) per driver, as Klipper's TMC_FREQUENCY
TMC_FREQ = {"tmc2240": 12.5e6, "tmc2130": 13.2e6}


class CorrectedStepper:
    """Per-stepper wrapper state."""

    legacy = None

    def __init__(self, pc, name, stepper, tmc):
        self.pc = pc
        self.name = name
        self.stepper = stepper
        self.tmc = tmc
        self.ffi, self.flib, self.plib = ffi, flib, plib = core.get_ffi()
        raw = plib.phase_sk_alloc()
        if raw == ffi.NULL:
            raise pc.printer.config_error("phase_correction: out of memory")
        self.wrapper = ffi.gc(raw, plib.phase_sk_free)
        if hasattr(stepper, "_syncemitter"):
            self.se = stepper._syncemitter
            self.legacy = None
        else:
            self.se = None
            self.legacy = legacy_compat.LegacyStepperBridge(
                stepper, pc.toolhead)
        self.inner_ref = None
        self.attached = False
        self.debug_ref = None   # (mcu_pos, mscnt) for batch tests
        self.fine = 0.0         # MSCNT counts the driver sits off-grid
        self.ref_ok = True      # False after a gross MSCNT mismatch
        self.last_read = None   # (mcu_pos, mscnt) of the last standstill read
        self.opposite = 0       # reads in a row that counted the other way
        self.reversed = False   # MSCNT counts against the steps: no reference
        self.stuck_n = 0        # reads in a row whose counter did not move
        self.stuck = None       # why the counter is stuck (text): no reference
        self.pushed = None
        self.pushed_k = None
        self.tables_dirty = False   # set_trim(defer=True): push at reconcile
        self.pushed_gain = None     # TRIM gain of the tables in C
        self.pushed_mute = None
        self.pushed_ref = None  # (ref_mcu, angle0) the C side works with
        self.fading = False     # no longer wanted, but still moving
        self.settling = False   # just attached (or another angle): the gain
        #                         to start from is still open, settle()

    # electrical angle reference -------------------------------------------
    def dir_sign(self):
        return 1 if self.stepper.get_dir_inverted()[0] else -1

    def phases(self):
        return self.tmc.get_phase_offset()[1]

    def reference(self):
        """(ref_mcu, angle0) or None; angle = angle0 + sign*2pi*(p-ref)/P.
        None while unknown or after the driver disagreed with it."""
        if self.debug_ref is None and (not self.ref_ok or self.reversed
                                       or self.stuck):
            return None
        return self.raw_reference()

    def ref_problem(self):
        """Why the motor has no angle reference (None if it has one)."""
        if self.reference() is not None:
            return None
        if self.reversed and self.debug_ref is None:
            return self.REVERSED_TEXT
        if self.stuck and self.debug_ref is None:
            return self.stuck
        if not self.ref_ok:
            return "MSCNT does not match the tracked phase"
        return "motor not enabled yet - home the printer"

    def raw_reference(self):
        if self.debug_ref is not None:
            mcu, mscnt = self.debug_ref
            return mcu, 2.0 * math.pi * mscnt / 1024.0
        moff, phases = self.tmc.get_phase_offset()
        if moff is None:
            return None
        return 0, 2.0 * math.pi * (self.dir_sign() * moff / phases
                                   + self.fine / 1024.0)

    def read_mscnt(self):
        fields = self.tmc.fields
        name = "mscnt" if has_field(self.tmc, "mscnt") else "mstep"  # 2660
        reg = self.tmc.mcu_tmc.get_register(fields.lookup_register(name))
        return fields.get_field(name, reg)

    def period(self):
        """Electrical period in mm of this motor's travel."""
        return self.phases() * self.stepper.get_step_dist()

    def speed_params(self):
        """(vmin, vfull, fade0, fade1, band) in motor mm/s."""
        pc = self.pc
        per = self.period()
        vmin = pc.speed_min if pc.speed_min is not None else F_MIN * per
        vfull = pc.speed_full if pc.speed_full is not None else F_FULL * per
        band = pc.blend_band if pc.blend_band is not None else F_BAND * per
        if pc.fade_start is not None and pc.fade_end is not None:
            f0, f1 = pc.fade_start, pc.fade_end
        else:
            vtop = max((p[0] for d in (0, 1) for h in pc.harmonics
                        for p in pc.store.tables[self.name][d][h]),
                       default=0.0)
            f0, f1 = 1.05 * vtop, 1.25 * vtop
        return vmin, vfull, f0, f1, band

    def mscnt_error(self):
        """(mscnt, predicted, error) in counts; call at standstill."""
        mscnt = self.read_mscnt()
        pos = self.stepper.get_mcu_position()
        self.note_read(pos, mscnt)
        pred = self.angle_at_mcu(pos)
        pred = (pred / (2.0 * math.pi) * 1024.0) % 1024.0
        return mscnt, pred, _wrap(mscnt - pred)

    REVERSED_TEXT = (
        "the driver's microstep counter (MSCNT) runs against the steps: the "
        "[tmc] section reads another driver (cs_pin / uart_pin swapped, e.g. "
        "within an AWD pair) or the driver direction is inverted (shaft)")

    STUCK_TEXT = (
        "the driver's microstep counter (MSCNT) does not move with the steps: "
        "the [tmc] section reads a driver that gets no step pulses from this "
        "motor (cs_pin / uart_pin of another slot), or reads do not come "
        "back from the driver")

    def ioin_version(self):
        """(raw IOIN, version byte) or None: no version field on this
        driver, a batch test, or the read failed.  Blocks like read_mscnt."""
        if self.driver_name() not in IOIN_VERSION_DRIVERS:
            return None
        try:
            if self.pc.printer.get_start_args().get("debugoutput") is not None:
                return None     # every register reads 0 in a batch test
            raw = int(self.tmc.mcu_tmc.get_register("IOIN"))
        except Exception:
            logging.exception("phase_correction: %s IOIN read failed",
                              self.name)
            return None
        return raw, (raw >> 24) & 0xFF

    def stuck_text(self):
        """Why the counter does not move, sharpened by the driver's IOIN
        version when it has one (0 / 0xff: reads do not come back)."""
        got = self.ioin_version()
        if got is None:
            return self.STUCK_TEXT
        raw, ver = got
        if ver in (0, 0xFF):
            return ("the driver's microstep counter (MSCNT) does not move "
                    "with the steps, and its IOIN register reads 0x%08x "
                    "(version 0x%02x): reads do not come back from the "
                    "driver (check the SPI / UART wiring and pins and the "
                    "module's logic power), so "
                    "Klipper cannot see its faults (overtemperature, short) "
                    "either" % (raw, ver))
        return ("the driver's microstep counter (MSCNT) does not move with "
                "the steps although the driver answers (IOIN version "
                "0x%02x): the [tmc] section most likely talks to a driver "
                "that gets no step pulses from this motor (check cs_pin / "
                "uart_pin against the slot the motor is wired to)" % ver)

    def _say(self, msg):
        logging.warning(msg)
        try:
            self.pc._respond(msg)
        except Exception:
            logging.exception("phase_correction: respond failed")

    def note_read(self, pos, mscnt):
        """Compare this standstill read with the previous one: a driver
        whose counter runs the other way, or does not move at all, gets no
        angle reference.  The firmware's own phase tracking cannot catch
        it: Kalico re-reads MSCNT at every homing and only logs "phase
        change"."""
        prev, self.last_read = self.last_read, (pos, mscnt)
        if prev is None or self.debug_ref is not None:
            return
        v = counting_verdict(prev, self.last_read, self.dir_sign(),
                             self.phases())
        if v is None:
            return
        if v == "stuck":
            self.opposite = 0
            self.stuck_n += 1
            if self.stuck_n >= STUCK_CONFIRM and not self.stuck:
                # no reference before the IOIN read below can yield
                self.stuck = self.STUCK_TEXT
                self.stuck = self.stuck_text()
                self._say("phase_correction: %s: %s. Correction off for this "
                          "motor (docs/troubleshooting.md)" % (self.name,
                                                               self.stuck))
            return
        self.stuck_n = 0
        if v == "same" and self.stuck:
            logging.info("phase_correction: %s MSCNT moves with the steps "
                         "again", self.name)
            self.stuck = None
        if v != "opposite":
            self.opposite = 0
            if v == "same" and self.reversed:
                logging.info("phase_correction: %s MSCNT follows the steps "
                             "again", self.name)
                self.reversed = False
            return
        self.opposite += 1
        if self.opposite >= OPPOSITE_CONFIRM and not self.reversed:
            self.reversed = True
            self._say("phase_correction: %s: %s. Correction off for this "
                      "motor (docs/troubleshooting.md)" % (
                          self.name, self.REVERSED_TEXT))

    # Runs from the stepper:sync_mcu_position event (after homing / set
    # position).  Handlers run in registration order = config order: with
    # [phase_correction] above the [tmc...] sections the driver's offset may
    # still be the previous one; that offset is normally unchanged, and the
    # error is reported by STATUS MSCNT=1.
    def measure_fine(self):
        """The firmware tracks the phase in whole microsteps; the driver may sit
        between them (MSCNT not a multiple of 1024/phases).  Measure that
        constant sub-step offset at standstill."""
        if self.debug_ref is not None or self.raw_reference() is None:
            return
        try:
            mscnt, pred, err = self.mscnt_error()
        except Exception:
            # keep the previous state; the firmware's own phase tracking
            # (whole microsteps) is still valid
            logging.exception("phase_correction: %s MSCNT read failed",
                              self.name)
            return
        fine = self.fine + err
        q = 1024.0 / self.phases()
        if abs(fine) > q / 2.0 + 0.5:
            # the driver is not where the firmware thinks: never correct
            # with a wrong angle, stay inactive until the next good match
            if self.ref_ok:
                logging.warning(
                    "phase_correction: %s MSCNT %d differs from the tracked "
                    "phase by %.1f counts - correction off for this motor",
                    self.name, mscnt, fine)
            self.ref_ok = False
            self.fine = 0.0
            return
        if not self.ref_ok:
            logging.info("phase_correction: %s MSCNT matches again", self.name)
        self.ref_ok = True
        if fine != self.fine:
            logging.info("phase_correction: %s sub-step offset %.1f counts",
                         self.name, fine)
        self.fine = fine

    def k_abs(self):
        return 2.0 * math.pi / (self.phases() * self.stepper.get_step_dist())

    def angle_at_mcu(self, mcu_pos):
        ref = self.raw_reference()
        if ref is None:
            return None
        return ref[1] + (self.dir_sign() * 2.0 * math.pi
                         * (mcu_pos - ref[0]) / self.phases())

    # compression tolerance -------------------------------------------------
    # the step command the firmware set up for this stepper: Kalico
    # bleeding-edge's high_precision_step_compress uses queue_step_hp, and
    # the step queue then encodes that format - another tag here makes the
    # MCU shut down with "Invalid command"
    STEP_CMD = "queue_step oid=%c interval=%u count=%hu add=%hi"
    STEP_CMD_LINE = "queue_step oid=%c interval=%u count=%hu add=%hi line=%u"
    STEP_CMD_HP = ("queue_step_hp oid=%c interval=%u count=%hu "
                   "add=%hi add2=%hi shift=%hi")

    def step_command(self):
        if getattr(self.stepper, "_high_precision_stepcompr", False):
            return self.STEP_CMD_HP
        return self.STEP_CMD

    def _lookup_step_tag(self, mcu):
        cmd = self.step_command()
        try:
            return legacy_compat.lookup_command_tag(mcu, cmd)
        except Exception:
            if cmd == self.STEP_CMD:
                return legacy_compat.lookup_command_tag(
                    mcu, self.STEP_CMD_LINE)
            raise

    def _get_active_sk(self):
        if self.legacy is not None:
            return self.legacy.get_sk()
        return self.flib.syncemitter_get_stepper_kinematics(self.se)

    def _set_active_sk(self, sk):
        if self.legacy is not None:
            self.legacy.set_sk(sk)
        else:
            self.flib.syncemitter_set_stepper_kinematics(self.se, sk)

    def _get_stepcompress(self):
        if self.legacy is not None:
            return self.legacy.get_stepcompress()
        return self.flib.syncemitter_get_stepcompress(self.se)

    def _sk_trapq(self, sk):
        if hasattr(self.flib, "itersolve_get_trapq"):
            return self.flib.itersolve_get_trapq(sk)
        return legacy_compat.peek_sk(self.ffi, self.plib, sk)[0]

    def set_max_error(self, seconds):
        mcu = self.stepper.get_mcu()
        step_tag = self._lookup_step_tag(mcu)
        dir_tag = legacy_compat.lookup_command_tag(
            mcu, "set_next_step_dir oid=%c dir=%c")
        sc = self._get_stepcompress()
        ticks = mcu.seconds_to_clock(seconds)
        if self.legacy is not None:
            self.flib.stepcompress_fill(sc, ticks, step_tag, dir_tag)
        else:
            self.flib.stepcompress_fill(sc, self.stepper.get_oid(),
                                        ticks, step_tag, dir_tag)

    # tables ----------------------------------------------------------------
    def ramp_gain(self, tables, gain, k):
        """The next gain on the way from the one in C to 'gain'."""
        old = self.pushed_gain
        if old is None:
            return gain
        peak = sum(max((p[1] for d in (0, 1) for p in tables[d][h]),
                       default=0.0) for h in self.pc.harmonics)
        if peak <= 0.0:
            return gain
        most = RAMP_STEPS * self.stepper.get_step_dist() * k / peak
        return min(max(gain, old - most), old + most)

    def push_tables(self, ramp=False):
        """Copy the tables to the helper (magnitudes rad -> mm).  ramp:
        the motor may be moving - a changed TRIM gain in small steps, one
        per call; tables_dirty stays set until it is reached."""
        ffi, plib = self.ffi, self.plib
        k = self.k_abs()
        hs = self.pc.harmonics
        ok = plib.phase_sk_set_harmonics(self.wrapper, len(hs),
                                         ffi.new("int[]", hs)) == 0
        tables = self.pc.store.tables[self.name]
        # PHASE_CORRECTION_TRIM: the whole correction scaled
        want = 0.0 if self.fading else \
            getattr(self.pc, "trim_gain", lambda n: 1.0)(self.name)
        g = self.ramp_gain(tables, want, k) if ramp else want
        for d in (0, 1):
            for slot, h in enumerate(hs):
                t = tables[d][h]
                v = ffi.new("double[]", [p[0] for p in t] or [0.0])
                m = ffi.new("double[]", [p[1] * g / k for p in t] or [0.0])
                p_ = ffi.new("double[]", [p[2] for p in t] or [0.0])
                ok &= plib.phase_sk_set_table(self.wrapper, d, slot, len(t),
                                              v, m, p_) == 0
        if not ok:   # Python and C limits disagree (checked at connect)
            raise self.pc.printer.command_error(
                "phase_correction: table exceeds the C helper's limits")
        self.pushed_k = k
        self.pushed_gain = g
        self.tables_dirty = g != want

    # reconcile (runs before every step generation, must not pause) ---------
    def wanted(self, cur):
        if not self.pc.is_active(self.name):
            return False
        # a motor group as a whole: a member without its angle (driver
        # reset, reversed) takes the others off too, a lone share of a
        # joint split can add error
        # ... and the motors of one JOINT=1 calibration (unit_of)
        for m in getattr(self.pc, "unit_of", self.pc.group_of)(self.name):
            st = self.pc.steppers.get(m)
            if st is None or st.reference() is None:
                return False
        tq = self._sk_trapq(cur)
        return tq == self.pc.toolhead.get_trapq()

    def jump(self):
        """Would taking the correction off (or putting it on) here move the
        motor by more than a small part of a microstep at once?  Several
        steps on one clock tick shut klippy down ("Invalid sequence").  A
        shift that is not known (< 0) counts as one that would."""
        p = self.plib.phase_sk_pending(self.wrapper)
        return p < 0.0 or p > RAMP_STEPS * self.stepper.get_step_dist()

    def ref_changed(self):
        """The angle reference is another one than the C side works with
        (the driver was reset and read again).  A new position of the same
        reference (homing) is none."""
        if self.pushed_ref is None:
            return False
        (m0, a0), (m1, a1) = self.pushed_ref, self.reference()
        d = (a1 - a0) / (2.0 * math.pi) \
            - self.dir_sign() * float(m1 - m0) / self.phases()
        return abs(_wrap(1024.0 * d)) > REF_SAME

    def fade_out(self):
        """No longer wanted.  True: the motor is moving with a shift, which
        goes down a little with every step generation (same angle reference
        as before); False: detach now."""
        if self._sk_trapq(self.inner_ref) \
                != self.pc.toolhead.get_trapq() \
                or (self.fading and not self.pushed_gain) or not self.jump():
            return False
        if not self.fading:
            self.fading = True
            logging.info("phase_correction: %s lost its correction (or got "
                         "another angle reference) while moving, fading out",
                         self.name)
        self.push_tables(ramp=True)
        return True

    def reconcile(self):
        """Bring the syncemitter in line with the wanted state, before every
        step generation (flush callback):
          attached, but evicted by klippy (set_stepper_kinematics)  -> drop
          attached, but no longer wanted                -> hand back, detach
          (in the middle of a move: first fade the shift out, fade_out())
          detached and wanted (enabled, reference known, on the toolhead's
          trapq)                                         -> attach
        then mirror the inner kinematics' fields and push changed tables /
        parameters.  Returns True if the step generation scan windows
        changed (the caller rescans them)."""
        rescan = False
        cur = self._get_active_sk()
        if self.attached:
            if cur != self.wrapper:
                # evicted by stepper.set_stepper_kinematics()
                self.plib.phase_sk_presync(self.wrapper)
                self.plib.phase_sk_detach(self.wrapper)
                self._detached()
                rescan = True
            elif not self.wanted(self.inner_ref):
                # presync first: a set_position() since the last flush is
                # only in the inner kinematics, and detach copies the
                # wrapper's position back (a stale one makes the solver
                # emit the whole difference at once: "Invalid sequence")
                changed = self.plib.phase_sk_presync(self.wrapper)
                if self.fade_out():
                    return bool(changed)
                self.plib.phase_sk_detach(self.wrapper)
                self._set_active_sk(self.inner_ref)
                self._detached()
                return True
            elif self.ref_changed() or self.fading:
                # wanted (again).  Another angle while a shift is on: first
                # down to nothing with the old one, then like an attach (the
                # old shift may only be passing zero, the new one need not
                # be there); the same angle goes straight back up
                if self.ref_changed():
                    changed = self.plib.phase_sk_presync(self.wrapper)
                    if self.fade_out():
                        return bool(changed)
                    rescan, self.settling = bool(changed), True
                if self.fading:
                    self.fading, self.tables_dirty = False, True
        if not self.attached:
            if cur == self.ffi.NULL or not self.wanted(cur):
                return rescan
            inner = self.stepper.get_stepper_kinematics()
            if inner != cur:
                return rescan
            # before attach: presync reads and writes the firmware's struct
            # through this build's layout
            if not self.peek_ok(cur):
                self.pc.fatal(LAYOUT_MISMATCH)
                return rescan
            self.inner_ref = inner          # keeps the inner sk alive
            self.plib.phase_sk_attach(self.wrapper, cur)
            if not self.layout_ok(cur):
                self.plib.phase_sk_detach(self.wrapper)
                self.inner_ref = None
                self.pc.fatal(LAYOUT_MISMATCH)
                return rescan
            self._set_active_sk(self.wrapper)
            self.attached = True
            self.settling = True        # no shift before: nothing to ramp
            self.pushed = None
            self.pushed_mute = None
            self.set_max_error(self.pc.link_error(self))
            rescan = True
        if self.plib.phase_sk_presync(self.wrapper):
            rescan = True
        k = self.k_abs()
        if k != self.pushed_k or self.tables_dirty:
            self.push_tables(ramp=k == self.pushed_k and not self.settling)
        ref_mcu, angle0 = self.pushed_ref = self.reference()
        # C: angle = angle0 + k_signed * (position - origin); the table
        # magnitudes were converted with |k| (push_tables), the sign of k
        # is only the direction the electrical angle runs with position
        params = (self.stepper.mcu_to_commanded_position(ref_mcu), angle0,
                  self.dir_sign() * k) + self.speed_params()
        if params != self.pushed:
            self.plib.phase_sk_set_params(self.wrapper, *params)
            self.pushed = params
        mute = 1 if self.pc.homing_muted() else 0
        if mute != self.pushed_mute:
            self.plib.phase_sk_set_mute(self.wrapper, mute)
            self.pushed_mute = mute
        if self.settling and not mute:
            self.settle()
        return rescan

    def settle(self):
        """Just attached, or another angle reference: with the shift of this
        moment, the whole correction (at a standstill) or a start from
        nothing (in the middle of a move).
        Not known yet (phase_sk_pending() < 0): muted for this step
        generation, the next one has the moves."""
        if self.plib.phase_sk_pending(self.wrapper) < 0.0:
            self.plib.phase_sk_set_mute(self.wrapper, 1)
            self.pushed_mute = 1
            return
        self.settling = False
        if self.jump():
            logging.info("phase_correction: %s switched on while moving, "
                         "fading in", self.name)
            self.pushed_gain = 0.0
            self.push_tables(ramp=True)

    def peek_ok(self, inner):
        """This build's view of the firmware's struct stepper_kinematics
        (read only) against the firmware's own accessors."""
        ffi, flib = self.ffi, self.flib
        tq = ffi.new("struct trapq **")
        pos, pre, post = (ffi.new("double *") for _ in range(3))
        self.plib.phase_sk_peek(inner, tq, pos, pre, post)
        if hasattr(flib, "itersolve_get_trapq"):
            return (tq[0] == flib.itersolve_get_trapq(inner)
                    and pos[0] == flib.itersolve_get_commanded_pos(inner)
                    and pre[0] == flib.itersolve_get_gen_steps_pre_active(inner)
                    and post[0] == flib.itersolve_get_gen_steps_post_active(inner))
        return (tq[0] == self.stepper.get_trapq()
                and pos[0] == flib.itersolve_get_commanded_pos(inner)
                and pre[0] >= 0.0 and post[0] >= 0.0)

    def layout_ok(self, inner):
        """Check the wrapper's view of struct stepper_kinematics against the
        firmware's own accessors (guards against ABI drift)."""
        w, flib = self.wrapper, self.flib
        if hasattr(flib, "itersolve_get_trapq"):
            return (flib.itersolve_get_trapq(w) == flib.itersolve_get_trapq(inner)
                    and flib.itersolve_get_commanded_pos(w)
                    == flib.itersolve_get_commanded_pos(inner)
                    and flib.itersolve_get_gen_steps_pre_active(w)
                    == flib.itersolve_get_gen_steps_pre_active(inner)
                    and abs(flib.itersolve_get_gen_steps_post_active(w)
                            - flib.itersolve_get_gen_steps_post_active(inner)
                            - self.plib.phase_sk_lookback()) < 1e-9)
        tq_w, pos_w, pre_w, post_w = legacy_compat.peek_sk(
            self.ffi, self.plib, w)
        tq_i, pos_i, pre_i, post_i = legacy_compat.peek_sk(
            self.ffi, self.plib, inner)
        return (tq_w == tq_i == self.stepper.get_trapq()
                and flib.itersolve_get_commanded_pos(w)
                == flib.itersolve_get_commanded_pos(inner) == pos_w == pos_i
                and pre_w == pre_i
                and abs(post_w - post_i - self.plib.phase_sk_lookback()) < 1e-9)

    def presync_only(self):
        if self.attached:
            self.plib.phase_sk_presync(self.wrapper)

    def _detached(self):
        self.attached = False
        self.inner_ref = None
        self.pushed = self.pushed_ref = None
        self.settling = False
        if self.fading:
            # the tables in C are scaled down: the next attach needs them whole
            self.fading, self.tables_dirty = False, True
        self.set_max_error(STOCK_MAX_ERROR)

    # fingerprint of everything the calibration depends on ------------------
    def fingerprint(self):
        fp = {"step_dist": round(self.stepper.get_step_dist(), 9),
              "dir_inverted": bool(self.stepper.get_dir_inverted()[0]),
              "phases": self.phases(),
              "driver": self.driver_name()}
        fields = getattr(self.tmc, "fields", None)
        if fields is not None:
            skip = FP_SKIP.get(fp["driver"], ())
            for f in FP_FIELDS:
                if f in FP_STEALTH_FIELDS or f in skip:
                    continue
                if has_field(self.tmc, f):
                    fp[f] = fields.get_field(f)
            if fp.get("en_pwm_mode"):
                for f in FP_STEALTH_FIELDS:
                    # sg4_angle_offset acts when switching into spreadCycle:
                    # not with stealthChop at every speed (TPWMTHRS 0)
                    if f == "sg4_angle_offset" and not fp.get("tpwmthrs"):
                        continue
                    if has_field(self.tmc, f):
                        fp[f] = fields.get_field(f)
            if (fp.get("vhighfs") or fp.get("vhighchm")) and has_field(
                    self.tmc, "thigh"):
                fp["thigh"] = fields.get_field("thigh")
            # without an enable pin klippy disables the driver with toff=0
            # and keeps the configured value in its command helper
            helper = getattr(self.tmc.get_phase_offset, "__self__", None)
            if fp.get("toff") == 0 and getattr(helper, "toff", None):
                fp["toff"] = helper.toff
            wave = {}
            for f in WAVE_FIELDS:
                if has_field(self.tmc, f):
                    wave[f] = int(fields.get_field(f))
            if wave:
                fp["wavetable"] = wave_label(wave)
        try:
            fp["run_current"] = round(
                float(self.tmc.get_status(None)["run_current"]), 3)
        except (KeyError, TypeError, ValueError):
            pass                 # driver module without run_current status
        return fp

    def driver_notes(self):
        """Driver settings that may weaken the correction and have an
        action (console at startup, run notes, STATUS; cached register
        values, no bus traffic): [text]."""
        if getattr(self.tmc, "fields", None) is None:
            return []
        out = []
        thr = self._stealth_threshold()
        if thr:
            out.append("stealthChop below %g mm/s - the motor error differs "
                       "between stealthChop and spreadCycle, and near that "
                       "speed the driver may switch back and forth. "
                       "Recommended: calibrate and print in one mode "
                       "(spreadCycle: leave stealthchop_threshold unset). %s"
                       % (thr, trouble("advice-stealthchop-below-a-speed")))
        return out

    def _toff_tbl(self):
        """(TBL, the TBL the data sheet needs) if TOFF=1 comes with a
        shorter blank time, else None.  TOFF=1 needs TBL>=2 (2660: >=24
        clocks, TBL>=1)."""
        fields = self.tmc.fields

        def get(f):
            return int(fields.get_field(f)) if has_field(self.tmc, f) \
                else None
        toff, tbl = get("toff"), get("tbl")
        if toff == 0:
            # disabled without an enable pin: the configured value
            helper = getattr(self.tmc.get_phase_offset, "__self__", None)
            toff = getattr(helper, "toff", None) or toff
        need = 1 if self.driver_name() == "tmc2660" else 2
        if toff == 1 and tbl is not None and tbl < need:
            return tbl, need
        return None

    def driver_infos(self):
        """Driver settings worth knowing that need no action, or whose
        effect on the correction is not known (STATUS and klippy.log
        only, not the console): [text]."""
        fields = getattr(self.tmc, "fields", None)
        if fields is None:
            return []
        out = []
        # a console warning up to 0.16.0; its effect is not measured
        pair = self._toff_tbl()
        if pair:
            tbl, need = pair
            out.append("chopper off time TOFF=1 with blank time TBL=%d is "
                       "outside the data sheet's range (TOFF=1 needs "
                       "TBL>=%d); optional: tbl: %d in the motor's "
                       "[autotune_tmc] section (or driver_TBL: %d without "
                       "autotune), then recalibrate. %s" % (
                           tbl, need, need, need, trouble(
                               "info-chopper-off-time-1-with-a-short-blank-"
                               "time")))
        if self.driver_name() in ("tmc2208", "tmc2209") and all(
                has_field(self.tmc, f) and int(fields.get_field(f))
                for f in ("multistep_filt", "dedge")):
            # a console warning up to 0.16.0, where it read as a must-fix
            out.append("nothing to do: multistep_filt with dedge (Klipper's "
                       "default) is a data sheet remark with no known effect "
                       "on the correction; the filter acts above ~%.0f "
                       "mm/s. %s" % (750 * self.period() / 4.0, trouble(
                           "info-step-filter-with-double-edge-stepping")))
        return out

    def _stealth_threshold(self):
        """Speed (mm/s) below which the driver runs stealthChop, from the
        cached registers (what is set now, also by klipper_tmc_autotune or
        SET_TMC_FIELD, not the config), if that switch lies inside the
        printing speeds; else None."""
        fields = getattr(self.tmc, "fields", None)
        if fields is None or not has_field(self.tmc, "tpwmthrs"):
            return None
        stealth = self.stealth_mode()
        if stealth is None:
            return None
        thr = int(fields.get_field("tpwmthrs"))
        if not stealth or thr <= 0:
            return None             # spreadCycle, or stealthChop everywhere
        return self._threshold_speed(thr)

    def stealth_mode(self):
        """stealthChop enabled in the driver (en_pwm_mode, or en_spreadcycle
        off on the TMC22xx), None if the driver has no such bit."""
        fields = getattr(self.tmc, "fields", None)
        if fields is None:
            return None
        if has_field(self.tmc, "en_pwm_mode"):
            return bool(fields.get_field("en_pwm_mode"))
        if has_field(self.tmc, "en_spreadcycle"):
            return not fields.get_field("en_spreadcycle")
        return None

    def stealth_everywhere(self):
        """stealthChop at every speed (stealthChop on, TPWMTHRS 0 or a
        threshold above 10000 mm/s): readings of stealthChop are expected."""
        if not self.stealth_mode() or not has_field(self.tmc, "tpwmthrs"):
            return False
        thr = int(self.tmc.fields.get_field("tpwmthrs"))
        return thr <= 0 or self._threshold_speed(thr, top=True) is True

    def _threshold_speed(self, thr, top=False):
        freq = TMC_FREQ.get(self.driver_name(), 12e6)
        v = freq * self.period() / 1024.0 / thr
        if top:
            return v >= 10000
        # (TPWMTHRS is an integer: the speed comes back slightly off)
        return float(round(v)) if 1.0 <= v < 10000 else None

    def driver_name(self):
        # module name (tmc5160, tmc2209, ...); tmc.name is the stepper name
        # on mainline Klipper
        return type(self.tmc).__module__.split(".")[-1]
