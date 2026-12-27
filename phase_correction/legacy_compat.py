# Compatibility adapter for pre-motion_queuing Klipper forks (such as
# Snapmaker/u1-klipper, forked from Klipper 248d3dbf / July 2024).
#
# Modern Klipper (v0.13.0-283+) / Kalico (v2026.11+) expose syncemitter and
# motion_queuing; older Klipper keeps _stepper_kinematics and _stepqueue
# directly on MCU_stepper and flushes via ToolHead._advance_flush_time().
# This module bridges that gap without modifying Klipper's core files or
# c_helper.so.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import logging
import sys

SDS_CHECK_TIME = 0.001


def is_legacy_firmware(printer, flib):
    """True when the host lacks motion_queuing/syncemitter but has classic
    stepcompress_fill + itersolve_get_commanded_pos."""
    if printer.lookup_object("motion_queuing", None) is not None:
        return False
    return (hasattr(flib, "stepcompress_fill")
            and hasattr(flib, "itersolve_get_commanded_pos")
            and not hasattr(flib, "syncemitter_get_stepper_kinematics"))


def peek_sk(ffi, plib, sk):
    """Read (trapq, commanded_pos, pre_active, post_active) from sk via
    phase_sk_peek (used when c_helper.so lacks itersolve_get_* accessors)."""
    tq = ffi.new("struct trapq **")
    pos = ffi.new("double *")
    pre = ffi.new("double *")
    post = ffi.new("double *")
    plib.phase_sk_peek(sk, tq, pos, pre, post)
    return tq[0], pos[0], pre[0], post[0]


def set_max_velocities(toolhead, max_velocity, max_accel,
                       square_corner_velocity, min_cruise_ratio):
    """Compatibility wrapper for ToolHead.set_max_velocities(max_velocity,
    max_accel, square_corner_velocity, min_cruise_ratio) added after
    Klipper 0.12."""
    if hasattr(toolhead, "set_max_velocities"):
        return toolhead.set_max_velocities(
            max_velocity, max_accel, square_corner_velocity,
            min_cruise_ratio)
    if max_velocity is not None:
        toolhead.max_velocity = max_velocity
    if max_accel is not None:
        toolhead.max_accel = max_accel
    if square_corner_velocity is not None:
        toolhead.square_corner_velocity = square_corner_velocity
    if min_cruise_ratio is not None:
        if hasattr(toolhead, "requested_accel_to_decel"):
            # Pre-min_cruise_ratio Klipper (e.g. Creality 09faed31):
            # orig_limits[1] is saved max_accel_to_decel (> 1 mm/s^2), whereas
            # calibration passes min_cruise_ratio in [0, 1].
            if min_cruise_ratio > 1.0:
                toolhead.requested_accel_to_decel = min_cruise_ratio
            else:
                toolhead.requested_accel_to_decel = (
                    toolhead.max_accel * (1.0 - min_cruise_ratio))
        elif hasattr(toolhead, "min_cruise_ratio"):
            toolhead.min_cruise_ratio = min_cruise_ratio
    toolhead._calc_junction_deviation()
    return (toolhead.max_velocity, toolhead.max_accel,
            toolhead.square_corner_velocity,
            getattr(toolhead, "min_cruise_ratio",
                    getattr(toolhead, "requested_accel_to_decel", None)))


def lookup_command_tag(mcu, msgformat):
    """Return the wire command tag across Klipper v0.11 (lookup_command_tag)
    and v0.12+ (lookup_command().get_command_tag())."""
    if hasattr(mcu, "lookup_command_tag"):
        return mcu.lookup_command_tag(msgformat)
    return mcu.lookup_command(msgformat).get_command_tag()


def unwrap_accel_chip(printer, chip_name):
    """Resolve Snapmaker's sensor_accelerometer_identify wrapper to the
    underlying accelerometer object (e.g. 'lis2dw e0_lis2dw')."""
    if not chip_name:
        return chip_name
    obj = printer.lookup_object(chip_name, None)
    ident = getattr(obj, "sensor_identified_name", None)
    return ident if ident else chip_name


class LegacyStepperBridge:
    """Emulates syncemitter's private sk slot on a classic MCU_stepper.

    Python code (homing, input_shaper, FORCE_MOVE, set_position) continues to
    see stepper._stepper_kinematics untouched; only generate_steps() routes
    through _sk_override when attached.  Replacing _stepper_kinematics via
    set_stepper_kinematics() evicts _sk_override, matching syncemitter."""

    def __init__(self, stepper, toolhead):
        self.stepper = stepper
        self._sk_override = None
        if not hasattr(stepper, "get_stepper_kinematics"):
            # Klipper v0.11 (e.g. Creality 09faed31) keeps _stepper_kinematics
            # without a getter method.
            stepper.get_stepper_kinematics = lambda: stepper._stepper_kinematics
        stepper_mod = sys.modules.get(type(stepper).__module__)
        stepper_err = getattr(stepper_mod, "error", RuntimeError)

        orig_set_sk = stepper.set_stepper_kinematics

        def wrapped_set_sk(sk):
            self._sk_override = None
            return orig_set_sk(sk)

        stepper.set_stepper_kinematics = wrapped_set_sk

        orig_gen = stepper.generate_steps

        def wrapped_gen(flush_time):
            if stepper._active_callbacks:
                ret = stepper._itersolve_check_active(
                    stepper._stepper_kinematics, flush_time)
                if ret:
                    cbs = stepper._active_callbacks
                    stepper._active_callbacks = []
                    for cb in cbs:
                        cb(ret)
            sk = (self._sk_override if self._sk_override is not None
                  else stepper._stepper_kinematics)
            ret = stepper._itersolve_generate_steps(sk, flush_time)
            if ret:
                raise stepper_err("Internal error in stepcompress")

        stepper.generate_steps = wrapped_gen
        # ToolHead.step_generators captured the bound orig_gen during
        # kinematics.__init__(); replace it in-place.
        replaced = False
        for i, sg in enumerate(toolhead.step_generators):
            if sg == orig_gen or (
                    getattr(sg, "__self__", None) is stepper
                    and getattr(sg, "__name__", None) == "generate_steps"):
                toolhead.step_generators[i] = wrapped_gen
                replaced = True
        if not replaced:
            logging.warning(
                "phase_correction: legacy bridge did not find %s in "
                "toolhead.step_generators", stepper.get_name())

    def get_sk(self):
        return (self._sk_override if self._sk_override is not None
                else self.stepper.get_stepper_kinematics())

    def set_sk(self, sk):
        if sk == self.stepper.get_stepper_kinematics():
            self._sk_override = None
        else:
            self._sk_override = sk

    def get_stepcompress(self):
        return self.stepper._stepqueue


class LegacyMotionQueuingShim:
    """Emulates motion_queuing's flush callback and scan-window hook on a
    classic ToolHead (pre-motion_queuing Klipper)."""

    def __init__(self, toolhead, plib, steppers_getter):
        self.toolhead = toolhead
        self.plib = plib
        self._steppers_getter = steppers_getter
        self._flush_cbs = []
        self._in_advance = False

        if hasattr(toolhead, "_advance_flush_time"):
            orig_advance = toolhead._advance_flush_time

            def wrapped_advance(flush_time):
                if not self._in_advance:
                    self._in_advance = True
                    try:
                        for cb in self._flush_cbs:
                            cb(flush_time, flush_time)
                    finally:
                        self._in_advance = False
                return orig_advance(flush_time)

            toolhead._advance_flush_time = wrapped_advance
        elif hasattr(toolhead, "_update_move_time"):
            # Pre-0.11.0-169 Klipper (e.g. Creality K1 / Ender 3 V3 KE 09faed31)
            orig_update = toolhead._update_move_time

            def wrapped_update(next_print_time):
                if not self._in_advance:
                    self._in_advance = True
                    try:
                        ft = max(toolhead.last_kin_flush_time,
                                 next_print_time - toolhead.kin_flush_delay)
                        for cb in self._flush_cbs:
                            cb(ft, ft)
                    finally:
                        self._in_advance = False
                return orig_update(next_print_time)

            toolhead._update_move_time = wrapped_update
        else:
            raise RuntimeError(
                "phase_correction: ToolHead lacks both _advance_flush_time "
                "and _update_move_time")

        orig_note = toolhead.note_step_generation_scan_time

        def wrapped_note(delay, old_delay=0.0):
            orig_note(delay, old_delay)
            self.check_step_generation_scan_windows()

        toolhead.note_step_generation_scan_time = wrapped_note

    def register_flush_callback(self, cb, can_add_trapq=False):
        self._flush_cbs.append(cb)

    def check_step_generation_scan_windows(self):
        # Update kin_flush_delay without calling flush_step_generation()
        # (this may be invoked from inside _advance_flush_time).
        th = self.toolhead
        base = max(list(th.kin_flush_times) + [SDS_CHECK_TIME])
        attached = any(st.attached for st in self._steppers_getter().values())
        extra = self.plib.phase_sk_lookback() if attached else 0.0
        th.kin_flush_delay = base + extra
