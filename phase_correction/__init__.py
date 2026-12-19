# Step-timing phase correction for Kalico/Klipper (plugin, inspired by
# Prusa's phase stepping)
#
# Each configured motor's electrical angle theta is shifted by
#   shift(theta, v) = sum_h mag_h,dir(v) * sin(h*theta + pha_h,dir(v))  [rad]
# realised as a motor position shift of shift/k mm (k = 2*pi / electrical
# period) applied after kinematics and input shaping (STEP timing
# modulation).  theta runs with motor position in the direction set by
# dir_inverted, which is part of the calibration fingerprint.  Tables are
# per stepper / direction / harmonic, polar, linear in motor speed |v|
# (mm/s), holding end values.
#
# Stock Kalico/Klipper is not modified: a wrapper stepper_kinematics is installed
# only in the C syncemitter and reconciled in a motion_queuing flush callback
# that runs before every step generation.  The electrical angle comes from
# the firmware's own TMC phase tracking (tmc.get_phase_offset()).
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import importlib
import importlib.util
import json
import logging
import os
import time

from . import (accel, core, groups, legacy_compat, linkguard, models, plots,
               profiles, prompt, settings, speeds, tables)
from .actuators import capabilities
from .plain import plain
from .webhook import safe_webhook
from .profiles import MAX_TOTAL_MAG, NSPD, TRIM_MAX, TRIM_MIN, ProfileError
from .stepper import (MAXH, STOCK_MAX_ERROR, TMC_DRIVERS, CorrectedStepper,
                      merge_motor_notes)
from .links import trouble

VERSION = "0.16.1"


# a profile that does not match the drivers at startup is checked again
# for this long (startup macros that set driver fields)
AUTO_SETTLE_S = 20.0
AUTO_SAY_S = 60.0       # a print without its correction: say so after this
WATCH_S = 5.0           # driver setup check while standing still


class PhaseCorrection:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.names = [n.strip() for n in
                      config.get("steppers", "stepper_x, stepper_y").split(",")
                      if n.strip()]
        if not self.names or len(set(self.names)) != len(self.names):
            raise config.error("phase_correction: steppers must be a list of "
                               "distinct stepper names")
        try:
            self.groups_setting = groups.parse(config.get("groups", "auto"))
        except groups.GroupError as e:
            raise config.error("phase_correction: %s" % e)
        # motor groups (groups.py), found at connect: [[members]] covering
        # every configured stepper, leader first
        self.groups = [[n] for n in self.names]
        self.group_partners = {}      # leader -> unconfigured partners
        self.group_notes = []
        self.kin_rows = {}
        try:
            self.harmonics = [int(h) for h in
                              config.get("harmonics", "1, 2, 4").split(",")
                              if h.strip()]
        except ValueError:
            raise config.error("phase_correction: harmonics must be integers")
        if not 1 <= len(self.harmonics) <= MAXH or any(
                h < 1 or h > 16 for h in self.harmonics) or \
                len(set(self.harmonics)) != len(self.harmonics):
            raise config.error("phase_correction: harmonics: up to %d distinct "
                               "values 1..16" % MAXH)
        # per motor, e.g. harmonics_stepper_y: 1, 2 (issue #35: H4 helps
        # one motor and not the other).  A selection from `harmonics` (the
        # C helper's slots and the tables are set up from that list); for
        # a motor group it is given for the leader and holds for the whole
        # group (checked at connect, when the groups are known)
        self.harmonics_cfg = self._motor_harmonics_cfg(config)
        # stepper -> its harmonics, in the order of `harmonics`; changed
        # in place (the table store reads it)
        self.motor_harmonics = {
            n: list(self.harmonics_cfg.get(n, self.harmonics))
            for n in self.names}
        self.speed_min = config.getfloat("speed_min", None, minval=0.0)
        self.speed_full = config.getfloat("speed_full", None, minval=0.0)
        self.fade_start = config.getfloat("fade_start", None, minval=0.0)
        self.fade_end = config.getfloat("fade_end", None, minval=0.0)
        self.blend_band = config.getfloat("blend_band", None, minval=0.0)
        if self.speed_min is not None and self.speed_full is not None and \
                self.speed_full <= self.speed_min:
            raise config.error("phase_correction: speed_full must be above "
                               "speed_min")
        if (self.fade_start is None) != (self.fade_end is None):
            raise config.error("phase_correction: set both fade_start and "
                               "fade_end (or neither)")
        if self.fade_start is not None and not (
                self.fade_end > self.fade_start
                or self.fade_start == self.fade_end == 0.0):
            raise config.error("phase_correction: fade_end must be above "
                               "fade_start (both 0 disables the fade-out)")
        self.compression_error = config.getfloat(
            "compression_error", 0.000002, minval=0.0000005,
            maxval=STOCK_MAX_ERROR)
        # the link guard raises the tolerance up to this when an MCU's link
        # cannot carry the corrected step stream (linkguard.py)
        self.max_compression_error = STOCK_MAX_ERROR
        try:
            self.link_budget = linkguard.parse_budget(
                config.get("link_budget", "auto"))
        except ValueError as e:
            raise config.error("phase_correction: %s" % e)
        self.link_guard_on = config.getboolean("link_guard", True)
        self.guard = None
        self.guard_failed = None
        self._measuring = False       # inside _measure (link guard holds)
        self.auto_enable = config.getboolean("auto_enable", True)
        # default next to printer.cfg, so multiple instances stay separate
        cfg_dir = os.path.dirname(os.path.abspath(os.path.expanduser(
            self.printer.get_start_args().get(
                "config_file", "~/printer_data/config/printer.cfg"))))
        self.results_dir = os.path.expanduser(config.get(
            "results_dir", os.path.join(cfg_dir, "phase_correction")))
        self.profile_path = os.path.expanduser(config.get(
            "profile", os.path.join(self.results_dir, "profile.json")))
        # (root, relative dir) of results_dir for Moonraker's file API, for
        # the panels; (None, None) outside the config directory
        rel = os.path.relpath(os.path.realpath(self.results_dir),
                              os.path.realpath(cfg_dir))
        self.results_root = (None, None) if rel.startswith("..") \
            else ("config", rel)
        self.debug = config.getboolean("debug", False)
        # pop-up with the result after a calibration / verification
        # (action:prompt: Mainsail, Fluidd, KlipperScreen)
        self.end_prompt = config.getboolean("end_prompt", True)
        self.prompt_lines = []        # short result lines for that pop-up

        def floats(name, count=None):
            v = config.get(name, None)
            if v is None:
                return None
            try:
                vals = [float(x) for x in v.split(",") if x.strip()]
            except ValueError:
                raise config.error("phase_correction: %s must be numbers"
                                   % name)
            if count is not None and len(vals) != count:
                raise config.error("phase_correction: %s needs %d values"
                                   % (name, count))
            return vals
        def speed_list(name):
            v = floats(name)
            if v is None:
                return None
            try:
                return settings.validate(name, v)
            except settings.SettingsError as e:
                raise config.error("phase_correction: %s" % e)
        # measurement settings: (printer.cfg value or default, set in
        # printer.cfg); the web panel can override them (settings.py)
        self.cfg_base = {}

        def base(key, value):
            self.cfg_base[key] = (value, config.get(key, None) is not None)
        base("calibration_speeds", speed_list("calibration_speeds"))
        base("verify_speeds", speed_list("verify_speeds"))
        base("calibration_center", floats("calibration_center", 2))
        base("calibration_z_height",
             config.getfloat("calibration_z_height", None))
        base("calibration_max_speed",
             config.getfloat("calibration_max_speed", 250.0, above=10.0))
        base("calibration_accel",
             config.getfloat("calibration_accel", 4000.0, above=0.0))
        base("calibration_travel_speed",
             config.getfloat("calibration_travel_speed", 150.0, above=0.0))
        base("calibration_margin",
             config.getfloat("calibration_margin", 10.0, minval=0.0))
        base("calibration_model",
             config.getchoice("calibration_model",
                              {m: m for m in models.MODELS}, "table"))
        base("accel_chip", config.get("accel_chip", None))
        # per motor, e.g. accel_chip_stepper_y: adxl345 bed (bed slinger)
        # ("stepper a0" of generic_cartesian: accel_chip_stepper_a0)
        motor_chips = {}
        for n in self.names:
            for key in ("accel_chip_" + n.replace(" ", "_"),
                        "accel_chip_" + n):
                if config.get(key, None):
                    motor_chips[n] = config.get(key)
                    break
        self.cfg_base["motor_accel_chips"] = (motor_chips, bool(motor_chips))
        # keep every stroke's accelerometer data (raw-*.npz) by default
        base("keep_raw", config.getboolean("keep_raw", False))
        # driver advice at startup in the console (always in klippy.log)
        base("startup_notes", config.getboolean("startup_notes", True))
        base("live_speed", config.getfloat("live_speed", 40.0, above=0.0))
        base("live_strokes",
             config.getint("live_strokes", 24, minval=2, maxval=400))
        # PHASE_CORRECTION_VIBRATION_TEST / the panel's Vibration test
        base("vibration_test",
             config.getchoice("vibration_test",
                              {t: t for t in settings.VIBRATION_TOOLS},
                              "auto"))
        # colours of the report PNGs (light or dark page)
        base("plot_theme",
             config.getchoice("plot_theme",
                              {t: t for t in settings.PLOT_THEMES}, "light"))
        self.settings_path = os.path.join(self.results_dir, settings.FILE)
        self.overrides, self.settings_problem = settings.load(
            self.settings_path)
        if self.settings_problem:
            logging.warning("phase_correction: %s", self.settings_problem)
        self._speed_status = None     # see speed_status()
        self._alone = {}              # group leader -> turns alone (ready)
        self._split_status = None     # see calibrate_status()
        self._accel_chips = []        # filled at connect
        self._motor_axes = {}         # stepper -> "x" / "y" / "xy" (ready)
        self.apply_settings()
        self.kinematics_name = config.getsection("printer").get(
            "kinematics", None, note_valid=False)
        self.enabled = False          # user state
        self.user_choice = None       # last ENABLE/DISABLE (auto-enable
                                      # never overrides it)
        self.forced = False           # ENABLE FORCE=1: ignore fingerprints
        self._watching = False
        self._failed_cache = {}       # report path -> (mtime, per motor)
        self._auto_done = False       # auto-enable: decided
        self._auto_print_t = None     # ... a print runs without it since
        self._auto_why = None         # ... what speaks against it (text)
        self.broken = None            # set when the plugin must stay off
        self.calibrating = None       # leader of the group calibrated
        self.step_history = "last-edge"   # core.history_convention()
        self.calibrating_members = set()   # its members (probes attached)
        self.toolhead = None
        self.steppers = {}
        # the live tables and their provenance (tables.py)
        self.store = tables.TableStore(self.names, self.harmonics,
                                       self.printer.command_error,
                                       self.motor_harmonics)
        self.store.push = self._push
        self.profile = None           # last loaded/saved profile dict
        self.profile_error = None     # why the profile could not be loaded
        self.profile_problems = {}    # name -> list of fingerprint diffs
        self.driver_diffs = {}        # name -> the driver part of it
        self.profile_notes = {}       # name -> [text]: worth a look, still on
        # live progress for Moonraker clients (web panel); replaced, never
        # mutated, so that klippy's status diffing sees every change
        self.progress = None
        self.recent = []
        self.last_report = None
        self.live = None              # PHASE_CORRECTION_LIVE result
        # stop request (API phase_correction/stop): the running measurement
        # ends before its next point
        self.stop_request = False
        self.last_run = None          # outcome of the last measurement
        # a comparison that runs beside the G-code queue (WOBBLESCOPE)
        self.background = None
        # motors whose microstep table was rewritten and that have not
        # moved a whole electrical period since (the driver reloads its
        # table at MSCNT 0): the next measured stroke moves them first
        self.lut_unseeded = set()
        self.run_warnings = []        # notes of the running measurement
        self._ids = {}                # stepper -> tables_id (cache)
        # stepper -> id of the loaded profile's tables with the harmonics
        # the config leaves out (status tables_id_profile); valid while the
        # stepper's tables are still the ones loaded (_profile_base: their
        # tables_id then) - a verification swaps tables and puts them back
        self._profile_ids = {}
        self._profile_base = {}
        # stepper -> (harmonics, entry) of the profile it was loaded from:
        # the source of the left-out tables a SAVE keeps
        self._profile_src = {}
        # stepper -> harmonics the profile has a table for that the
        # motor's own list leaves out (harmonics_<stepper>): not loaded
        self._profile_unused = {}
        # stepper -> (calibrated, source) its tables had when the profile
        # was loaded / saved: tables of another calibration are not "the
        # loaded ones", however equal their points are
        self._profile_key = {}
        self.has_numpy = importlib.util.find_spec("numpy") is not None
        self.caps = {}                # stepper -> {capability: bool}
        self.printer.register_event_handler("klippy:connect", self._connect)
        self.printer.register_event_handler("klippy:ready", self._ready)
        self.printer.register_event_handler("stepper:sync_mcu_position",
                                            self._sync_mcu_position)
        self.homing_moves = 0
        # a whole rail homing (home_rails_begin..end): the retract between
        # the homing moves is an ordinary move, on Kalico still at the
        # homing current - not what the correction was calibrated for
        self.homing_rails = False
        for ev, cb in (("homing:home_rails_begin", self._home_rails_begin),
                       ("homing:homing_move_begin", self._homing_move_begin),
                       ("homing:homing_move_end", self._homing_move_end),
                       ("homing:home_rails_end", self._home_rails_end),
                       ("inductance_coil:probe_start", self._homing_move_begin),
                       ("inductance_coil:probe_end", self._homing_move_end),
                       ("gcode:command_error", self._homing_reset)):
            self.printer.register_event_handler(ev, cb)
        for ev in ("klippy:shutdown", "klippy:disconnect"):
            self.printer.register_event_handler(
                ev, lambda ev=ev: self._abort_background(ev))
        gcode = self.printer.lookup_object("gcode")
        cmds = ["STATUS", "ENABLE", "DISABLE", "CALIBRATE", "VERIFY", "LOAD",
                "SAVE", "CLEAR", "REFIT", "CALIBRATE_LUT", "LIVE", "RESTORE",
                "SHAKETUNE", "WOBBLESCOPE", "VIBRATION_TEST", "STOP", "PLOT",
                "PROMPT", "GUIDE", "TRIM"]
        if self.debug:
            # tests and research: change the live state without calibration
            cmds += ["SET", "TABLE", "REF", "DIRECT_TEST"]
        for cmd in cmds:
            gcode.register_command("PHASE_CORRECTION_" + cmd,
                                   getattr(self, "cmd_" + cmd),
                                   desc=getattr(self, "cmd_%s_help" % cmd))
        # the G-code queue is busy while a measurement runs: its stop
        # request comes over the API (Moonraker: POST
        # /printer/phase_correction/stop; live_stop is the 0.10 name)
        webhooks = self.printer.lookup_object("webhooks")

        def endpoint(path, handler):
            webhooks.register_endpoint(path, safe_webhook(self.printer,
                                                          handler))
        endpoint("phase_correction/stop", self._handle_stop)
        endpoint("phase_correction/live_stop", self._handle_stop)
        # the web panel's Settings tab (Moonraker: POST
        # /printer/phase_correction/settings {"set": {...}, "reset": [...]})
        endpoint("phase_correction/settings", self._handle_settings)
        # the panel's Vibration test dialog: which tools work, run times
        endpoint("phase_correction/vibration_test",
                 self._handle_vibration_test)
        gcode.register_command("PHASE_CORRECTION_SETTINGS",
                               self.cmd_SETTINGS,
                               desc=self.cmd_SETTINGS_help)

    # harmonics per motor ---------------------------------------------------
    def _motor_harmonics_cfg(self, config):
        """{stepper: [harmonics]} of the harmonics_<stepper> options (a
        stepper without one is not in it)."""
        out, known = {}, set()
        for n in self.names:
            keys = ("harmonics_" + n.replace(" ", "_"), "harmonics_" + n)
            # the config parser lists option names in lower case
            known.update(k.lower() for k in keys)
            for key in keys:
                v = config.get(key, None)
                if v is None:
                    continue
                try:
                    hs = [int(h) for h in v.split(",") if h.strip()]
                except ValueError:
                    raise config.error("phase_correction: %s must be "
                                       "integers" % key)
                if not hs or len(set(hs)) != len(hs):
                    raise config.error(
                        "phase_correction: %s: a list of distinct harmonics "
                        "(leave the option out for all of them)" % key)
                bad = [h for h in hs if h not in self.harmonics]
                if bad:
                    raise config.error(
                        "phase_correction: %s: %s %s not in harmonics (%s) "
                        "- a motor's list selects from it, add %s there"
                        % (key, ", ".join("H%d" % h for h in bad),
                           "are" if len(bad) > 1 else "is",
                           ", ".join("%d" % h for h in self.harmonics),
                           "them" if len(bad) > 1 else "it"))
                out[n] = [h for h in self.harmonics if h in hs]
                break
        # an option for a stepper that is not corrected: say so (Klipper
        # itself would only call the option invalid)
        prefixed = getattr(config, "get_prefix_options", None)
        for key in (prefixed("harmonics_") if prefixed else ()):
            if key.lower() not in known:
                raise config.error(
                    "phase_correction: %s: no stepper %s in steppers (%s)"
                    % (key, key[len("harmonics_"):], ", ".join(self.names)))
        return out

    def _group_harmonics(self):
        """After the motor groups are known: a group has one list, its
        leader's (the motors of a group get one calibration)."""
        for g in self.groups:
            for mb in g[1:]:
                if mb in self.harmonics_cfg:
                    raise self.printer.config_error(
                        "phase_correction: harmonics_%s: %s turns together "
                        "with %s and is calibrated with it - one list for "
                        "the group, set harmonics_%s instead"
                        % (mb.replace(" ", "_"), mb, g[0],
                           g[0].replace(" ", "_")))
            for mb in g:
                self.motor_harmonics[mb] = list(self.motor_harmonics[g[0]])

    def harmonics_of(self, name):
        """The harmonics corrected on this stepper (harmonics, or its
        group's harmonics_<leader>)."""
        return list(self.motor_harmonics.get(name, self.harmonics))

    def harmonics_text(self, name):
        return ", ".join("H%d" % h for h in self.harmonics_of(name))

    # measurement settings (printer.cfg + web panel overrides) -------------
    def apply_settings(self):
        v, self.settings_sources = settings.merge(self.cfg_base,
                                                  self.overrides)
        self.settings_values = v
        # read once by each measurement when it starts (measure.Runner)
        self.cal_cfg = {
            "speeds": v["calibration_speeds"],
            "verify_speeds": v["verify_speeds"],
            "center": v["calibration_center"],
            "z_height": v["calibration_z_height"],
            "max_speed": v["calibration_max_speed"],
            "accel": v["calibration_accel"],
            "travel_speed": v["calibration_travel_speed"],
            "margin": v["calibration_margin"],
            "model": v["calibration_model"],
        }
        self.accel_chip = v["accel_chip"]
        self.motor_accel_chips = v["motor_accel_chips"]
        self.keep_raw = v["keep_raw"]
        self.startup_notes = v["startup_notes"]
        self.live_speed = v["live_speed"]
        self.live_strokes = v["live_strokes"]
        self.vibration_test = v["vibration_test"]
        plots.THEME = v["plot_theme"]
        self._speed_status = None

    def change_settings(self, values=None, reset=()):
        """Set ({key: value}, None = automatic) and/or reset (keys, or
        True for all) panel overrides; validated as a whole, then saved.
        -> list of changed keys."""
        if self.progress is not None or self.calibrating is not None \
                or self.background is not None:
            raise settings.SettingsError(
                "not while a measurement is running")
        new = dict(self.overrides)
        if reset is True:
            new = {}
        else:
            for key in reset:
                if not isinstance(key, str) or key not in settings.SCHEMA:
                    raise settings.SettingsError("unknown setting %.64r"
                                                 % (key,))
                new.pop(key, None)
        if not isinstance(values or {}, dict):
            raise settings.SettingsError("set: {setting: value} expected")
        for key, value in (values or {}).items():
            new[key] = settings.validate(key, value)
            if key == "motor_accel_chips":
                bad = sorted(set(new[key]) - set(self.names))
                if bad:
                    raise settings.SettingsError(
                        "motor_accel_chips: no phase corrected stepper %s"
                        % ", ".join(bad))
        # a value equal to printer.cfg / the default is no override
        for key in list(new):
            if new[key] == self.cfg_base[key][0]:
                del new[key]
        changed = sorted(k for k in set(new) | set(self.overrides)
                         if new.get(k, KeyError) !=
                         self.overrides.get(k, KeyError))
        if changed:
            try:
                settings.save(self.settings_path, new)
            except OSError as e:
                raise settings.SettingsError("cannot write %s (%s)"
                                             % (self.settings_path, e))
            self.overrides = new
            self.settings_problem = None
            self.apply_settings()
            if "plot_theme" in changed:
                # the recent PNGs in the new colours (background; without
                # matplotlib nothing to redraw)
                try:
                    plots.plot_reports(self.results_dir, [
                        os.path.basename(p) for p in
                        plots.recent(self.results_dir)])
                except ValueError as e:
                    logging.info("phase_correction: no redraw: %s", e)
        return changed

    def settings_status(self):
        return {"values": self.settings_values,
                "sources": self.settings_sources,
                "config": {k: v for k, (v, _) in self.cfg_base.items()},
                "file": self.settings_path,
                "problem": self.settings_problem,
                "accel_chips": self._accel_chips}

    def _find_accel_chips(self):
        return sorted(name for name, _ in self.printer.lookup_objects()
                      if accel.is_chip(name))

    def accel_for(self, name, axis, first=()):
        """(chip, source) that measures this motor; first: command
        parameters [(value, source)] that come before the settings."""
        src = lambda k: "printer.cfg" \
            if self.settings_sources.get(k) == "printer.cfg" else "panel"
        rt = self.printer.lookup_object("resonance_tester", None)
        rt_names = [(a, legacy_compat.unwrap_accel_chip(self.printer, c))
                    for a, c in (getattr(rt, "accel_chip_names", []) or [])]
        return accel.pick(name, axis, list(first) + [
            (self.motor_accel_chips.get(name), "accel_chip_%s (%s)"
             % (name, src("motor_accel_chips"))),
            (self.accel_chip, "accel_chip (%s)" % src("accel_chip"))],
            rt_names,
            self._accel_chips)

    def accel_status(self):
        """{stepper: {"chip", "source"}}: what a measurement would use now
        (axis from the kinematics; without numpy a guess)."""
        out = {}
        for n in self.names:
            if not self.is_leader(n):
                continue        # a group is measured with its leader's chip
            axis = self._motor_axes.get(n) or ("xy" if "corexy" in str(
                self.kinematics_name) else n[-1:] if n[-1:] in "xy" else "x")
            chip, source = self.accel_for(n, axis)
            out[n] = {"chip": chip, "source": source,
                      "found": chip in self._accel_chips}
        return out

    # setup -----------------------------------------------------------------
    def _fw_version(self):
        try:
            return self.printer.get_start_args().get(
                "software_version") or "version unknown"
        except Exception:
            return "version unknown"

    def _connect(self):
        self.toolhead = self.printer.lookup_object("toolhead")
        # the reports' directory from the first start, so a panel finds it
        # (empty) before the first measurement instead of an error
        try:
            os.makedirs(self.results_dir, exist_ok=True)
        except OSError:
            logging.exception("phase_correction: %s", self.results_dir)
        self._accel_chips = self._find_accel_chips()
        self._motor_axes = {}         # filled at ready (kinematics)
        kin = {s.get_name(): s
               for s in self.toolhead.get_kinematics().get_steppers()}
        # firmware compatibility first, before any stepper is wrapped
        ffi, flib, plib = core.get_ffi()
        self.legacy_mode = legacy_compat.is_legacy_firmware(self.printer, flib)
        if self.legacy_mode:
            logging.info("phase_correction: using legacy Klipper host hook "
                         "(no motion_queuing; %s)", self._fw_version())
        else:
            for fn in ("syncemitter_get_stepper_kinematics",
                       "syncemitter_set_stepper_kinematics",
                       "syncemitter_get_stepcompress", "stepcompress_fill"):
                if not hasattr(flib, fn):
                    raise self.printer.config_error(
                        "phase_correction: this Klipper/Kalico is too old (%s; "
                        "no %s). Needs Klipper v0.14+ (master since v0.13.0-283) "
                        "or Kalico v2026.11+ (main, or bleeding-edge-v2 updated "
                        "since October 2026): update "
                        "it in the update manager (it restarts Klipper; after a "
                        "git pull: sudo systemctl restart klipper). See "
                        "docs/troubleshooting.md." % (self._fw_version(), fn))
            if self.printer.lookup_object("motion_queuing", None) is None:
                raise self.printer.config_error(
                    "phase_correction: unsupported firmware (no motion_queuing)")
        self.step_history = core.history_convention(flib)
        for n in self.names:
            if n not in kin:
                raise self.printer.config_error(
                    "phase_correction: unknown stepper %s" % n)
            if not self.legacy_mode and not hasattr(kin[n], "_syncemitter"):
                raise self.printer.config_error(
                    "phase_correction: unsupported firmware (stepper %s has "
                    "no step generator hook; %s) - needs Kalico v2026.11+ "
                    "or Klipper v0.14+ (master since v0.13.0-283)"
                    % (n, self._fw_version()))
            tmc = None
            for drv in TMC_DRIVERS:
                tmc = self.printer.lookup_object("%s %s" % (drv, n), None)
                if tmc is not None:
                    break
            if tmc is None:   # any other driver module with phase tracking
                for oname, obj in self.printer.lookup_objects():
                    if oname.endswith(" " + n) and hasattr(
                            obj, "get_phase_offset"):
                        tmc = obj
                        break
            if tmc is None or not hasattr(tmc, "get_phase_offset") or \
                    not hasattr(tmc, "mcu_tmc"):
                raise self.printer.config_error(
                    "phase_correction: %s needs a Trinamic driver with "
                    "register access (SPI or UART), see docs/hardware.md"
                    % n)
            self.steppers[n] = CorrectedStepper(self, n, kin[n], tmc)
        lim = ffi.new("int[2]")
        plib.phase_sk_limits(lim, lim + 1)
        if (lim[0], lim[1]) != (MAXH, NSPD):
            raise self.printer.config_error(
                "phase_correction: C helper limits %d/%d differ from the "
                "Python side %d/%d (stale build?)"
                % (lim[0], lim[1], MAXH, NSPD))
        for n, st in self.steppers.items():
            vmin, vfull = st.speed_params()[:2]
            if vfull <= vmin:
                raise self.printer.config_error(
                    "phase_correction: %s: speed_full (%.2f) must be above "
                    "speed_min (%.2f)" % (n, vfull, vmin))
        if self.legacy_mode:
            self.mq = legacy_compat.LegacyMotionQueuingShim(
                self.toolhead, plib, lambda: self.steppers)
        else:
            self.mq = self.printer.lookup_object("motion_queuing")
        self.mq.register_flush_callback(self._reconcile, can_add_trapq=True)
        # SET_INPUT_SHAPER recomputes scan windows from the syncemitter sk
        orig_check = self.mq.check_step_generation_scan_windows

        def check_windows():
            for st in self.steppers.values():
                st.presync_only()
            orig_check()
        self._orig_check_windows = orig_check
        self.mq.check_step_generation_scan_windows = check_windows
        self._find_groups()
        self._group_harmonics()
        if self.link_guard_on:
            try:
                self.guard = linkguard.LinkGuard(self, self.link_budget)
                self.guard.setup()
            except Exception:
                # the guard must never stop klippy from starting
                logging.exception("phase_correction: link guard setup")
                self.guard = None
                self.guard_failed = "setup error (klippy.log)"
            for name, g in (self.guard.guards.items() if self.guard
                            else ()):
                logging.info("phase_correction: link guard on '%s' (%s, "
                             "MCU %s): budget %s, tolerance %.1f..%.1f us",
                             name, g.kind, ", ".join(g.mcus),
                             "%.1f KB/s" % (g.budget / 1000.0) if g.budget
                             else "none (backlog only)" if g.use_backlog
                             else "none (file output)",
                             g.base * 1e6, g.max * 1e6)
        # a bad or missing profile must never stop klippy from starting
        try:
            self._load_profile(missing_ok=True)
        except ProfileError as e:
            self.profile_error = str(e)
            logging.error("phase_correction: profile not loaded: %s", e)

    def _find_groups(self):
        """Motor groups among the configured steppers (groups.py)."""
        kin = self.toolhead.get_kinematics()
        try:
            st = self.toolhead.get_status(self.reactor.monotonic())
            lo, hi = st["axis_minimum"], st["axis_maximum"]
            center = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        except Exception:
            center = [100.0, 100.0, 10.0]
        try:
            rows = groups.kin_rows(kin.get_steppers(), center)
        except Exception:
            # an unknown kinematics must not stop klippy: no groups
            logging.exception("phase_correction: motor group detection")
            if isinstance(self.groups_setting, list):
                raise self.printer.config_error(
                    "phase_correction: groups: cannot check the listed "
                    "groups against the kinematics (see klippy.log); use "
                    "groups: auto or none")
            rows = {}
        try:
            found, partners = groups.resolve(
                self.names, self.groups_setting if rows else "none", rows)
        except groups.GroupError as e:
            raise self.printer.config_error("phase_correction: %s" % e)
        out, notes = [], []
        for g in found:
            periods = set(round(self.steppers[m].period(), 9) for m in g)
            if len(periods) > 1:
                notes.append("%s turn together but have different "
                             "electrical periods - calibrated one by one "
                             "(see docs/hardware.md, AWD)" % groups.label(g))
                out += [[m] for m in g]
            else:
                out.append(g)
        for leader, rest in partners.items():
            many = len(rest) > 1
            notes.append("%s move%s with %s but %s not in steppers: only "
                         "%s gets corrected pulses. Fine if %s drive%s no "
                         "motor; on an AWD belt list %s too (else %s "
                         "compensates the whole belt alone)" % (
                             ", ".join(rest), "" if many else "s", leader,
                             "are" if many else "is", leader,
                             "they" if many else "it", "" if many else "s",
                             "them" if many else "it", leader))
        self.groups, self.group_partners, self.group_notes = out, partners, \
            notes
        self.kin_rows = rows          # motor mm per toolhead mm (groups.py)
        for g in out:
            if len(g) > 1:
                logging.info("phase_correction: motor group %s",
                             groups.label(g))
        for note in notes:
            logging.info("phase_correction: %s", note)

    def group_of(self, name):
        return next(g for g in self.groups if name in g)

    def is_leader(self, name):
        return self.group_of(name)[0] == name

    def group_frames(self):
        """{member: (frame, rel)} of every non-leader member: how it applies
        its leader's table (groups.py)."""
        out = {}
        for g in self.groups:
            ls = self.steppers[g[0]].dir_sign()
            for m in g[1:]:
                ms = self.steppers[m].dir_sign()
                out[m] = (groups.frame_of(ls, ms), 1 if ls == ms else -1)
        return out

    def group_offsets(self):
        """{member: {"leader", "rel", "offset"}} of every group member
        after its leader, now (offset None without a valid angle): the
        angle between the motors of a group, for the reports (whether it
        moved between sessions, a homing or a motor sync)."""
        out = {}
        frames = self.group_frames()
        for g in self.groups:
            for mb in g[1:]:
                rel = frames[mb][1]
                off = self.group_offset(g[0], mb, rel)
                out[mb] = {"leader": g[0], "rel": rel,
                           "offset": None if off is None else round(off, 6)}
        return out

    def group_offset(self, leader, member, rel):
        """Current electrical-angle offset between two members (groups.py),
        None without a valid angle of both."""
        a, b = self.steppers[leader], self.steppers[member]
        if a.reference() is None or b.reference() is None:
            return None
        ta = a.angle_at_mcu(a.stepper.get_mcu_position())
        tb = b.angle_at_mcu(b.stepper.get_mcu_position())
        if ta is None or tb is None:
            return None
        return groups.offset_of(ta, tb, rel)

    def _ready(self):
        try:
            from .measure import NotAlone, motor_vector
            st = self.toolhead.get_status(self.reactor.monotonic())
            lo, hi = st["axis_minimum"], st["axis_maximum"]
            center = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
            kin = self.toolhead.get_kinematics()
            for n in self.names:
                try:
                    self._motor_axes[n] = accel.motor_axis(
                        motor_vector(kin, n, center))
                except ValueError:
                    pass
            # groups that cannot turn on their own (four-motor hybrid
            # CoreXY): SPLIT=1 refuses them.  Not on an IDEX, where the
            # command looks for carriage modes that let them
            if self.printer.lookup_object("dual_carriage", None) is None:
                for g in self.groups:
                    if len(g) < 2:
                        continue
                    try:
                        motor_vector(kin, g[0], center, g)
                    except NotAlone:
                        self._alone[g[0]] = False
                    except ValueError:
                        pass
        except ImportError:
            pass                      # no numpy: accel_status() guesses
        self._split_status = None
        caps = {}
        for n, st in self.steppers.items():
            caps[n] = {k: (v is True) for k, v in capabilities(st).items()}
        self.caps = caps
        if not self.store.has() and self.profile_error is None \
                and not self.broken:
            try:
                self.printer.lookup_object("gcode").respond_info(
                    "phase_correction: not calibrated yet. "
                    "PHASE_CORRECTION_GUIDE explains the calibration step "
                    "by step, with a readiness check.")
            except Exception:
                logging.exception("phase_correction: guide hint")
        try:
            from .split_calibrate import interrupted_note
            note = interrupted_note(self)
            if note:
                logging.warning(note)
                self.printer.lookup_object("gcode").respond_info(
                    "!! " + note)
        except Exception:
            logging.exception("phase_correction: split marker")
        self.reactor.register_timer(self._plot_missing,
                                    self.reactor.monotonic() + 20.0)
        try:
            # reads the calibration reports now, not during a first print
            for n in self.names:
                if self.store.has(n):
                    self._stale_note(n)
        except Exception:
            logging.exception("phase_correction: calibration reports")
        self.auto_deadline = self.reactor.monotonic() + AUTO_SETTLE_S
        self.reactor.register_timer(self._auto_enable,
                                    self.reactor.monotonic() + 1.5)

    def _plot_missing(self, eventtime):
        # a restart right after CALIBRATE/VERIFY kills the plot process;
        # render what is missing
        plots.plot_missing(self.results_dir)
        return self.reactor.NEVER

    def homing_muted(self):
        """Correction muted: a homing / probing move or a rail homing."""
        return bool(self.homing_moves or self.homing_rails)

    def _flush_before_mute(self):
        if not self.homing_muted() and any(
                st.attached for st in self.steppers.values()):
            # generate everything queued so far with the correction: the
            # step generation then stands at the end of the last move
            # (speed 0, shift 0), where muting changes nothing
            self.toolhead.flush_step_generation()

    def _home_rails_begin(self, *args):
        self._flush_before_mute()
        self.homing_rails = True

    def _homing_move_begin(self, *args):
        self._flush_before_mute()
        self.homing_moves += 1

    def _homing_move_end(self, *args):
        self.homing_moves = max(0, self.homing_moves - 1)

    def _home_rails_end(self, *args):
        # the homing gave the motors their angle references (after a power
        # cycle the first ones): weigh an AWD pair's angle offset against
        # its tables now, still muted at a standstill - not only after
        # the print (the watch skips prints).  Only that: the driver setup
        # may still be at a homing current here (a homing_override sets it
        # back after its G28s, issue #38), the watch judges the driver
        # setup once no command runs
        try:
            if self.store.has() and not self.broken:
                self._check_and_report(drivers=False)
        except Exception:
            logging.exception("phase_correction: check after homing")
        self._auto_enable_busy(self.reactor.monotonic(), homed=True)
        self._homing_reset()

    def _homing_reset(self, *args):
        # home_rails_end (Kalico main: also after a failure) and every
        # command error (a failed homing on older Kalico / Klipper)
        self.homing_moves = 0
        self.homing_rails = False

    def _sync_mcu_position(self, stepper):
        st = self.steppers.get(stepper.get_name())
        if st is not None:
            st.measure_fine()

    def measure_fine_all(self):
        """Call at a flushed standstill."""
        for st in self.steppers.values():
            st.measure_fine()

    def _respond(self, msg):
        self.printer.lookup_object("gcode").respond_info(msg)

    def _auto_enable(self, eventtime):
        """Enable from the saved profile once, at a standstill, unless the
        user already switched phase correction on or off."""
        if self.user_choice is not None or self._auto_done:
            self._start_watch()
            return self.reactor.NEVER
        try:
            if not self.at_standstill(eventtime) or self.gcode_busy():
                # something is moving, or a startup macro runs (it may set
                # a driver for a while): try later.  Unless a print started
                # right after the restart: no quiet moment until its end
                if not self._auto_enable_busy(eventtime):
                    self._auto_say_waiting(eventtime)
                # a lasting difference: no need to look twice a second
                return eventtime + (WATCH_S if self._auto_print_t == "said"
                                    else 0.5)
            if self.profile_error:
                msg = ("phase_correction: WARNING: profile not loaded (%s) "
                       "- correction off, the printer works normally "
                       "without it. Fix or delete the file, or recalibrate. "
                       "%s" % (self.profile_error,
                               trouble("profile-not-loaded")))
                logging.warning(msg)
                self._respond(msg)
                # a LOAD of a repaired profile is watched like any other
                self._auto_done = True
                self._start_watch()
                return self.reactor.NEVER
            if self.printer.get_start_args().get("debugoutput") is None:
                self.measure_fine_all()
                # the MSCNT reads let other code run (a print may have
                # started): switch only at a standstill, no yield from here
                if not self.at_standstill(self.reactor.monotonic()):
                    return self.reactor.monotonic() + 0.5
                if self.user_choice is not None:
                    # switched by hand while the reads yielded
                    self._start_watch()
                    return self.reactor.NEVER
            self.check_profile()
            if self.profile_problems and eventtime < self.auto_deadline:
                # a startup [delayed_gcode] may still be setting the
                # drivers (SET_TMC_FIELD): look again a bit later
                return eventtime + 2.0
            if self.auto_enable and self.store.has():
                self.enabled = True
                logging.info("phase_correction: enabled from %s",
                             self.profile_path)
            if self.profile_problems:
                off = [n for n in self.names
                       if self.store.has(n) and not self.admitted(n)]
                msg = ("phase_correction: WARNING: correction off for %s - "
                       "profile does not match the current driver setup "
                       "(%s). The printer works normally without it. Set "
                       "the setting back, or recalibrate: "
                       "PHASE_CORRECTION_CALIBRATE. %s" % (
                           ", ".join(off), self.problem_text(), trouble(
                               "correction-is-off-a-driver-setting-"
                               "changed")))
                logging.warning(msg)
                self._respond(msg)
            if self.profile_notes:
                msg = "phase_correction: %s" % self.note_text()
                logging.info(msg)
                self._respond(msg)
            drv = self.driver_note_text()
            if drv:
                msg = "phase_correction: advice: %s" % drv
                logging.info(msg)
                # startup_notes: False (panel: Startup notes) keeps them in
                # klippy.log and STATUS only
                if self.startup_notes:
                    self._respond(msg)
            info = self.driver_note_text(infos=True)
            if info:
                logging.info("phase_correction: driver info: %s", info)
        except Exception:
            logging.exception("phase_correction: auto enable failed")
        self._auto_done = True
        self._start_watch()
        return self.reactor.NEVER

    def _auto_enable_busy(self, eventtime, homed=False):
        """The auto-enable of a printer that got work right after the
        restart (G28, a print): at the end of a homing or any time after
        it, also while moving (the shift then fades in, stepper.reconcile:
        waiting for a standstill cost a Phoenix MINI its whole print, 11 Dec
        2026 - a startup macro set the drivers only after the homing, and no
        pause followed).  A command runs, so a driver may be at a setting of
        the moment (a homing current, issue #38): only a setup that matches
        for every motor counts, anything else is looked at again later.  No
        MSCNT read here (it yields, the command would move on): the homing
        has just measured the angles.  True if switched on."""
        if self.user_choice is not None or self._auto_done \
                or not self.auto_enable or self.broken \
                or self.profile_error or not self.store.has():
            return False
        if self.calibrating is not None or self.progress is not None \
                or self.background is not None or self._measuring:
            # a measurement puts the state it started with back at its end
            return False
        try:
            if not homed and self.homing_muted():
                return False
            if not any(st.last_read is not None and st.reference() is not None
                       for n, st in self.steppers.items()
                       if self.store.has(n)):
                return False
            before = (self.profile_problems, self.profile_notes,
                      dict(self.driver_diffs))
            self.check_profile()
            if self.profile_problems:
                # no verdict: perhaps a setting of the moment
                self._auto_why = self.problem_text()
                (self.profile_problems, self.profile_notes,
                 self.driver_diffs) = before
                return False
            self.enabled = self._auto_done = True
        except Exception:
            logging.exception("phase_correction: auto enable while busy")
            return False
        logging.info("phase_correction: enabled from %s (%s)",
                     self.profile_path,
                     "after homing" if homed else "while busy")
        if self.profile_notes:
            msg = "phase_correction: %s" % self.note_text()
            logging.info(msg)
            self._respond(msg)
        if self._auto_print_t == "said":
            self._respond("phase_correction: correction is on now")
        return True

    def _auto_say_waiting(self, eventtime):
        """A print runs without its correction: say so, once."""
        if self._auto_print_t == "said" or not self.auto_enable \
                or self.broken or not self.store.has():
            return
        if not self.is_printing():
            self._auto_print_t = None
            return
        if self._auto_print_t is None:
            self._auto_print_t = eventtime
        if eventtime - self._auto_print_t < AUTO_SAY_S:
            return
        self._auto_print_t = "said"
        why = self._auto_why
        if self.profile_error:
            why = "profile not loaded: %s" % self.profile_error
        msg = ("phase_correction: info: this print runs without the "
               "correction so far (%s). It switches on by itself once the "
               "checks pass. %s" % (
                   why or "no homing since the restart",
                   trouble("a-print-starts-without-the-correction")))
        logging.warning(msg)
        self._respond(msg)

    def at_standstill(self, eventtime):
        """Nothing queued or moving and no print running or paused: the
        moment the correction may be attached or detached without a jump
        (a flush then starts every motor from rest)."""
        if self.is_printing() or self.homing_muted() or \
                self.progress is not None or self.background is not None \
                or self.calibrating is not None:
            return False
        print_time, est_print_time, lookahead_empty = \
            self.toolhead.check_busy(eventtime)
        return lookahead_empty and est_print_time >= print_time

    def _start_watch(self):
        if not self._watching:
            self._watching = True
            self.reactor.register_timer(self._watch,
                                        self.reactor.monotonic() + WATCH_S)

    def _watch(self, eventtime):
        """A driver change after startup (SET_TMC_CURRENT, SET_TMC_FIELD,
        a macro) makes the tables wrong for that motor.  Checked while the
        printer stands still, never during a print: the correction is
        switched off for the motor (or on again when the setup matches
        again) and the status tells the truth."""
        try:
            if self.broken:
                return self.reactor.NEVER
            if not self.store.has() or not self.at_standstill(eventtime) \
                    or self.gcode_busy():
                return eventtime + WATCH_S
            self._check_and_report()
        except Exception:
            logging.exception("phase_correction: profile watch failed")
        return eventtime + WATCH_S

    def gcode_busy(self):
        """A G-code command is running (the G-code mutex is held, as
        idle_timeout checks it): a macro may change a driver setting for a
        while and back, e.g. a homing_override at a homing current during
        G28 Z (issue #38: the watch saw that at a probing standstill, the
        correction stayed off after the macro and a print that started
        right after it ran uncorrected).  Only settings that stay after
        the command count."""
        try:
            return self.printer.lookup_object("gcode").get_mutex().test()
        except Exception:
            return False

    def _check_and_report(self, drivers=True):
        """check_profile() and say what changed (no yield)."""
        before = dict(self.profile_problems)
        notes_before = dict(self.profile_notes)
        self.check_profile(drivers)   # no yield: still at the standstill
        new_notes = {n: d for n, d in self.profile_notes.items()
                     if notes_before.get(n) is None}
        if new_notes and self.enabled:
            msg = "phase_correction: %s" % "; ".join(
                "%s: %s" % (n, ", ".join(d)) for n, d in new_notes.items())
            logging.info(msg)
            self._respond(msg)
        if self.profile_problems != before and self.enabled:
            gone = sorted(set(self.profile_problems) - set(before))
            back = sorted(set(before) - set(self.profile_problems))
            parts = []
            if gone:
                parts.append("correction off for %s (%s)" % (
                    ", ".join(gone), "; ".join(
                        ", ".join(self.profile_problems[n])
                        for n in gone)))
            if back:
                parts.append("setup matches the profile again for %s"
                             % ", ".join(back))
            if parts:
                # a motor switched off: WARNING with the way back
                msg = ("phase_correction: %sdriver setup changed - %s%s" % (
                    "WARNING: " if gone else "", "; ".join(parts),
                    ". The printer works normally without it. Set the "
                    "setting back, or recalibrate. %s" % trouble(
                        "correction-is-off-a-driver-setting-changed")
                    if gone else ""))
                logging.warning(msg)
                self._respond(msg)

    # reconcile -------------------------------------------------------------
    def admitted(self, name):
        """May this stepper's saved tables drive the motor?  A motor group
        is corrected as a whole or not at all: each member's table assumes
        the others carry theirs."""
        return all(self.store.has(n) and (
            self.forced or n not in self.profile_problems)
            for n in self.unit_of(name))

    def is_active(self, name):
        if self.broken:
            return False
        if name in self.calibrating_members:
            return True     # identification probes of the group under test
        return self.enabled and self.admitted(name)

    def fatal(self, msg):
        """Permanently fall back to stock behaviour."""
        self.enabled = False
        self.broken = msg
        logging.error("phase_correction: %s", msg)
        self.reactor.register_callback(
            lambda e: self._respond(
                "phase_correction: WARNING: correction DISABLED until the "
                "next restart, the printer runs without it: %s" % msg))

    def _reconcile(self, flush_time, step_gen_time):
        rescan = False
        for st in self.steppers.values():
            if st.reconcile():
                rescan = True
        if rescan:
            self._orig_check_windows()
        if self.guard is not None:
            try:
                if self.measuring():
                    self.guard_hold()
                else:
                    self.guard_release()
                self.guard.update(flush_time)
            except Exception:
                # never let the guard break step generation
                logging.exception("phase_correction: link guard")
                self._guard_failed()

    # link guard ------------------------------------------------------------
    def mcu_section(self, mcu_name):
        """The parsed [mcu] / [mcu NAME] settings (canbus_uuid, serial,
        baud, canbus_interface), {} when unknown."""
        try:
            st = self.printer.lookup_object("configfile").get_status(
                self.reactor.monotonic())
            # the settings have their section names in lower case
            return st["settings"].get("mcu" if mcu_name == "mcu" else
                                      "mcu " + mcu_name.lower(), {}) or {}
        except Exception:
            logging.exception("phase_correction: [mcu] settings of '%s'",
                              mcu_name)
            return {}

    def measuring(self):
        """A measurement moves the printer (calibration, verification,
        live view, vibration tests): the link guard holds the configured
        tolerance meanwhile."""
        return self._measuring or self.progress is not None \
            or self.calibrating is not None

    def guard_hold(self):
        if self.guard is not None and not self.guard.held:
            self.guard.hold()

    def guard_release(self):
        """After a measurement: its notes go to the run's warnings."""
        if self.guard is None or not self.guard.held:
            return
        for note in self.guard.release():
            logging.info("phase_correction: %s", note)
            if note not in self.run_warnings:
                self.run_warnings.append(note)
            self.notify("phase_correction: " + note)

    def _guard_failed(self):
        """The guard itself broke: steppers back to compression_error."""
        guard, self.guard = self.guard, None
        self.guard_failed = "error (klippy.log)"
        for st in self.steppers.values():
            try:
                if st.attached:
                    st.set_max_error(self.compression_error)
            except Exception:
                logging.exception("phase_correction: link guard reset")
        del guard   # the broken guard goes; its state is not kept

    def link_error(self, st):
        """Compression tolerance for a stepper that attaches now."""
        if self.guard is None:
            return self.compression_error
        return self.guard.error_for(st)

    def notify(self, msg):
        """Console message from a flush callback (not from inside it)."""
        self.reactor.register_callback(lambda e: self._respond(msg))

    # helpers ---------------------------------------------------------------
    def trim_gain(self, name):
        return self.store.trim_gain(name)

    def set_trim(self, name, gain, defer=False):
        """Caller: flushed standstill; defer=True: any time, also while
        printing - the stepper moves to the new gain over the next step
        generations (stepper.RAMP_STEPS): at once, a large change put
        several steps on one clock tick ("Invalid sequence", shutdown)."""
        self.store.set_trim(name, gain, push=not defer)
        st = self.steppers.get(name)
        if defer and st is not None:
            st.tables_dirty = True

    def _push(self, name):
        self._ids.pop(name, None)
        st = self.steppers.get(name)
        if st is not None:          # before connect: pushed when attaching
            st.push_tables()

    def idle(self):
        self.toolhead.wait_moves()
        self.toolhead.flush_step_generation()

    def is_printing(self):
        now = self.reactor.monotonic()
        pstats = self.printer.lookup_object("print_stats", None)
        if pstats is not None and pstats.get_status(now)["state"] in (
                "printing", "paused"):
            return True
        # a print streamed by the host (OctoPrint, no virtual SD card)
        # leaves print_stats at standby, also when it is paused: PAUSE is
        # still seen by [pause_resume]
        pr = self.printer.lookup_object("pause_resume", None)
        return bool(pr is not None and pr.get_status(now).get("is_paused"))

    def check_not_printing(self, gcmd, allow=False):
        # every switch waits for the motion queue to drain (a pause in the
        # middle of a print), so refuse it while a print is running unless
        # the caller explicitly accepts that pause (ALLOW_PRINT=1 from a
        # layer-change macro, e.g. for an ON/OFF print comparison)
        if allow and gcmd.get_int("ALLOW_PRINT", 0):
            return
        if self.is_printing():
            raise gcmd.error("phase correction: not while printing "
                             "(ALLOW_PRINT=1 accepts a short pause, e.g. at "
                             "a layer change)")

    def set_enabled(self, on):
        """Switch correction at a flushed standstill."""
        if not on and not self.enabled and not any(
                st.attached for st in self.steppers.values()):
            # nothing to switch: no flush, so a disabled plugin leaves the
            # step stream exactly as without it (Klipper's step generation
            # depends slightly on where it is flushed)
            return
        self.idle()
        self.enabled = bool(on)
        self.idle()

    # profile ---------------------------------------------------------------
    def check_profile(self, drivers=True):
        """Compare each stepper's calibration provenance with the live
        driver setup (cheap: cached register values).  drivers=False keeps
        the driver part from the last full check and weighs only the motor
        groups (after a homing)."""
        problems, notes = {}, {}
        for n in self.names:
            if not self.store.has(n):
                # every table of the profile left out by the motor's list
                un = self._unused_note(n)
                if un:
                    notes[n] = un
                # ... of a JOINT=1 calibration: a problem like its
                # partners', not only a note
                jp = self._joint_problems(n)
                if jp:
                    problems[n] = jp
                continue
            saved = (self.store.provenance[n] or {}).get("fingerprint")
            if not saved:
                problems[n] = ["no fingerprint (imported or set by hand)"]
                continue
            if drivers:
                self.driver_diffs[n] = profiles.fingerprint_diff(
                    saved, self.steppers[n].fingerprint())
            # no full check yet (a homing before the startup check): the
            # driver part waits for it - a homing macro's current is no
            # sample of the setup
            d = list(self.driver_diffs.get(n, ()))
            gp, gn = self._group_problems(n)
            d += gp + self._joint_problems(n)
            if d:
                problems[n] = d
            gn = gn + self._stale_note(n) + self._unused_note(n)
            if gn:
                notes[n] = gn
        self.profile_problems = problems
        self.profile_notes = notes

    def driver_note_text(self, infos=False):
        """Driver settings the data sheets warn against, all motors, one
        entry per text (STATUS lists them per motor); infos: the remarks
        that need no action instead."""
        per_motor = []
        for n in self.names:
            try:
                st = self.steppers[n]
                notes = st.driver_infos() if infos else st.driver_notes()
            except Exception:
                logging.exception("phase_correction: driver notes %s", n)
                continue
            per_motor += [(n, t) for t in notes]
        return "; ".join(merge_motor_notes(per_motor))

    def _unused_note(self, n):
        """[note] when the profile has tables of n for harmonics its own
        list leaves out: they are not loaded.  While its tables are the
        loaded ones a save keeps them in the file (profiles.keep_left_out),
        the next calibration of the motor drops them."""
        hs = self._profile_unused.get(n)
        if not hs or not self._as_loaded(n):
            return []
        return ["the profile's %s table%s not used (harmonics_%s: %s); "
                "calibrating this motor drops %s" % (
                    ", ".join("H%d" % h for h in hs),
                    "s are" if len(hs) > 1 else " is",
                    self.group_of(n)[0].replace(" ", "_"),
                    ", ".join("%d" % h for h in self.harmonics_of(n)),
                    "them" if len(hs) > 1 else "it")]

    # Lists per motor (harmonics_<stepper>) and tables of a JOINT=1
    # calibration do not mix: a harmonic solved over the motors together
    # is shared between them, and a motor's list would take or leave one
    # share.  While any list is configured, joint tables are off and
    # nothing writes them (calibration, REFIT, TRIM, file arms; a save
    # keeps their entries as loaded): without the lists the profile is
    # the one from before.
    JOINT_MIX = ("harmonics_<stepper> cannot be combined with tables from a "
                 "JOINT=1 calibration: remove the override, or recalibrate "
                 "without JOINT")

    def _entry_now(self, n):
        """n's provenance; for a motor whose tables the profile has and
        its own list leaves out entirely: the profile's entry."""
        prov = self.store.provenance.get(n)
        if prov is None and self._as_loaded(n):
            prov = self._profile_src.get(n, (None, None))[1]
        return prov if isinstance(prov, dict) else None

    def _joint_problems(self, n):
        """[problem] for joint tables while a list per motor is configured
        (any, whose ever)."""
        if self.harmonics_cfg and profiles.is_joint(
                self._entry_now(n)) is not None:
            return [self.JOINT_MIX]
        return []

    def joint_mix(self, names):
        """Why a command must not measure for or change these steppers'
        tables (joint tables, a list per motor configured), or None."""
        bad = [n for n in names if self._joint_problems(n)]
        if not bad:
            return None
        return ("%s: %s (PHASE_CORRECTION_CLEAR STEPPER= clears the tables "
                "of that joint calibration)" % (", ".join(bad),
                                                self.JOINT_MIX))

    def joint_unit(self, n):
        """The steppers with tables of the JOINT=1 calibration n's come
        from (n included), None when n's are of another kind.  By the
        saved session; joint tables without one count as one calibration.
        A motor whose joint tables its own list leaves out entirely is
        of it too (the profile's entry)."""
        src = profiles.is_joint(self._entry_now(n))
        if src is None:
            return None
        return [o for o in self.names
                if profiles.is_joint(self._entry_now(o)) == src]

    def joint_write(self, names, joint_hs=None, whole=False):
        """Why a command must not give these steppers new tables, or
        None.  Tables of a JOINT=1 calibration are one unit: a harmonic
        is solved over the motors together, so one motor's tables (or
        some harmonics) replaced alone leave the others' parts running
        without theirs.  They are written only as a whole:
        - joint_hs (a JOINT=1 run with these harmonics): every motor of
          the unit selected, every harmonic the unit has among them;
        - whole (one gain for all, TRIM GAIN=): every motor selected;
        - anything else (a calibration without JOINT=1, REFIT): refused.
        PHASE_CORRECTION_CLEAR (the whole unit) is the way out."""
        why = self.joint_mix(names)
        if why:
            return why
        for n in names:
            unit = self.joint_unit(n)
            if unit is None:
                continue
            others = [o for o in unit if o != n]
            what = "%s has tables from a JOINT=1 calibration%s" % (
                n, " with %s" % ", ".join(others) if others else "")
            fix = ("recalibrate %s with JOINT=1, or PHASE_CORRECTION_CLEAR "
                   "first" % ("them together" if others else "it"))
            if joint_hs is None and not whole:
                return "%s: %s" % (what, fix)
            missing = [o for o in unit if o not in names]
            if missing:
                return "%s, and %s %s not selected: %s" % (
                    what, ", ".join(missing),
                    "are" if len(missing) > 1 else "is", fix)
            if joint_hs is not None:
                left = [h for h in self.harmonics if h not in joint_hs
                        and any(self.store.tables[o][d][h]
                                for o in unit for d in (0, 1))]
                if left:
                    return "%s, also for %s, which HARMONICS= leaves out: " \
                        "%s" % (what, ", ".join("H%d" % h for h in left),
                                fix.replace("JOINT=1,",
                                            "JOINT=1 and all harmonics,"))
        return None

    def unit_of(self, name):
        """The steppers corrected as a whole or not at all with 'name':
        its motor group and, for tables of a JOINT=1 calibration, every
        motor with tables of that calibration (and their groups).  Joint
        tables without a recorded session count as one calibration."""
        unit = list(self.group_of(name))
        todo = list(unit)
        while todo:
            n = todo.pop()
            src = profiles.is_joint(self.store.provenance.get(n))
            if src is None:
                continue
            for o in self.names:
                if o not in unit and profiles.is_joint(
                        self.store.provenance.get(o)) == src:
                    more = [m for m in self.group_of(o) if m not in unit]
                    unit += more
                    todo += more
        return unit

    def _stale_note(self, n):
        """[note] when n's H1/H2 tables start at zero (built before 0.12)."""
        tables = self.store.tables[n]
        if not profiles.zero_low_end(tables, self.harmonics):
            return []
        src = (self.store.provenance[n] or {}).get("source")
        report = "calibration-%s.json" % src if src else None
        path = os.path.join(self.results_dir, report) if report else None
        failed = self._failed_speeds(n, path) if path else None
        if failed is not None:
            # since 0.14.1 a table starts from zero at a lower speed whose
            # correction failed there (#35): that is not an old table
            tables = {d: {h: (pts[1:] if pts and pts[0][1] == 0.0 and round(
                pts[0][0], 2) in failed.get((h, d), ()) else pts)
                for h, pts in tables[d].items()} for d in (0, 1)}
        low = profiles.zero_low_end(tables, self.harmonics)
        if not low:
            return []
        what = ", ".join("H%d below %g mm/s" % hv for hv in low)
        if failed is not None:
            fix = ("PHASE_CORRECTION_REFIT REPORT=%s MODEL=table, then "
                   "PHASE_CORRECTION_SAVE (or recalibrate)" % report)
        else:
            fix = "recalibrate"
        return ["no correction for %s (tables from before 0.12): %s"
                % (what, fix)]

    def _failed_speeds(self, n, path):
        """{(h, d): {speed}} whose correction failed in n's calibration
        report (models.FAILED_WHY), None without a readable report.  Cached
        per report for all its motors: the watch asks every few seconds,
        and reading a report takes a Pi 4 about 0.025 s (one shared
        entry until 0.16.0-beta.4: the motors pushed each other out, six of
        them stopped the host for 0.13 s at every check)."""
        try:
            mtime = os.stat(path).st_mtime
        except OSError:
            return None
        got = self._failed_cache.get(path)
        if got is None or got[0] != mtime:
            out = {}
            try:
                data = profiles.read(path)
                for m in self.names:
                    for leader, st in (data.get("steppers") or {}).items():
                        if m == leader or m in (st.get("members") or []):
                            f = models.failed_from_report(
                                st.get("report") or [], self.harmonics,
                                m if st.get("split") else None)
                            out[m] = {k: {round(v, 2) for v in vs}
                                      for k, vs in f.items()}
                            break
            except Exception:
                logging.exception("phase_correction: reading %s", path)
            if len(self._failed_cache) > len(self.names):
                self._failed_cache.clear()      # reports no longer in use
            got = self._failed_cache[path] = (mtime, out)
        return got[1].get(n)

    def _group_problems(self, n):
        """Does the stepper's calibration fit its motor group?
        -> ([problems: the group is switched off], [notes: still on])"""
        g = self.group_of(n)
        saved = (self.store.provenance[n] or {}).get("group")
        if len(g) > 1 and not saved:
            return ["calibrated one motor at a time, but %s turn together "
                    "(both would cancel the same error) - recalibrate"
                    % groups.label(g)], []
        if saved and list(saved.get("members") or []) != g:
            return ["calibrated as group %s, now %s - recalibrate" % (
                groups.label(saved.get("members") or []),
                groups.label(g))], []
        if saved and saved.get("frame") in ("leader", "joint") and \
                n != g[0]:
            rel = saved.get("rel", 1)
            now = self.group_offset(g[0], n, rel)
            then = saved.get("offset")
            if now is not None and isinstance(then, (int, float)):
                kind, text = groups.offset_verdict(
                    g[0], self.store.tables[g[0]], self.store.tables[n],
                    rel, then, now)
                if kind == "problem":
                    return [text], []
                if kind == "note":
                    return [], [text]
        if saved and saved.get("frame") == "own" and n != g[0]:
            now = self.group_offset(g[0], n, 1)
            then = saved.get("offset")
            if now is not None and isinstance(then, (int, float)):
                kind, text = groups.own_offset_verdict(g[0], then, now)
                if kind == "note":
                    return [], [text]
        return [], []

    def _adopt_offset(self, n):
        """The current angle offset of a leader-frame or joint member, for
        SAVE ADOPT=1 (None: nothing to adopt)."""
        saved = (self.store.provenance[n] or {}).get("group")
        g = self.group_of(n)
        if not saved or saved.get("frame") not in (
                "leader", "joint", "own") or n == g[0]:
            return None
        return self.group_offset(g[0], n, saved.get("rel", 1))

    def group_problem_text(self, n):
        """Why n's tables are not used: its own problems or those of
        another member of its group (a group is corrected as a whole)."""
        return "; ".join("%s: %s" % (m, ", ".join(self.profile_problems[m]))
                         for m in self.unit_of(n)
                         if m in self.profile_problems)

    def note_text(self):
        return "; ".join("%s: %s" % (n, ", ".join(d))
                         for n, d in self.profile_notes.items())

    def problem_text(self):
        return "; ".join("%s: %s" % (n, ", ".join(d))
                         for n, d in self.profile_problems.items())

    def _load_profile(self, path=None, missing_ok=False, keep_missing=False):
        """Parse and validate the whole file, then publish it.  Raises
        ProfileError and leaves the live state untouched on any problem.
        keep_missing: motors the file has no entry for keep their current
        tables (PHASE_CORRECTION_LOAD FILE= of a one-motor profile).
        Caller must be at a flushed standstill (or before ready)."""
        path = os.path.expanduser(path or self.profile_path)
        if not os.path.exists(path):
            if missing_ok:
                return False
            raise ProfileError("no profile %s" % path)
        data = profiles.read(path)
        parsed, warnings = profiles.parse(data, self.names, self.harmonics,
                                          self.motor_harmonics)
        for w in warnings:
            logging.warning("phase_correction: %s", w)
        if keep_missing:
            self._check_partial(parsed, path)
        for n in self.names:
            p = parsed[n]
            if keep_missing and not p["present"]:
                logging.info("phase_correction: %s not in %s - current "
                             "tables kept", n, path)
                continue
            prov = {k: p[k] for k in ("fingerprint", "calibrated", "adopted",
                                      "model", "source", "group")} \
                if profiles.has_tables(p["tables"]) else None
            if prov and p.get("joint"):
                prov["joint"] = True
            self.store.trim.pop(n, None)    # a loaded profile ends a TRIM
            self.store.replace(n, p["tables"], prov)
        self._remember_profile(data, [n for n in self.names
                                      if not keep_missing
                                      or parsed[n]["present"]])
        self.profile = data
        self.profile_error = None
        self.forced = False
        logging.info("phase_correction: loaded %s", path)
        return True

    def _check_partial(self, parsed, path):
        """Refuse a file that replaces only some of the motors of a JOINT=1
        calibration: the others' tables count on the replaced ones."""
        def src(n):
            return profiles.is_joint(self.store.provenance.get(n))
        for n in self.names:
            if parsed[n]["present"] or src(n) is None:
                continue
            gone = [o for o in self.names if parsed[o]["present"]
                    and src(o) == src(n)
                    and profiles.is_joint(parsed[o]) != src(n)]
            if gone:
                raise ProfileError(
                    "%s has tables for %s but not for %s: these motors were "
                    "calibrated together (JOINT=1) and their tables belong "
                    "together - load a profile with all of them, or "
                    "PHASE_CORRECTION_CLEAR STEPPER=%s first" % (
                        path, ", ".join(gone), n, n))

    def tables_ids(self):
        """{stepper: id of the tables in use, or None} (see
        profiles.tables_id); cached until the tables change (_push)."""
        for n in self.names:
            if n not in self._ids:
                self._ids[n] = profiles.tables_id(self.store.tables[n],
                                                  self.harmonics)
        return {n: self._ids[n] for n in self.names}

    def previous_status(self):
        """Saved time of the previous profile (RESTORE), or None."""
        path = profiles.previous_path(self.profile_path)
        try:
            st = os.stat(path)
        except OSError:
            return None
        if getattr(self, "_prev_cache", (None,))[0] != st.st_mtime:
            try:
                prev = profiles.read(path)
                saved = (prev.get("saved") or "?"
                         if isinstance(prev, dict) else None)
            except ProfileError:
                saved = None
            self._prev_cache = (st.st_mtime, saved)
        return self._prev_cache[1]

    def _remember_profile(self, data, names):
        """The loaded/saved profile 'data' is now the source of these
        steppers' tables (left-out harmonics, tables_id_profile)."""
        ph = data.get("harmonics")
        src = data.get("steppers") or {}
        ids = profiles.profile_tables_ids(data, names, self.harmonics,
                                          self.motor_harmonics)
        unused = profiles.unused_tables(data, names, self.harmonics,
                                        self.motor_harmonics)
        for n in names:
            self._profile_unused.pop(n, None)
            if n in unused:
                self._profile_unused[n] = unused[n]
            self._profile_ids.pop(n, None)
            if n in ids:
                self._profile_ids[n] = ids[n]
            self._profile_src[n] = (ph, src.get(n))
            self._profile_base[n] = profiles.tables_id(self.store.tables[n],
                                                       self.harmonics)
            self._profile_key[n] = self._prov_key(n)

    def _prov_key(self, n):
        # the model too: a REFIT of the same report with another model
        # is another set of tables, also when the points in use are equal
        p = self.store.provenance.get(n) or {}
        return (p.get("calibrated"), p.get("source"), p.get("model"))

    def _forget_profile(self, names):
        """These steppers' tables are no longer the profile's (CLEAR):
        nothing of the profile's entry - the tables their list leaves
        out, their calibration - is kept by the next save."""
        for n in names:
            for d in (self._profile_ids, self._profile_unused,
                      self._profile_base, self._profile_key):
                d.pop(n, None)
            self._profile_src[n] = (None, None)

    def _as_loaded(self, n):
        """n's tables are still the ones the profile was loaded (or
        saved) with: the same points of the same calibration.  A new
        calibration that happens to give the same points is not (its
        left-out tables must not be kept under the new source)."""
        if self.tables_ids().get(n) != self._profile_base.get(n):
            return False
        # without any harmonics_<stepper>: the rule as it always was (the
        # points alone; what it keeps then is a harmonic left out of
        # `harmonics` for every motor)
        # Tables of a JOINT=1 calibration always go by the calibration
        # too: what a save keeps for them is never put under another
        # calibration's name
        joint = profiles.is_joint(self.store.provenance.get(n)) is not None \
            or profiles.is_joint(
                self._profile_src.get(n, (None, None))[1]) is not None
        return not (self.harmonics_cfg or joint) or \
            self._prov_key(n) == self._profile_key.get(n)

    def unchanged_profile_ids(self):
        """tables_id_profile of the steppers whose tables are still the
        ones loaded from the profile (a verification put them back)."""
        return {n: v for n, v in self._profile_ids.items()
                if self._as_loaded(n)}

    def status_profile_ids(self):
        """The status object's tables_id_profile: the reports that carry
        this id count as measuring the tables in use.  Not for a motor
        whose own list leaves a table out (harmonics_<stepper>): those
        reports measured it with that harmonic corrected."""
        return {n: v for n, v in self.unchanged_profile_ids().items()
                if n not in self._profile_unused}

    def save_profile(self, extra=None):
        """Write the profile -> its path.  Whatever fails on the way
        (putting it together included) is a command error and the file
        stays as it was: the callers answer "profile NOT SAVED", also
        after a measurement, where an internal error would shut Klipper
        down with the new tables unsaved."""
        try:
            return self._save_profile(extra)
        except self.printer.command_error:
            raise
        except Exception as e:
            logging.exception("phase_correction: saving the profile")
            raise self.printer.command_error(
                "cannot save %s (%s: %s)" % (self.profile_path,
                                             type(e).__name__, e))

    def _save_profile(self, extra=None):
        data = profiles.build(self.names, self.harmonics, self.store.tables,
                              self.store.provenance, extra,
                              self._override_sets())
        unchanged = self.unchanged_profile_ids()
        hs = set()
        for n in unchanged:
            ph = self._profile_src.get(n, (None, None))[0]
            if isinstance(ph, list):
                hs.update(h for h in ph if isinstance(h, int))
        # per motor from the profile it came from (a LOAD FILE= of one
        # motor does not take the others' left-out tables away)
        loaded = {"harmonics": sorted(hs),
                  "steppers": {n: self._profile_src[n][1]
                               for n in unchanged}}
        try:
            profiles.keep_left_out(data, loaded, unchanged,
                                   bool(self.harmonics_cfg))
            self._keep_joint_entries(data)
        except Exception as e:
            # whatever a loaded entry can hold: a save that follows a
            # measurement must end as a command error (the caller says
            # "profile NOT SAVED" and keeps the report), never as an
            # internal one
            logging.exception("phase_correction: profile entries to keep")
            raise self.printer.command_error(
                "cannot keep the loaded profile's entries (%s: %s)"
                % (type(e).__name__, e))
        try:
            # the profile it replaces stays as profile.prev.json
            profiles.backup_previous(self.profile_path, data)
            profiles.write_atomic(self.profile_path, data)
        except ProfileError as e:
            raise self.printer.command_error(str(e))
        except Exception as e:
            # e.g. a RecursionError of the JSON writer on a kept entry:
            # the file is as it was (written to a temporary one first)
            logging.exception("phase_correction: writing the profile")
            raise self.printer.command_error(
                "cannot write %s (%s: %s)" % (self.profile_path,
                                              type(e).__name__, e))
        try:
            self._remember_profile(data, list(self.names))
        except Exception:
            # written; what the next save keeps of it is then nothing
            logging.exception("phase_correction: reading back the profile")
            self._forget_profile(self.names)
        self.profile = data
        self.profile_error = None
        return self.profile_path

    def _keep_joint_entries(self, data):
        """A profile about to be written while a list per motor is
        configured: the entries of joint tables stay exactly as they
        were loaded (nothing changes them meanwhile but a CLEAR or a
        LOAD), the tables a list leaves out included."""
        if not self.harmonics_cfg:
            return
        for n in self.names:
            entry = self._profile_src.get(n, (None, None))[1]
            if profiles.is_joint(entry) is None or not self._as_loaded(n):
                continue
            keep = json.loads(json.dumps(entry))
            data["steppers"][n] = keep
            hs = set(data["harmonics"])
            tabs = keep.get("tables")
            for per in (tabs.values() if isinstance(tabs, dict) else ()):
                for h, pts in (per.items() if isinstance(per, dict)
                               else ()):
                    if pts and str(h).isdigit():
                        hs.add(int(h))
            data["harmonics"] = sorted(hs)

    def _override_sets(self):
        """{stepper: its harmonics} of the steppers with a list of their
        own (their group's harmonics_<leader>)."""
        return {n: self.harmonics_of(n) for n in self.names
                if self.group_of(n)[0] in self.harmonics_cfg}

    def get_names(self, gcmd):
        """The steppers a command works on; STEPPER= one of a group selects
        the whole group."""
        n = gcmd.get("STEPPER", None)
        if n is None:
            return list(self.names)
        # generic_cartesian "stepper b0" also as stepper_b0 or b0
        n = next((c for c in (n, n.replace("_", " "), "stepper " + n)
                  if c in self.names), n)
        if n not in self.names:
            raise gcmd.error("Unknown phase correction stepper %s" % n)
        return list(self.group_of(n))

    # user commands ---------------------------------------------------------
    cmd_STATUS_help = "Report phase correction state"

    def cmd_STATUS(self, gcmd):
        want_mscnt = gcmd.get_int("MSCNT", 0)
        if want_mscnt:
            self.check_not_printing(gcmd)
            self.idle()
        saved = (self.profile or {}).get("saved", "-")
        lines = ["phase correction %s: %s%s, profile %s (saved %s)" % (
            VERSION, "ENABLED" if self.enabled else "disabled",
            " (FORCE)" if self.forced else "", self.profile_path, saved)]
        if self.profile_error:
            lines.append("profile NOT loaded: %s" % self.profile_error)
        trims = [(n, self.trim_gain(n)) for n in self.names
                 if self.trim_gain(n) != 1.0]
        if trims:
            lines.append("trim (PHASE_CORRECTION_TRIM, until a restart or "
                         "a new calibration): %s" % ", ".join(
                             "%s x%.3f" % t for t in trims))
        if self.guard is not None:
            for name, g in sorted(self.guard.guards.items()):
                if g.failed:
                    lines.append("link guard '%s': failed, %s" % (
                        name, g.failed))
                    continue
                lines.append(
                    "link guard '%s' (%s, MCU %s): step compression %.1f us "
                    "(base %.1f, peak %.1f, %d changes, raised %d%% of the "
                    "time)%s, %s, budget %s, backlog %d B%s" % (
                        name, g.kind, ", ".join(g.mcus), g.error * 1e6,
                        g.base * 1e6, g.peak_error * 1e6, g.changes,
                        g.status()["raised_pct"],
                        "" if g.attached() else " for the next move",
                        "%.1f KB/s" % (g.rate / 1000.0) if g.stats_ok
                        else "no serial statistics" if g.stats_ok is False
                        else "no data yet",
                        "%.1f KB/s" % (g.budget / 1000.0) if g.budget
                        else "none (backlog only)", g.backlog,
                        " - held for a measurement" if g.holding else ""))
        elif self.guard_failed:
            lines.append("link guard failed, %s; compression_error applies"
                         % self.guard_failed)
        elif not self.link_guard_on:
            lines.append("link guard off (link_guard: False)")
        frames = self.group_frames()
        for g in self.groups:
            if len(g) > 1:
                lines.append("motor group %s (calibrated and verified "
                             "together; %s)" % (groups.label(g), ", ".join(
                                 "%s %s frame" % (m, frames[m][0])
                                 for m in g[1:])))
        lines += self.group_notes
        for n in self.names:
            st = self.steppers[n]
            ref = st.reference()
            if ref is not None:
                ref_txt = "ok"
            elif st.reversed:
                ref_txt = "none - " + st.REVERSED_TEXT
            elif st.stuck:
                ref_txt = "none - " + st.stuck
            elif not st.ref_ok:
                ref_txt = "MSCNT mismatch"
            else:
                ref_txt = "unknown (motor never enabled)"
            line = "%s: %s, reference %s" % (
                n, "active" if st.attached else "inactive", ref_txt)
            vmin, vfull, f0, f1, band = st.speed_params()
            line += (", period %.3f mm, fade-in %.1f..%.1f mm/s, "
                     "fade-out %.0f..%.0f mm/s" % (st.period(), vmin,
                                                    vfull, f0, f1))
            if n in self.profile_problems:
                line += ", PROFILE MISMATCH: " + ", ".join(
                    self.profile_problems[n])
            elif self.group_problem_text(n):
                line += ", off with its group (%s)" % self.group_problem_text(n)
            if n in self.profile_notes:
                line += ", note: " + ", ".join(self.profile_notes[n])
            if self.harmonics_of(n) != self.harmonics:
                line += ", harmonics %s" % self.harmonics_text(n)
            model = (self.store.provenance[n] or {}).get("model")
            if model:
                line += ", model %s" % model
            lines.append(line)
            for note in st.driver_notes():
                lines.append("  driver: %s" % note)
            for note in st.driver_infos():
                lines.append("  driver info: %s" % note)
            lines.append("  capabilities: %s" % ", ".join(
                k if v is True else "no %s (%s)" % (k, v)
                for k, v in capabilities(st).items()))
            for d, dn in ((1, "+"), (0, "-")):
                parts = []
                for h in self.harmonics:
                    t = self.store.tables[n][d][h]
                    if t:
                        parts.append("H%d %d pts max %.3f rad" % (
                            h, len(t), max(p[1] for p in t)))
                if parts:
                    lines.append("  dir%s: %s" % (dn, ", ".join(parts)))
            if want_mscnt and st.raw_reference() is not None:
                try:
                    mscnt, pred, err = st.mscnt_error()
                    lines.append("  MSCNT %d predicted %.1f error %.1f "
                                 "(sub-step offset %.1f)"
                                 % (mscnt, pred, err, st.fine))
                except Exception as e:
                    lines.append("  MSCNT read failed: %s" % e)
        mpl_ok, mpl_why = plots.matplotlib_status(refresh=True)
        if not mpl_ok:
            lines.append("PNG graphs: off - %s" % mpl_why)
        gcmd.respond_info("\n".join(lines))

    cmd_PLOT_help = ("Draw the PNG of reports in the background: "
                     "[REPORT=calibration-...json] (default: the newest "
                     "reports without a PNG) [THEME=light|dark] (default: "
                     "plot_theme; with THEME and no REPORT the recent "
                     "reports are redrawn)")

    def cmd_PLOT(self, gcmd):
        name = gcmd.get("REPORT", "").strip()
        theme = gcmd.get("THEME", "").strip().lower() or None
        if theme is not None and theme not in plots.THEMES:
            raise gcmd.error("THEME must be %s" % " or ".join(plots.THEMES))
        try:
            if name:
                todo = plots.plot_reports(self.results_dir, [name], theme)
            elif theme is not None:
                # another theme: redraw the recent reports, PNG or not
                todo = plots.plot_reports(self.results_dir, [
                    os.path.basename(p) for p in
                    plots.recent(self.results_dir, newest=20)], theme)
            else:
                todo = plots.plot_reports(self.results_dir, [
                    os.path.basename(p) for p in
                    plots.missing(self.results_dir, newest=20)])
        except ValueError as e:
            raise gcmd.error(str(e))
        if not todo:
            gcmd.respond_info("every recent report has its PNG")
            return
        gcmd.respond_info("drawing the PNG of %s in the background (a few "
                          "seconds each; errors: %s in %s)" % (
                              ", ".join(os.path.basename(p) for p in todo),
                              plots.LOG, self.results_dir))

    cmd_ENABLE_help = ("Enable phase correction (FORCE=1 ignores profile check, "
                       "ALLOW_PRINT=1 allows it during a print)")

    def _not_in_background(self, gcmd):
        if self.background is not None:
            raise gcmd.error("a Wobblescope comparison is running and "
                             "switches the correction itself; stop it "
                             "first (PHASE_CORRECTION_STOP)")

    def _abort_background(self, why):
        if self.background is not None:
            self.background.abort("Klipper %s" % why.split(":")[-1])

    def cmd_ENABLE(self, gcmd):
        self._not_in_background(gcmd)
        if self.broken:
            raise gcmd.error("phase_correction disabled: %s" % self.broken)
        self.check_not_printing(gcmd, allow=True)
        if not self.store.has():
            raise gcmd.error("no calibration - run PHASE_CORRECTION_CALIBRATE")
        force = bool(gcmd.get_int("FORCE", 0))
        self.idle()
        self.check_profile()
        if self.profile_problems and not force:
            raise gcmd.error(
                "profile does not match the driver setup (%s); recalibrate "
                "or use FORCE=1" % self.problem_text())
        self.measure_fine_all()
        self.forced = force
        self.user_choice = True
        self.set_enabled(True)
        missing = [n for n in self.names if self.store.has(n)
                   and self.steppers[n].reference() is None]
        msg = "phase correction enabled%s" % (" (FORCE)" if force else "")
        if missing:
            msg += " (waits for a valid motor angle: %s)" % ", ".join(missing)
        gcmd.respond_info(msg)

    cmd_DISABLE_help = ("Disable phase correction (calibration kept; "
                        "ALLOW_PRINT=1 allows it during a print)")

    def cmd_DISABLE(self, gcmd):
        self._not_in_background(gcmd)
        self.check_not_printing(gcmd, allow=True)
        self.user_choice = False
        self.set_enabled(False)
        self.forced = False
        gcmd.respond_info("phase correction disabled")

    MODES = {"calibrate": "calibration", "verify": "verification",
             "lut_calibrate": "lut", "live": "live", "direct_test": "direct",
             "joint_calibrate": "calibration", "shaketune": "shaketune",
             "wobblescope": "wobblescope", "trim": "trim"}

    def _measure(self, gcmd, module, cls):
        """Run a measurement; its module (numpy) is imported on demand.
        Its outcome is kept in last_run (status) for the panels."""
        run = {"mode": self.MODES.get(module, module),
               "started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "stepper": gcmd.get("STEPPER", None)}
        before = self.last_report
        self._not_in_background(gcmd)
        # before the link guard hold: a measurement refused during a print
        # must leave the print's guard as it is
        self.check_not_printing(gcmd, allow=(cls == "Trim"))
        self.run_warnings = []
        self.prompt_lines = []
        self.stop_request = False
        error = None
        self._measuring = True
        try:
            self.guard_hold()
            if self.broken:
                raise gcmd.error("phase_correction disabled: %s"
                                 % self.broken)
            try:
                mod = importlib.import_module("." + module, __name__)
            except ImportError as e:
                raise gcmd.error("phase correction measurements need numpy "
                                 "in the klippy environment (%s) - see "
                                 "docs/installation.md" % e)
            getattr(mod, cls)(self, gcmd).run()
        except Exception as e:
            error = str(e)
            raise
        finally:
            self.set_progress()
            self._measuring = False
            try:
                self.guard_release()
            except Exception:
                logging.exception("phase_correction: link guard")
                self._guard_failed()
            run.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                       ok=error is None, error=error,
                       stopped=bool(self.stop_request),
                       report=self.last_report
                       if self.last_report != before else None,
                       warnings=list(self.run_warnings))
            self.stop_request = False
            self.last_run = run
            self._end_prompt(run)

    def _end_prompt(self, run):
        if not self.end_prompt:
            return
        try:
            msgs = prompt.messages(run, self.prompt_lines, self.enabled)
            gcode = self.printer.lookup_object("gcode")
            for m in msgs:
                gcode.respond_raw("// " + m)
        except Exception:
            logging.exception("phase_correction: end-of-run prompt")

    cmd_PROMPT_help = ("Close the result pop-up; ACTION=verify|disable runs "
                       "that next (the pop-up's buttons)")

    def cmd_PROMPT(self, gcmd):
        action = gcmd.get("ACTION", "close").lower()
        if action not in ("close", "verify", "disable"):
            raise gcmd.error("ACTION must be close, verify or disable")
        gcmd.respond_raw("// action:prompt_end")
        if action != "close":
            self.printer.lookup_object("gcode").run_script_from_command(
                "PHASE_CORRECTION_" + action.upper())

    # first calibration guide (prompt.guide_messages) -----------------------
    def guide_plan(self):
        """Run times (minutes) and the motors, as the web panel estimates
        them: default speeds the toolhead limit allows x time per speed."""
        ss = self.speed_status() or {}
        try:
            vmax = self.toolhead.get_status(
                self.reactor.monotonic())["max_velocity"]
        except Exception:
            vmax = None
        lim = min(ss.get("max_speed") or 250.0, vmax or 1e9)
        guess = 0.7071 if "corexy" in str(self.kinematics_name) else 1.0
        out = {"motors": [" + ".join(self.group_of(n))
                          for n in self.names if self.is_leader(n)],
               "kinematics": self.kinematics_name}
        for t, key in (("calibration", "cal_min"), ("verify", "verify_min")):
            n = 0
            for d in (ss.get("defaults") or {}).values():
                un = d.get("un") or guess
                n += sum(1 for v in (ss.get(t) or d[t]) if v * un <= lim + 1e-9)
            sec = (ss.get("sec_per_speed") or {}).get(t, 30.0)
            out[key] = max(1.0, n * sec / 60.0)
        return out

    def guide_ready(self):
        """[(level, text)]: what keeps a calibration from starting
        ("block", the same as the web panel's toolbar) and what is worth a
        look ("warn"), from the live state; read-only."""
        out = []
        if self.broken:
            out.append(("block", "plugin disabled: %s" % self.broken))
        if self.progress is not None or self.background is not None:
            out.append(("block", "a measurement is running"))
        elif self.is_printing():
            out.append(("block", "printing or paused: finish the job first"))
        out.append(("ok", "numpy installed") if self.has_numpy else
                   ("block", "numpy missing in Klipper's Python environment:"
                             " install it, then restart Klipper"))
        if not self._accel_chips:
            out.append(("block", "no accelerometer in the configuration"))
        else:
            for n, a in self.accel_status().items():
                label = " + ".join(self.group_of(n))
                src = a.get("source") or ""
                if a.get("chip") and not a.get("found"):
                    out.append(("warn", "%s: accelerometer %s is not loaded"
                                % (label, a["chip"])))
                elif ", also " in src:
                    out.append(("warn", "%s: %s, chosen by the config order -"
                                " make sure it is on the part this motor "
                                "moves" % (label, a.get("chip"))))
                else:
                    out.append(("ok", "%s: accelerometer %s"
                                % (label, a.get("chip"))))
        homed = self.toolhead.get_status(
            self.reactor.monotonic()).get("homed_axes", "")
        missing = [a.upper() for a in "xyz" if a not in homed]
        out.append(("block", "Axes not homed: %s" % ", ".join(missing))
                   if missing else ("ok", "Axes homed"))
        for n, st in self.steppers.items():
            if st.reversed:
                out.append(("block", "%s: %s" % (n, st.REVERSED_TEXT)))
            elif st.stuck:
                out.append(("block", "%s: %s" % (n, st.stuck)))
        for note in self.group_notes:
            out.append(("warn", note))
        for n, d in self.profile_notes.items():
            out.append(("warn", "%s: %s" % (n, ", ".join(d))))
        if self.profile_error:
            out.append(("warn", "profile not loaded (%s); a calibration "
                        "writes a new one" % self.profile_error))
        elif self.store.has():
            out.append(("info", "a profile exists (saved %s); a calibration "
                        "replaces it and keeps it as the previous profile"
                        % (self.profile or {}).get("saved", "?")))
        return out

    cmd_GUIDE_help = ("First calibration guide as a pop-up (Mainsail, "
                      "Fluidd, KlipperScreen): [STEP=0-4]")

    def cmd_GUIDE(self, gcmd):
        action = gcmd.get("ACTION", "show").lower()
        gcode = self.printer.lookup_object("gcode")

        def show(lines):
            for m in lines:
                gcmd.respond_raw("// " + m)
        if action == "close":
            gcmd.respond_raw("// action:prompt_end")
        elif action == "show":
            show(prompt.guide_messages(
                gcmd.get_int("STEP", 0, minval=0,
                             maxval=prompt.GUIDE_STEPS - 1),
                self.guide_plan(), self.guide_ready()))
        elif action in ("home_ask", "calibrate_ask"):
            back = gcmd.get_int("FROM", prompt.GUIDE_STEPS - 1, minval=0,
                                maxval=prompt.GUIDE_STEPS - 1)
            show(prompt.guide_confirm(action[:-4], back))
        elif action == "home":
            back = gcmd.get_int("FROM", 3, minval=0,
                                maxval=prompt.GUIDE_STEPS - 1)
            gcmd.respond_raw("// action:prompt_end")
            # a pop-up opened before a print started can still be
            # confirmed: never home through a part
            if self.is_printing() or self.progress is not None or \
                    self.background is not None:
                raise gcmd.error("not homing: a print or a measurement "
                                 "is running")
            gcode.run_script_from_command("G28")
            show(prompt.guide_messages(back, self.guide_plan(),
                                       self.guide_ready()))
        elif action == "calibrate":
            gcmd.respond_raw("// action:prompt_end")
            why = [t for lvl, t in self.guide_ready() if lvl == "block"]
            if why:
                raise gcmd.error("calibration not started: %s" % why[0])
            gcode.run_script_from_command("PHASE_CORRECTION_CALIBRATE")
        else:
            raise gcmd.error("ACTION must be show, close, home_ask, home, "
                             "calibrate_ask or calibrate")

    cmd_CALIBRATE_help = ("Calibrate phase correction (moves the printer): "
                          "[STEPPER=] [SPEEDS=mm/s,..] [HARMONICS=1,2,..] "
                          "[MERGE=1 [SOURCE=]]")

    def cmd_CALIBRATE(self, gcmd):
        if gcmd.get_int("JOINT", 0) and gcmd.get_int("SPLIT", 0):
            raise gcmd.error("SPLIT=1 is not available with JOINT=1 yet")
        if gcmd.get_int("JOINT", 0) and gcmd.get_int("MERGE", 0):
            raise gcmd.error("MERGE=1 is not available with JOINT=1 yet")
        if gcmd.get_int("JOINT", 0) and self.harmonics_cfg:
            raise gcmd.error(
                "JOINT=1 cannot be combined with harmonics_<stepper> (%s): "
                "remove the override, or calibrate without JOINT" % ", ".join(
                    "harmonics_%s" % n.replace(" ", "_")
                    for n in sorted(self.harmonics_cfg)))
        if gcmd.get_int("JOINT", 0):     # experimental joint calibration
            self._measure(gcmd, "joint_calibrate", "JointCalibration")
            return
        self._measure(gcmd, "calibrate", "Calibration")

    cmd_CALIBRATE_LUT_help = ("Measure the static H4 offset for the "
                              "driver's microstep table (moves the printer; "
                              "probes the driver's tables and restores them, "
                              "nothing is saved): [STEPPER=] [SPEEDS=]")

    def cmd_CALIBRATE_LUT(self, gcmd):
        self._measure(gcmd, "lut_calibrate", "LutCalibration")

    cmd_DIRECT_TEST_help = ("Experimental TMC5160 direct mode bench test "
                            "(moves one motor): STEPPER= CONFIRM=1 "
                            "[CURRENT=0.5]")

    def cmd_DIRECT_TEST(self, gcmd):
        self._measure(gcmd, "direct_test", "DirectTest")

    cmd_VERIFY_help = ("Measure phase correction ON vs OFF (moves the printer): "
                       "[STEPPER=] [SPEEDS=] [REPEATS=3]")

    def cmd_VERIFY(self, gcmd):
        self._measure(gcmd, "verify", "Verification")

    cmd_TRIM_help = ("Scale the correction to the motor's error now, e.g. "
                     "after a heat soak (moves the printer, 2-4 min): "
                     "[STEPPER=] [SPEEDS=] [REPEATS=2] [ALLOW_PRINT=1 in "
                     "PRINT_START] | GAIN=0.95 | RESET=1")

    def cmd_TRIM(self, gcmd):
        names = self._trim_names(gcmd)
        gain = 1.0 if gcmd.get_int("RESET", 0) else gcmd.get_float(
            "GAIN", None, minval=TRIM_MIN, maxval=TRIM_MAX)
        if gain is not None:
            # by hand / from a macro (e.g. a temperature slope), also while
            # printing: no wait for the motion queue, the tables change at
            # the next step generation
            if gain != 1.0 and gcmd.get("STEPPER", None) is None:
                names = [n for n in names if self.store.has(n)]
                if not names:
                    raise gcmd.error("phase correction: no calibrated motor "
                                     "to trim")
            # joint tables with a list per motor configured: not touched
            # (RESET=1 only takes a gain away)
            why = self.joint_write(names, whole=True) \
                if gain != 1.0 else None
            if why:
                raise gcmd.error(why)
            # every motor first: a group changes together or not at all
            for n in names:
                self.store.check_trim(n, gain)
            for n in names:
                self.set_trim(n, gain, defer=True)
            gcmd.respond_info("phase correction trim x%.3f: %s"
                              % (gain, ", ".join(names)))
            return
        self._measure(gcmd, "trim", "Trim")

    def _trim_names(self, gcmd):
        st = gcmd.get("STEPPER", None)
        if st is None:
            return list(self.names)
        group = [g for g in self.groups if st in g]
        if not group:
            raise gcmd.error("STEPPER=%s is not a corrected stepper" % st)
        return list(group[0])

    cmd_SHAKETUNE_help = ("OFF/ON comparison with Shake&Tune's vibrations "
                          "profile (moves the printer, ~1 h): [PAIRS=2] "
                          "[WARMUP=1] [ESTIMATE=1] [MAX_SPEED=200] ...")

    def cmd_SHAKETUNE(self, gcmd):
        self._measure(gcmd, "shaketune", "ShakeTuneComparison")

    cmd_WOBBLESCOPE_help = ("OFF/ON comparison with Wobblescope's vibrations "
                            "test (moves the printer, ~1 h; runs in the "
                            "background): [PAIRS=2] [WARMUP=1] "
                            "[ANGULAR_STEP=0|45|22.5|15] [CHIP=] [ESTIMATE=1] ...")

    def cmd_WOBBLESCOPE(self, gcmd):
        # not _measure(): the command returns while the comparison runs
        # (Wobblescope moves the printer through the G-code queue); the
        # worker sets last_run when it ends
        self._not_in_background(gcmd)
        if self.broken:
            raise gcmd.error("phase_correction disabled: %s" % self.broken)
        from . import wobblescope
        self.run_warnings = []
        wobblescope.WobblescopeComparison(self, gcmd).run()

    cmd_VIBRATION_TEST_help = ("OFF/ON vibration comparison with the "
                               "configured tool (vibration_test: auto, "
                               "shaketune, wobblescope): [TOOL=] and the "
                               "options of SHAKETUNE / WOBBLESCOPE")

    def vibration_tools(self):
        """{"shaketune"|"wobblescope": {"ok", "why", ...}}; quick, moves
        nothing (Wobblescope: one local HTTP request)."""
        from . import shaketune, wobblescope
        why = shaketune.unavailable(self.printer)
        return {"shaketune": {"ok": why is None, "why": why},
                "wobblescope": wobblescope.probe(
                    getattr(self, "wobblescope_url", None) or wobblescope.API,
                    reactor=self.reactor)}

    def cmd_VIBRATION_TEST(self, gcmd):
        tool = gcmd.get("TOOL", self.vibration_test).strip().lower()
        if tool not in settings.VIBRATION_TOOLS:
            raise gcmd.error("TOOL: one of %s"
                             % ", ".join(settings.VIBRATION_TOOLS))
        if tool == "auto":
            tools = self.vibration_tools()
            tool = settings.pick_vibration_tool("auto", tools)
            if tool is None:
                raise gcmd.error(
                    "no vibration test tool: Shake&Tune: %s; Wobblescope: %s"
                    % (tools["shaketune"]["why"],
                       tools["wobblescope"]["why"]))
            gcmd.respond_info("vibration test: %s (automatic choice)"
                              % ("Wobblescope" if tool == "wobblescope"
                                 else "Shake&Tune"))
        if tool == "shaketune" and gcmd.get_float("ANGULAR_STEP", 0.0):
            raise gcmd.error("ANGULAR_STEP is a Wobblescope option")
        if tool == "wobblescope":
            self.cmd_WOBBLESCOPE(gcmd)
        else:
            self.cmd_SHAKETUNE(gcmd)

    def _handle_vibration_test(self, web_request):
        """The panel's dialog: the setting, which tools work (and why
        not), the automatic choice and one run's duration at the
        defaults."""
        from . import shaketune, wobblescope
        tools = self.vibration_tools()
        ws = {k: d for k, _, d in wobblescope.PARAMS}
        web_request.send(plain({
            "setting": self.vibration_test,
            "tools": tools,
            "auto": settings.pick_vibration_tool("auto", tools),
            "run_s": {
                "shaketune": round(shaketune.run_seconds(
                    dict(shaketune.PARAMS))),
                "wobblescope": {"%g" % a: round(wobblescope.run_seconds(
                    ws, a)) for a in wobblescope.ANGULAR_STEPS}}}))

    cmd_STOP_help = ("Stop the running measurement before its next point "
                     "(a Wobblescope comparison after the running test)")

    def cmd_STOP(self, gcmd):
        if not self.progress:
            gcmd.respond_info("no phase correction measurement is running")
            return
        self.stop_request = True
        gcmd.respond_info("phase correction %s: stopping after %s" % (
            self.progress.get("mode", ""), "the running test"
            if self.background is not None else "this point"))

    cmd_LIVE_help = ("Live view of the motor harmonics, correction off/on "
                     "in turns (moves the printer): [STEPPER=] [SPEED=40] "
                     "[STROKES=24] [SWITCH=2] [MODE=alternate|off|on]")

    def cmd_LIVE(self, gcmd):
        self._measure(gcmd, "live", "LiveView")

    def _handle_stop(self, web_request):
        """Stop the running measurement before its next point (live view:
        after the current stroke).  A calibration keeps the previous
        tables, a verification restores the correction state."""
        running = bool(self.progress)
        if running:
            self.stop_request = True
        web_request.send(plain({"stopping": running,
                                "mode": (self.progress or {}).get("mode")}))

    cmd_RESTORE_help = ("Swap the profile with the previous one "
                        "(profile.prev.json, kept by every calibration / "
                        "SAVE that changed the tables)")

    def cmd_RESTORE(self, gcmd):
        self.check_not_printing(gcmd)
        prev = profiles.previous_path(self.profile_path)
        if not os.path.exists(prev):
            raise gcmd.error("no previous profile (%s)" % prev)
        self.idle()
        # files first (each step atomic, undone on failure), then memory:
        # a failure leaves files and memory as they were
        try:
            new = profiles.read(prev)
            profiles.parse(new, self.names, self.harmonics)
            cur = profiles.read(self.profile_path) \
                if os.path.exists(self.profile_path) else None
        except ProfileError as e:
            raise gcmd.error("previous profile not loaded (current tables "
                             "kept): %s" % e)
        try:
            profiles.swap_files(self.profile_path, prev, cur, new)
        except ProfileError as e:
            raise gcmd.error("profile not restored (files and tables "
                             "unchanged): %s" % e)
        try:
            self._load_profile()
        except ProfileError as e:
            try:
                profiles.swap_files(self.profile_path, prev, new, cur)
                undo = "files swapped back"
            except ProfileError as e2:
                undo = "files NOT swapped back (%s)" % e2
            raise gcmd.error("profile not restored, current tables kept "
                             "(%s; %s)" % (e, undo))
        self.check_profile()
        self.idle()
        msg = "restored the profile saved %s" % (
            (self.profile or {}).get("saved") or "?")
        if os.path.exists(prev):
            msg += "; the replaced one is now the previous profile " \
                   "(RESTORE again swaps back)"
        if self.profile_problems:
            msg += " - profile mismatch, correction off for %s" \
                % self.problem_text()
        gcmd.respond_info(msg)

    def set_live(self, live):
        self.live = live

    def _handle_settings(self, web_request):
        values = web_request.get_dict("set", {})
        reset = web_request.get("reset", [])
        if reset is not True and not isinstance(reset, list):
            raise web_request.error("reset: a list of settings or true")
        try:
            changed = self.change_settings(values, reset)
        except settings.SettingsError as e:
            raise web_request.error(str(e))
        if changed:
            self._respond("phase correction settings changed (panel): %s"
                          % ", ".join(changed))
        web_request.send(plain({"changed": changed,
                                "settings": self.settings_status()}))

    cmd_SETTINGS_help = ("Measurement settings (as the web panel's Settings "
                         "tab): list them, or <OPTION>=<value> / "
                         "<OPTION>=default / RESET=1")

    def cmd_SETTINGS(self, gcmd):
        params = gcmd.get_command_parameters()
        values, reset = {}, []
        for k, v in params.items():
            key = k.lower()
            if key == "reset":
                if v.strip() not in ("0", ""):
                    reset = True
                continue
            if key not in settings.SCHEMA:
                raise gcmd.error("unknown setting %s (one of: %s)" % (
                    k, ", ".join(sorted(x.upper() for x in settings.SCHEMA))))
            if v.strip().lower() == "default":
                if reset is not True:
                    reset.append(key)
            else:
                values[key] = v
        if values or reset:
            try:
                changed = self.change_settings(values, reset)
            except settings.SettingsError as e:
                raise gcmd.error(str(e))
            gcmd.respond_info("changed: %s" % (", ".join(changed) or
                                               "nothing"))
        lines = ["phase correction measurement settings (panel > "
                 "printer.cfg > default; saved in %s):" % self.settings_path]
        for key in sorted(settings.SCHEMA):
            v = self.settings_values[key]
            lines.append("  %s = %s  (%s)" % (
                key, "auto" if v is None or v == {} else
                ", ".join("%g" % x for x in v) if isinstance(v, list)
                else ", ".join("%s=%s" % kv for kv in sorted(v.items()))
                if isinstance(v, dict) else v, self.settings_sources[key]))
        lines.append("accelerometers now: " + "; ".join(
            "%s %s (%s)" % (n, a["chip"] or "none", a["source"])
            for n, a in self.accel_status().items()))
        if self.settings_problem:
            lines.append("  note: %s" % self.settings_problem)
        gcmd.respond_info("\n".join(lines))

    cmd_LOAD_help = "Load a calibration profile (FILE= optional)"

    def cmd_LOAD(self, gcmd):
        self.check_not_printing(gcmd)
        self.idle()
        try:
            f = gcmd.get("FILE", None)
            self._load_profile(path=self.resolve_file(f) if f else None,
                               keep_missing=True)
        except ProfileError as e:
            raise gcmd.error("profile not loaded (previous tables kept): %s"
                             % e)
        self.check_profile()
        self.idle()
        if self.profile_problems:
            gcmd.respond_info("loaded - profile mismatch, correction off for "
                              "%s" % self.problem_text())
        else:
            gcmd.respond_info("loaded")

    cmd_SAVE_help = ("Save current tables to the profile file (ADOPT=1: "
                     "accept the current driver setup for them)")

    def cmd_SAVE(self, gcmd):
        adopted = []
        adopt = gcmd.get_int("ADOPT", 0)
        if adopt:
            # adopting can admit a motor that was excluded: switch at a
            # standstill, not in the middle of a print
            self.check_not_printing(gcmd)
            self.idle()
            # explicit user decision: the tables stay valid for the setup
            # that is configured now (e.g. after a harmless config change)
            now = time.strftime("%Y-%m-%d %H:%M:%S")
            for n in self.names:
                if self.store.has(n):
                    self.store.adopt(n, self.steppers[n].fingerprint(), now,
                                     self._adopt_offset(n))
                    adopted.append(n)
        path = self.save_profile()
        if adopt:
            self.check_profile()
            self.idle()
        msg = "saved %s" % path
        if adopted:
            msg += " (current driver setup adopted for %s)" % ", ".join(
                adopted)
        elif self.profile_problems:
            msg += " - still mismatched: %s (ADOPT=1 accepts the current " \
                   "setup)" % self.problem_text()
        gcmd.respond_info(msg)

    def resolve_file(self, name):
        """A file to read (REPORT=, LOAD FILE=, ARMS=file:): a name in
        results_dir, or an absolute path."""
        name = os.path.expanduser(name)
        if os.path.isabs(name):
            return name
        return os.path.join(self.results_dir, name)

    def output_file(self, name):
        """A file REFIT OUT= may write (profiles.output_path)."""
        return profiles.output_path(self.results_dir, name, (
            self.profile_path, profiles.previous_path(self.profile_path),
            self.settings_path))

    cmd_REFIT_help = ("Rebuild tables from a calibration report with another "
                      "model (REPORT= MODEL=table|static, OUT= writes a "
                      "profile file instead of applying)")

    def cmd_REFIT(self, gcmd):
        model = gcmd.get("MODEL", "static").lower()
        if model not in models.MODELS:
            raise gcmd.error("MODEL must be one of %s"
                             % ", ".join(models.MODELS))
        path = self.resolve_file(gcmd.get("REPORT"))
        names = self.get_names(gcmd)
        outfile = gcmd.get("OUT", None)
        # tables of a JOINT=1 calibration are not replaced one motor or
        # some harmonics at a time
        why = self.joint_write(names)
        if why:
            raise gcmd.error("refit: %s" % why)
        try:
            res, notes = tables.refit(self.store, profiles.read(path), model,
                                      names)
        except ProfileError as e:
            raise gcmd.error("refit: %s" % e)
        lines = []
        for n, nt in notes.items():
            lines += ["%s H%d%s: %s" % (n, h, "+" if d else "-", t)
                      for (h, d), t in sorted(nt.items())]
        if outfile:
            try:
                outfile = self.output_file(outfile)
            except ValueError as e:
                raise gcmd.error(str(e))
            data = profiles.build(
                list(res), self.harmonics,
                {n: t for n, (t, _) in res.items()},
                {n: p for n, (_, p) in res.items()},
                {"refit": os.path.basename(path)}, self._override_sets())
            try:
                profiles.write_atomic(outfile, data)
            except ProfileError as e:
                raise gcmd.error(str(e))
            lines.append("written %s (use as a VERIFY arm: ARMS=off,on,"
                         "file:%s)" % (outfile, os.path.basename(outfile)))
        else:
            self.check_not_printing(gcmd)
            self.idle()
            for n, (t, prov) in res.items():
                self.store.replace(n, t, prov)
            self.check_profile()
            self.idle()
            lines.append("applied to %s (not saved - PHASE_CORRECTION_SAVE)%s"
                         % (", ".join(res), "; profile mismatch: "
                            + self.problem_text()
                            if self.profile_problems else ""))
        gcmd.respond_info("\n".join(lines))

    cmd_CLEAR_help = "Clear tables of STEPPER= (or all) - not saved"

    def cmd_CLEAR(self, gcmd):
        self.check_not_printing(gcmd)
        self.idle()
        names = self.get_names(gcmd)
        # tables of a JOINT=1 calibration go as a whole: every motor of
        # it (one motor's part alone corrects something else)
        # ... and their motor groups, and what those belong to: until
        # nothing more comes in
        more, todo = [], list(names)
        while todo:
            n = todo.pop()
            for o in self.joint_unit(n) or ():
                new = [m for m in self.group_of(o)
                       if m not in names and m not in more]
                more += new
                todo += new
        joint = [n for n in names + more if self.joint_unit(n) is not None]
        for n in names + more:
            self.store.clear(n)
        # nothing of a cleared joint entry is kept by the next save
        self._forget_profile(names + more if self.harmonics_cfg else joint)
        self.check_profile()
        self.idle()
        gcmd.respond_info("cleared" + (
            " %s, and with %s: %s (tables of the same JOINT=1 calibration)"
            % (", ".join(names), "them" if len(names) > 1 else "it",
               ", ".join(more)) if more else ""))

    # debug commands ----------------------------------------------------------
    def _dbg_args(self, gcmd):
        self.check_not_printing(gcmd)
        n = gcmd.get("STEPPER")
        n = "stepper " + n if ("stepper " + n) in self.names else n
        if n not in self.names:
            raise gcmd.error("Unknown phase correction stepper %s" % n)
        dirs = {"POS": (1,), "NEG": (0,), "BOTH": (0, 1)}.get(
            gcmd.get("DIR", "BOTH").upper())
        if dirs is None:
            raise gcmd.error("DIR must be POS, NEG or BOTH")
        h = gcmd.get_int("H")
        if h not in self.harmonics_of(n):
            raise gcmd.error("H must be one of %s (the harmonics of %s)"
                             % (self.harmonics_of(n), n))
        return n, dirs, h

    cmd_SET_help = "Debug: constant STEPPER= DIR= H= MAG=<rad> PHA=<rad>"

    def cmd_SET(self, gcmd):
        n, dirs, h = self._dbg_args(gcmd)
        mag = gcmd.get_float("MAG", minval=0.0, maxval=MAX_TOTAL_MAG)
        pha = gcmd.get_float("PHA", 0.0, minval=-100.0, maxval=100.0)
        self.idle()
        self.store.set_by_hand(n, dirs, h,
                               [(0.0, mag, pha)] if mag > 0 else [])
        self.check_profile()
        self.idle()

    cmd_TABLE_help = ("Debug: STEPPER= DIR= H= SPEEDS=.. MAGS=.. PHAS=.. "
                      "| CLEAR=1")

    def cmd_TABLE(self, gcmd):
        n, dirs, h = self._dbg_args(gcmd)
        if gcmd.get_int("CLEAR", 0):
            pts = []
        else:
            def fl(key):
                try:
                    return [float(x) for x in gcmd.get(key).split(",") if x]
                except ValueError:
                    raise gcmd.error("%s: comma separated numbers" % key)
            v, m, p = fl("SPEEDS"), fl("MAGS"), fl("PHAS")
            if not (len(v) == len(m) == len(p)) or not 1 <= len(v) <= NSPD:
                raise gcmd.error("SPEEDS/MAGS/PHAS: 1..%d equal lists" % NSPD)
            pts = list(zip(v, m, p))
        self.idle()
        self.store.set_by_hand(n, dirs, h, pts)
        self.check_profile()
        self.idle()

    cmd_REF_help = "Debug (batch tests): STEPPER= MSCNT= fixed reference"

    def cmd_REF(self, gcmd):
        n = gcmd.get("STEPPER")
        n = "stepper " + n if ("stepper " + n) in self.names else n
        if n not in self.names:
            raise gcmd.error("Unknown phase correction stepper %s" % n)
        self.check_not_printing(gcmd)
        self.idle()
        st = self.steppers[n]
        st.debug_ref = (st.stepper.get_mcu_position(),
                        gcmd.get_int("MSCNT", minval=0, maxval=1023))
        self.idle()

    # live progress (web panel / Mainsail) ---------------------------------
    RECENT_MAX = 96

    def set_progress(self, **kw):
        self.progress = dict(kw) if kw else None
        msg = None
        if kw:
            eta = kw.get("eta")
            msg = "Phase correction %s: %s %d/%d" % (
                kw.get("mode", ""), kw.get("stepper", ""),
                kw.get("index", 0), kw.get("total", 0))
            if kw.get("speed"):
                msg += " %.0f mm/s" % kw["speed"]
            if eta is not None:
                msg += ", %d:%02d left" % (int(eta) // 60, int(eta) % 60)
        self._display_message(msg)

    def push_recent(self, item):
        self.recent = (self.recent + [item])[-self.RECENT_MAX:]

    def clear_recent(self):
        self.recent = []

    def _display_message(self, msg):
        ds = self.printer.lookup_object("display_status", None)
        if ds is not None and hasattr(ds, "message"):
            ds.message = msg

    def meta(self):
        args = self.printer.get_start_args()
        kin = None
        if self.toolhead is not None:
            kin = type(self.toolhead.get_kinematics()).__module__.split(".")[-1]
        steppers = {}
        for n, st in self.steppers.items():
            fp = st.fingerprint()
            fp["period_mm"] = round(st.period(), 4)
            g = self.trim_gain(n)
            if g != 1.0:
                # the tables ran scaled (TRIM); tables_id names the
                # unscaled tables
                fp["trim"] = round(g, 4)
            steppers[n] = fp
        return {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "plugin": VERSION,
                "software": args.get("software_version"),
                "firmware": core.FIRMWARE,
                "step_history": self.step_history,
                "kinematics": kin, "harmonics": self.harmonics,
                # per motor (harmonics_<stepper>; else the list above)
                "motor_harmonics": {n: self.harmonics_of(n)
                                    for n in self.names},
                "steppers": steppers}

    def get_status(self, eventtime):
        # plain(): no numpy values towards webhooks (msgspec refuses them)
        return plain(self._status())

    def _status(self):
        root, rel = self.results_root
        return {"version": VERSION,
                "enabled": self.enabled,
                "active": {n: st.attached for n, st in self.steppers.items()},
                "steppers": list(self.names),
                "harmonics": list(self.harmonics),
                # per stepper: harmonics, or its group's harmonics_<leader>
                "motor_harmonics": {n: self.harmonics_of(n)
                                    for n in self.names},
                "calibrating": self.calibrating,
                "groups": {g[0]: list(g) for g in self.groups if len(g) > 1},
                "trim": {n: round(self.trim_gain(n), 4) for n in self.names
                         if self.trim_gain(n) != 1.0},
                "group_notes": list(self.group_notes),
                "profile": self.profile_path,
                "profile_ok": not self.profile_problems,
                "profile_problems": {n: list(v) for n, v in
                                     self.profile_problems.items()},
                "profile_notes": {n: list(v) for n, v in
                                  self.profile_notes.items()},
                "profile_error": self.profile_error,
                "forced": self.forced,
                "models": {n: (self.store.provenance[n] or {}).get("model")
                           for n in self.names},
                "capabilities": self.caps,
                "reversed": [n for n, st in self.steppers.items()
                             if st.reversed],
                "stuck": {n: st.stuck for n, st in self.steppers.items()
                          if st.stuck},
                "saved": (self.profile or {}).get("saved"),
                "broken": self.broken,
                "link": self.guard.status() if self.guard else {},
                "progress": self.progress,
                "recent": self.recent,
                "live": self.live,
                "last_report": self.last_report,
                "last_run": self.last_run,
                "tables_id": self.tables_ids(),
                "tables_id_profile": self.status_profile_ids(),
                # the calibration session each motor's tables come from
                # (the report MERGE=1 merges into), or None
                "sources": {n: (self.store.provenance.get(n) or {}).get(
                    "source") for n in self.names},
                # per motor (group leader): what its tables are and
                # whether MERGE=1 / SPLIT=1 are possible (the panel's
                # Calibrate dialog)
                "calibrate": self.calibrate_status(),
                "previous": self.previous_status(),
                "checks": {"numpy": self.has_numpy,
                           "accelerometer": bool(self._accel_chips),
                           "accel": self.accel_status(),
                           "auto_enable": self.auto_enable},
                "results_root": root,
                "results_path": rel,
                "plots": plots.status(),
                "speeds": self.speed_status(),
                "settings": self.settings_status()}

    def calibrate_status(self):
        """{leader: {"tables": "none" / "single" / "shared" / "split" /
        "joint", "merge": None or why MERGE=1 would be refused, and for a
        group "split": None or why SPLIT=1 would be}} - the commands' own
        rules (merge.refusal, split_calibrate.check), so a panel can
        offer what will run instead of letting the command fail.  Cheap
        (polled): the merge part looks for the report without reading it
        (the command checks its contents: harmonics, measuring setup);
        the split part depends on the configuration only and is worked
        out once after connect."""
        from . import merge
        if self._split_status is None and self.steppers:
            out = {}
            try:
                from . import split_calibrate
                frames = self.group_frames()
                for g in self.groups:
                    if len(g) > 1:
                        out[g[0]] = split_calibrate.possible(
                            self, g, frames, self._alone.get(g[0], True))
            except ImportError:
                # no numpy: nothing can be measured (checks.numpy)
                out = {g[0]: "numpy is missing" for g in self.groups
                       if len(g) > 1}
            except Exception:
                # the status must not fail (Klipper shuts down): unknown,
                # the command decides
                logging.exception("phase_correction: split status")
                out = {}
            self._split_status = out
        res = {}
        for g in self.groups:
            res[g[0]] = merge.group_status(self, g)
            if len(g) > 1:
                res[g[0]]["split"] = (self._split_status or {}).get(g[0])
        return res

    def speed_status(self):
        """Measuring speeds for the panels: what the config sets (motor
        mm/s, None = default), per motor the defaults and the toolhead
        speed per motor speed while that motor runs alone ("un"), the
        toolhead speed limit and the measured time per speed.  Computed
        once after connect; the inputs only change on restart."""
        if self._speed_status is not None or not self.steppers:
            return self._speed_status
        uns = self._motor_speed_factors()
        defaults = {}
        for n, st in self.steppers.items():
            if not self.is_leader(n):
                continue        # a group is measured once, by its leader
            per = st.period()
            defaults[n] = {
                "calibration": speeds.default_speeds(per, speeds.CAL_FE),
                "verify": speeds.default_speeds(per, speeds.VER_FE),
                "period_mm": round(per, 4), "un": uns.get(n)}
        self._speed_status = {
            "calibration": self.cal_cfg["speeds"],
            "verify": self.cal_cfg["verify_speeds"],
            "max_speed": self.cal_cfg["max_speed"],
            "max_points": speeds.MAX_SPEEDS,
            "merge": True,      # CALIBRATE MERGE=1 (the panel's button)
            "kinematics": self.kinematics_name,
            "sec_per_speed": {
                "calibration": speeds.CAL_SEC_PER_SPEED,
                # a pair with SPLIT=1 (an estimate)
                "split": speeds.SPLIT_SEC_PER_SPEED,
                # default VERIFY: 2 directions x 2 arms x 3 repeats
                "verify": round(12 * speeds.VER_SEC_PER_RUN, 1)},
            "defaults": defaults}
        return self._speed_status

    def _motor_speed_factors(self):
        """{stepper: toolhead mm/s per motor mm/s} from the kinematics (the
        same solution the measurements use); {} without numpy."""
        try:
            from .measure import motor_vector
        except ImportError:
            return {}
        st = self.toolhead.get_status(self.reactor.monotonic())
        lo, hi = st["axis_minimum"], st["axis_maximum"]
        center = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        kin = self.toolhead.get_kinematics()
        out = {}
        for n in self.names:
            try:
                u = motor_vector(kin, n, center)
            except ValueError:
                continue
            out[n] = round(float(sum(x * x for x in u[:2]) ** 0.5), 4)
        return out


def load_config(config):
    return PhaseCorrection(config)
