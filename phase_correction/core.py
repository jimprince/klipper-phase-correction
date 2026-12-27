# Build and load the phase_sk C helper next to the Kalico/Klipper chelper
#
# The helper is compiled against the installed chelper headers (itersolve.h,
# trapq.h) and loaded into chelper's FFI instance so that the
# 'struct stepper_kinematics *' pointers are interchangeable.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import hashlib
import logging
import os
import re
import shutil
import subprocess

try:
    from klippy import chelper      # Kalico (klippy is a package)
    FIRMWARE = "Kalico"
except ImportError:
    import chelper                  # Klipper
    FIRMWARE = "Klipper"

HERE = os.path.dirname(os.path.realpath(__file__))
SRC = os.path.join(HERE, "phase_sk.c")
HEADERS = ("itersolve.h", "trapq.h", "list.h", "compiler.h")

DEFS = """
    struct stepper_kinematics *phase_sk_alloc(void);
    void phase_sk_free(struct stepper_kinematics *sk);
    void phase_sk_limits(int *maxh, int *nspd);
    double phase_sk_lookback(void);
    int phase_sk_presync(struct stepper_kinematics *sk);
    void phase_sk_attach(struct stepper_kinematics *sk
        , struct stepper_kinematics *inner);
    void phase_sk_detach(struct stepper_kinematics *sk);
    void phase_sk_peek(struct stepper_kinematics *in, struct trapq **tq
        , double *commanded_pos, double *pre_active, double *post_active);
    double phase_sk_pending(struct stepper_kinematics *sk);
    void phase_sk_set_mute(struct stepper_kinematics *sk, int mute);
    void phase_sk_set_params(struct stepper_kinematics *sk
        , double origin, double angle0, double k, double vmin, double vfull
        , double vfade0, double vfade1, double vband);
    int phase_sk_set_harmonics(struct stepper_kinematics *sk, int nh
        , int *h);
    int phase_sk_set_table(struct stepper_kinematics *sk, int dir, int slot
        , int n, double *v, double *mag_mm, double *pha);
"""

_cache = None


def _chelper_dir():
    return os.path.dirname(os.path.realpath(chelper.__file__))


def _fingerprint(incdir, defs):
    h = hashlib.sha256(" ".join(defs).encode())
    for path in [SRC] + [os.path.join(incdir, n) for n in HEADERS]:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _defines(incdir):
    """Adapt to the firmware's struct stepper_kinematics layout."""
    with open(os.path.join(incdir, "itersolve.h")) as f:
        text = f.read()
    m = re.search(r"struct stepper_kinematics\s*\{(.*?)\};", text, re.S)
    if m is None:
        raise RuntimeError("phase_correction: struct stepper_kinematics not "
                           "found in itersolve.h (unsupported firmware)")
    defs = []
    if re.search(r"struct\s+stepcompress\s*\*\s*sc\s*;", m.group(1)):
        defs.append("-DPS_SK_HAS_SC")       # Kalico
    return defs


def _lib_path(fp):
    # one binary per source+header fingerprint: Kalico and Klipper installs
    # sharing this checkout never overwrite each other's helper
    return os.path.join(HERE, "phase_sk-%s.so" % fp[:16])


def _build(incdir, defs, fp):
    lib = _lib_path(fp)
    # per-process temp name: two klippy instances may build at once
    tmp = "%s.%d.tmp" % (lib, os.getpid())
    # the same flags Klipper uses for its own chelper
    cmd = (["gcc", "-Wall", "-O2", "-shared", "-fPIC", "-flto",
            "-fwhole-program", "-fno-use-linker-plugin", "-I", incdir]
           + defs + ["-o", tmp, SRC, "-lm"])
    logging.info("phase_correction: building %s", lib)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("phase_correction: C build failed:\n%s"
                           % (res.stderr or res.stdout))
    os.replace(tmp, lib)
    return lib


def get_ffi():
    """Return (ffi, chelper_lib, phase_lib); builds the helper if needed."""
    global _cache
    if _cache is not None:
        return _cache
    ffi_main, ffi_lib = chelper.get_ffi()
    incdir = _chelper_dir()
    prebuilt = os.path.join(HERE, "phase_sk-prebuilt.so")
    if all(os.path.exists(os.path.join(incdir, n)) for n in HEADERS):
        defs = _defines(incdir)
        fp = _fingerprint(incdir, defs)
        lib = _lib_path(fp)
        if not os.path.exists(lib):
            if shutil.which("gcc") is None and os.path.exists(prebuilt):
                lib = prebuilt
            else:
                lib = _build(incdir, defs, fp)
        _remove_stale(lib)
    elif os.path.exists(prebuilt):
        lib = prebuilt
    else:
        raise RuntimeError(
            "phase_correction: chelper headers missing in %s and no %s found"
            % (incdir, prebuilt))
    try:
        ffi_main.cdef(DEFS)
    except Exception:
        # declared already: this module was imported again into the same
        # process (chelper's FFI instance lives on)
        ffi_main.cdef(DEFS, override=True)
    _cache = (ffi_main, ffi_lib, ffi_main.dlopen(lib))
    return _cache


def history_convention(flib):
    """Which step the firmware's step history (get_past_mcu_position)
    reports between two emitted steps: "last-edge" (the last step already
    emitted: mainline Klipper, Kalico main) or "nearest-edge" (up to the
    next step: Kalico bleeding-edge-v2, the tree with the high-precision
    step compression - its history reader rounds to the nearest step for
    every packet).  Checked against the real sources by
    tests/history_probe.py (nightly)."""
    try:
        getattr(flib, "stepcompress_hp_enable")
    except AttributeError:
        return "last-edge"
    return "nearest-edge"


def _remove_stale(keep):
    """Delete helpers of older sources/headers (each update through
    Moonraker would leave one).  Another firmware sharing this checkout
    rebuilds its own at its next start."""
    for name in os.listdir(HERE):
        path = os.path.join(HERE, name)
        if re.match(r"phase_sk-[0-9a-f]+\.so$", name) and path != keep:
            try:
                os.remove(path)
            except OSError:
                pass
