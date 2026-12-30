"""Synthetic API checks for the two builds. No benchmark files or robot commands."""
from pathlib import Path
import ctypes as ct
import numpy as np

ROOT = Path(__file__).resolve().parent
PTR = ct.c_void_p
INT = ct.c_int


def library(name, tiny):
    suffix = "-compact" if tiny else ""
    return ct.CDLL(str(ROOT / "build" / (name + suffix + ".so")))


def invoke(fn, *items):
    data = []
    types = []
    for item in items:
        if isinstance(item, np.ndarray):
            assert item.flags.c_contiguous and item.dtype in (np.float32, np.float64)
            data.append(item.ctypes.data)
            types.append(PTR)
        elif isinstance(item, ct.c_void_p):
            data.append(item)
            types.append(PTR)
        else:
            data.append(item)
            types.append(INT)
    fn.argtypes = types
    fn.restype = INT
    return fn(*data)


def query(name, dim):
    lib = library(name, False)
    lo, hi = np.empty((2, dim), "f")
    lib.bounds.argtypes, lib.bounds.restype = (PTR, PTR), None
    lib.bounds(lo.ctypes.data, hi.ctypes.data)
    empty = np.empty((0, 15), "f")
    rng = np.random.default_rng(43)
    for _ in range(256):
        a = rng.uniform(lo, hi).astype("f")
        b = np.clip(a+.01, lo, hi)
        if not all(invoke(lib.valid, v, empty, 0) for v in (a, b)):
            continue
        def get(which, tiny):
            cpu = library(which, tiny)
            out = np.empty((8192, dim), "f")
            if which == "load":
                n = invoke(cpu.query, 387, a, b, empty, 0, 0, 200000, len(out), out)
            else:
                n = invoke(cpu.plan, 1, a, b, 1, empty, 0, len(out), out, np.zeros(6))
            if n <= 0:
                return None
            np.testing.assert_allclose(out[0], a, atol=1e-5)
            np.testing.assert_allclose(out[n-1], b, atol=1e-5)
            return out[:n]
        if dim == 14 and get("load", False) is None:
            continue
        for kind in ([name] if dim == 7 else [name, "load"]):
            base = get(kind, False)
            assert base is not None, kind
            np.testing.assert_array_equal(base, get(kind, True))
            print(kind, len(base), "waypoints match", flush=True)
        return
    raise AssertionError("No feasible synthetic case")


def pace():
    import mujoco as mj
    body = '<body><joint type="hinge"/><geom type="sphere" size=".03" mass="1"/></body>'
    m = mj.MjModel.from_xml_string("<mujoco><worldbody>"+body*14+"</worldbody></mujoco>")
    s = np.linspace(0., 1., 7)
    v = np.ones((len(s), 14))
    limits = np.ones(14)
    def run(tiny):
        d = mj.MjData(m)
        out = np.zeros(len(s))
        status = invoke(library("pace", tiny).pace, PTR(m._address), PTR(d._address), len(s),
                        s, s[:,None]*v, v, np.zeros_like(v), limits, limits, limits, out)
        assert status == 0 and np.isfinite(out).all() and np.max(out) > 0
        return out
    np.testing.assert_array_equal(run(False), run(True))
    print("pace squared speeds match")


if __name__ == "__main__":
    query("panda", 7)
    query("baxter", 14)
    if (ROOT/"build/pace-compact.so").exists():
        pace()
