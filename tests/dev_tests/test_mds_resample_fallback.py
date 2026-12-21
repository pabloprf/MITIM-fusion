"""
test_mds_resample_fallback.py
=============================
MDSFetcher (shared by the DIII-D and C-Mod fetchers) resamples long traces on the server before transfer.
On some long raw nodes that server resample fails: it returns a scalar, or raises ("bad resample signal in").
The fetcher must then read the full record and block-average it locally, and it must never store real data
as a cached "no data" miss. A node that is really scalar is still a miss, cached with its reason.

A fake MDSplus connection stands in for the server (synthetic data, no network).

Run as:

    python tests/dev_tests/test_mds_resample_fallback.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

mitim_root = Path(__file__).resolve().parents[2] / "src"
if str(mitim_root) not in sys.path:
    sys.path.insert(0, str(mitim_root))

from mitim_tools.experiment_tools.MDStools import MDSFetcher

N_RAW = 51000
NODES = {
    r"\TREE::LONG": (np.linspace(0.0, 1.0, N_RAW), np.linspace(-1500.0, 7500.0, N_RAW)),
    r"\TREE::SCALAR": (np.array([0.0]), np.array([0.0])),
}


class Data:
    """mdsthin wraps every result in a Data object with .data()."""

    def __init__(self, value):
        self.value = value

    def data(self):
        return self.value


class FakeServer:
    """Evaluates the few TDI expressions MDSFetcher sends; `resample` behaves as `mode` says."""

    def __init__(self, mode):
        self.mode, self.s, self.calls = mode, None, []

    def openTree(self, tree, shot):
        pass

    def get(self, expr):
        self.calls.append(expr)
        data, time_ = self.s if self.s is not None else (None, None)
        if expr.startswith("_s = resample"):
            if self.mode == "raise":
                raise RuntimeError("%TDI-E-TdiINVCLADSC, bad resample signal in")
            if self.mode == "scalar":
                self.s = (np.array([0.0]), np.array([0.0]))
            else:
                k = int(np.ceil(data.size / 4000))
                self.s = (data[::k], time_[::k])
            return None
        if expr.startswith("_s = "):
            self.s = NODES[expr[5:]]
            return None
        return Data({"size(_s)": data.size if data is not None else 0, "minval(dim_of(_s))": time_.min(),
                "maxval(dim_of(_s))": time_.max(), "_s": data, "dim_of(_s,0)": time_, "units(_s)": "Torr"}[expr])


def _fetcher(mode):
    cache = Path(tempfile.mkdtemp())
    server = FakeServer(mode)
    connection = type("Conn", (), {"conn": server, "close": lambda self: None})()
    return MDSFetcher(1, connection=connection, max_points=4000, cache_dir=cache), server, cache


def _cached_misses(cache):
    return [f for f in cache.glob("*.npz") if "nodata" in np.load(f).files]


def test_failed_resample_falls_back_to_full_read():
    for mode in ("scalar", "raise"):
        f, server, cache = _fetcher(mode)
        sig = f.fetch_signal(r"\TREE::LONG", name="gauge")
        assert 1000 < sig.data.size <= 4000, (mode, sig.data.size)
        assert abs(sig.data.mean() - 0.5) < 1e-3 and sig.time[0] < -1400 and sig.time[-1] > 7400, mode
        assert np.all(np.diff(sig.time) > 0), mode
        assert not _cached_misses(cache) and len(list(cache.glob("*.npz"))) == 1, mode
        # the second fetch is served from the cache, no server call
        n = len(server.calls)
        assert f.fetch_signal(r"\TREE::LONG", name="gauge").data.size == sig.data.size and len(server.calls) == n
        shutil.rmtree(cache)
    print("PASS test_failed_resample_falls_back_to_full_read")


def test_working_resample_is_used():
    f, server, cache = _fetcher("ok")
    sig = f.fetch_signal(r"\TREE::LONG", name="gauge")
    assert sig.data.size <= 4000 and server.calls.count(r"_s = \TREE::LONG") == 1, server.calls
    shutil.rmtree(cache)
    print("PASS test_working_resample_is_used")


def test_scalar_node_is_a_miss_with_its_reason():
    f, server, cache = _fetcher("ok")
    try:
        f.fetch_signal(r"\TREE::SCALAR", name="absent")
        raise AssertionError("a scalar node must raise")
    except ValueError as e:
        assert "no data" in str(e), e
    misses = _cached_misses(cache)
    assert len(misses) == 1 and "scalar or empty" in str(np.load(misses[0])["source"]), misses
    shutil.rmtree(cache)
    print("PASS test_scalar_node_is_a_miss_with_its_reason")


if __name__ == "__main__":
    test_failed_resample_falls_back_to_full_read()
    test_working_resample_is_used()
    test_scalar_node_is_a_miss_with_its_reason()
    print("\nALL TESTS PASSED")
