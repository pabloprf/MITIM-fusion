"""
test_cgyro_read_glitches.py
===========================
Two write glitches of a CGYRO run folder, handled by the reader (CGYROoutput) and the cost guard
(templates/gk_control/cgyro_guard.py) alike:

1. bin.cgyro.ky_cflux records that are exactly zero while bin.cgyro.ky_flux of the same output is not
   (seen intermittently on large grids). pygacode reads ky_cflux when gamma_e != 0 and n_n > 1, so the
   time averages were biased low; those outputs are now read from ky_flux, with a warning.
2. out.cgyro.time rows whose t does not advance (two jobs resumed in the same folder each appended their
   rows while the binaries got one record per output). Each time is now read once.

All files are synthetic. Run as:

    python tests/dev_tests/test_cgyro_read_glitches.py
"""

from __future__ import annotations

import array
import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

root = Path(__file__).resolve().parents[2]
if str(root / "src") not in sys.path:
    sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root / "templates" / "gk_control"))

import cgyro_guard as guard
from mitim_tools.gacode_tools.utils.CGYROutils import CGYROoutput

N_N, N_SPECIES, N_FIELD, N_MOMENTS = 4, 3, 2, 4


def _flux_records(nt, qi, qe):
    '''(species, moment, field, n, time) array with constant per-output heat fluxes qi (sum of ions) and qe.'''
    flux = np.full((N_SPECIES, N_MOMENTS, N_FIELD, N_N, nt), 7.0)
    flux[:-1, 1] = np.asarray(qi)[None, None, None, :] / ((N_SPECIES - 1) * N_FIELD * N_N)
    flux[-1, 1] = np.asarray(qe)[None, None, :] / (N_FIELD * N_N)
    return flux


def test_reader_fills_zero_cflux_rows():
    nt = 50
    qi = np.linspace(10.0, 20.0, nt)
    cflux = _flux_records(nt, qi, 5.0 * np.ones(nt))
    plain = _flux_records(nt, 1.2 * qi, 6.0 * np.ones(nt))   # a different definition, same outputs
    zero = [10, 11, 37]
    cflux[..., zero] = 0.0

    out = CGYROoutput.__new__(CGYROoutput)
    data = SimpleNamespace(ky_flux=cflux.copy(), t=np.arange(1.0, nt + 1))
    data.extract = lambda f: ("", "bin", plain.flatten(order="F").astype(np.float32))
    out.cgyrodata = data
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        out._fill_zero_cflux_rows()

    qi_read = data.ky_flux[:-1, 1].sum(axis=(0, 1, 2))
    good = np.setdiff1d(np.arange(nt), zero)
    assert np.allclose(qi_read[good], qi[good])                     # untouched outputs keep ky_cflux
    assert np.allclose(qi_read[zero], 1.2 * qi[zero], rtol=1e-6)    # zero outputs come from ky_flux
    assert list(out.cflux_zero_rows) == zero
    assert "all zero at 3 of 50 outputs" in log.getvalue(), log.getvalue()

    # nothing to do when ky_cflux has no zero record
    data.ky_flux = _flux_records(nt, qi, 5.0 * np.ones(nt))
    out.cflux_zero_rows = None
    with contextlib.redirect_stdout(io.StringIO()):
        out._fill_zero_cflux_rows()
    assert out.cflux_zero_rows is None
    print("PASS test_reader_fills_zero_cflux_rows")


def test_reader_reads_each_time_once():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # outputs 1..10, then a second job re-appended 8, 9, 10 before both went on to 11, 12
        t = [*range(1, 11), 8, 9, 10, 11, 12]
        np.savetxt(d / "out.cgyro.time", np.column_stack([t, np.ones((len(t), 3))]), fmt="%.4E")
        (d / "out.cgyro.grids").write_text(f"{N_N}\n{N_SPECIES}\n{N_FIELD}\n")
        record = N_N * N_SPECIES * N_FIELD * N_MOMENTS * 4
        (d / "bin.cgyro.ky_flux").write_bytes(b"\1" * record * 12)

        out = CGYROoutput.__new__(CGYROoutput)
        out._read_tmpdir = tempfile.mkdtemp(prefix=".mitim_read_test_", dir=d)
        out.folder_read = Path(out._read_tmpdir)
        for f in ("out.cgyro.time", "out.cgyro.grids", "bin.cgyro.ky_flux"):
            os.symlink(d / f, out.folder_read / f)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            out._reconcile_time_vector()
        read = np.loadtxt(out.folder_read / "out.cgyro.time")[:, 0]
        assert list(read) == list(range(1, 13)), read
        assert "repeats 3 time(s) (8, 9, 10)" in log.getvalue(), log.getvalue()
        assert len(np.loadtxt(d / "out.cgyro.time")) == 15          # the run folder is not touched
    print("PASS test_reader_reads_each_time_once")


def _guard_folder(d, t, cflux, plain):
    d.mkdir(parents=True, exist_ok=True)
    (d / "out.cgyro.time").write_text("".join(f" {x:.4E}  1.0E-03  1.0E-08  1.0E-02\n" for x in t))
    (d / "out.cgyro.grids").write_text(f"{N_N}\n{N_SPECIES}\n{N_FIELD}\n")
    (d / "input.cgyro.gen").write_text("1.00000E-01  GAMMA_E\n")
    for name, flux in (("ky_cflux", cflux), ("ky_flux", plain)):
        (d / f"bin.cgyro.{name}").write_bytes(array.array("f", flux.flatten(order="F")).tobytes())


def test_guard_handles_both_glitches():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        nt = 40
        cflux = _flux_records(nt, 30.0 * np.ones(nt), 10.0 * np.ones(nt))
        plain = _flux_records(nt, 33.0 * np.ones(nt), 11.0 * np.ones(nt))
        cflux[..., [30, 35]] = 0.0
        t = [*range(1, 38), 36, 37, *range(38, 41)]                 # 2 repeated rows
        _guard_folder(d / "r", t, cflux, plain)
        r = str(d / "r")

        assert guard.simulated_times(r) == [float(x) for x in range(1, 41)]
        q = guard.heat_fluxes(r, len(guard.simulated_times(r)), 20)
        # 18 outputs at 30 from ky_cflux, 2 at 33 from ky_flux; without the fill the mean would be 27
        assert abs(q["QiGB"] - (18 * 30.0 + 2 * 33.0) / 20) < 1e-4, q
        assert abs(q["QeGB"] - (18 * 10.0 + 2 * 11.0) / 20) < 1e-4, q
    print("PASS test_guard_handles_both_glitches")


if __name__ == "__main__":
    test_reader_fills_zero_cflux_rows()
    test_reader_reads_each_time_once()
    test_guard_handles_both_glitches()
    print("\nALL TESTS PASSED")
