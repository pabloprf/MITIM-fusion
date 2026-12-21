"""
test_best_on_dv_bounds.py
=========================
A best evaluation with a DV on its bound (dvs_min/dvs_max) may be pinned by the bound rather than solved, even when
the run converged. At the end of a run MITIM_BO.warn_best_on_bounds writes a warning with the DV, its value and the
bound into Outputs/optimization_results.out (and the log); PORTALSanalyzer flags it when reading a run and
plotMetrics marks those gradients with a red open square on the gradient panels.

Synthetic optimization state only.

Run as:

    python tests/dev_tests/test_best_on_dv_bounds.py
"""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
import types
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

mitim_root = Path(__file__).resolve().parents[2] / "src"
if str(mitim_root) not in sys.path:
    sys.path.insert(0, str(mitim_root))

from mitim_tools.opt_tools import STRATEGYtools
from mitim_tools.opt_tools.utils import BOgraphics
from mitim_modules.portals.utils import PORTALSplot

BOUNDS = OrderedDict(aLte_1=np.array([0.5, 2.08]), aLti_1=np.array([0.5, 3.0]), aLte_2=np.array([1.0, 4.0]))


def test_dvs_on_bounds():
    x = {"aLte_1": 2.08, "aLti_1": 1.7, "aLte_2": 1.02}
    flagged = BOgraphics.dvs_on_bounds(x, BOUNDS)
    assert flagged == [("aLte_1", 2.08, "max", 2.08), ("aLte_2", 1.02, "min", 1.0)], flagged
    assert BOgraphics.dvs_on_bounds({"aLte_1": 1.5, "aLti_1": 1.7, "aLte_2": 2.0}, BOUNDS) == []
    # beyond a bound (an extrapolated point) counts too
    assert BOgraphics.dvs_on_bounds({"aLte_1": 2.2, "aLti_1": 1.7, "aLte_2": 2.0}, BOUNDS)[0][2] == "max"
    print("PASS test_dvs_on_bounds")


def test_run_end_writes_the_warning_into_the_results_file():
    folder = Path(tempfile.mkdtemp())
    res = BOgraphics.optimization_results(file=folder / "optimization_results.out")
    res.lines = res.OriginalLines = "header\n"
    bo = types.SimpleNamespace(
        bounds_orig=BOUNDS, optimization_results=res,
        metric_per_evaluation=np.array([1.0, 0.004, 0.2]),         # evaluation 1 is the best
        train_X=np.array([[1.0, 1.0, 2.0], [2.08, 1.7, 2.5], [1.9, 1.8, 2.4]]),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        flagged = STRATEGYtools.MITIM_BO.warn_best_on_bounds(bo)
    text = res.file.read_text()
    assert [f[0] for f in flagged] == ["aLte_1"], flagged
    assert "best evaluation #1 sits on a DV bound" in text and "aLte_1 = 2.08000 at dvs_max = 2.08000" in text, text

    # nothing written when the best is inside its bounds
    res.lines = res.OriginalLines = "header\n"
    res.save()
    bo.metric_per_evaluation = np.array([1.0, 0.3, 0.2])
    with contextlib.redirect_stdout(io.StringIO()):
        assert STRATEGYtools.MITIM_BO.warn_best_on_bounds(bo) == []
    assert "WARNING" not in res.file.read_text()
    shutil.rmtree(folder)
    print("PASS test_run_end_writes_the_warning_into_the_results_file")


def test_plot_marks_the_gradient_on_its_bound():
    plasma = {"rho": torch.tensor([[0.0, 0.35, 0.55]])}
    analyzer = types.SimpleNamespace(ibest=1, powerstates=[None, types.SimpleNamespace(plasma=plasma)],
                                     ibest_on_bounds=[("aLte_1", 2.08, "max", 2.08), ("aLti_2", 0.5, "min", 0.5)])
    fig, (axTe_g, axTi_g) = plt.subplots(1, 2)
    PORTALSplot._mark_dvs_on_bounds(analyzer, {"te": axTe_g, "ti": axTi_g, "ne": None, "nZ": None})
    for ax, (x, y) in ((axTe_g, (0.35, 2.08)), (axTi_g, (0.55, 0.5))):
        (line,) = ax.lines
        assert np.allclose(line.get_xydata(), [[x, y]]) and line.get_marker() == "s", line.get_xydata()
    plt.close(fig)
    print("PASS test_plot_marks_the_gradient_on_its_bound")


if __name__ == "__main__":
    test_dvs_on_bounds()
    test_run_end_writes_the_warning_into_the_results_file()
    test_plot_marks_the_gradient_on_its_bound()
    print("\nALL TESTS PASSED")
