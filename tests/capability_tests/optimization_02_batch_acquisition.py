"""
CAPABILITY: Batch acquisition (several acquisition picks per iteration) in the generic MITIM optimizer
-----------------------------------------------------------------------------------------------------
Read optimization_01_custom_function.py first: this script uses the same framework, but each Bayesian-optimization
iteration proposes a BATCH of new evaluations, chosen together, instead of one point. This is what you want when
every evaluation is expensive but many can run in parallel (e.g. one SLURM job each).

The problem is again trivial on purpose: find (x0, x1) such that z = x0^2 + x1^2 matches 15. Every point on the
quarter circle of radius sqrt(15) ~ 3.873 is equally good, i.e. there is a broad "plateau" of optimal designs, so you
can see whether a batch spreads along it or piles up in one spot.

Key teaching points (all options live in templates/namelist.optimization.yaml and are off by default):
    1. acquisition_options.points_per_step = number of new evaluations per iteration (here 20).
    2. optimizer_options.botorch.keep_best = q, the number of ACQUISITION PICKS per iteration (here 5). The
       remaining points_per_step - q evaluations are random "fill" points.
    3. sequential_q: true picks the q points one after another (each pick knows the previous ones will be run);
       false optimizes all q points together (joint). Joint from random starting batches works badly for large q;
       joint_init: "good" builds the starting batches from the best single points, kept apart
       (joint_init_singles, joint_init_pool, joint_init_min_dist tune it).
    4. batch_limit / init_batch_limit are passed to BoTorch: the acquisition is scored and optimized in chunks of
       this size, which lowers peak memory (needed for large raw_samples or q; results are the same).
    5. strategy_options.RandomFillAroundEach: true splits the fill points evenly between boxes around EVERY pick
       (here 3 around each of the 5), instead of putting all of them around the best pick. The box size is
       RandomRangeBounds x each design variable's range (here 0.2, i.e. +-10%).
"""

import os
import numpy as np
import pandas as pd
import torch
from mitim_tools.opt_tools import STRATEGYtools
from mitim_tools import __mitimroot__
from mitim_tools.misc_tools import IOtools

# cold_start=True starts from scratch (here, removing the previous folder); False reuses
# the evaluations already present in the folder instead of re-running them
cold_start = True

(__mitimroot__ / "tests" / "scratch").mkdir(parents=True, exist_ok=True)

# Working folder of the run: evaluations, surrogates, logs and results live in it
folderWork = __mitimroot__ / "tests" / "scratch" / "capability_optimization_batch"

if cold_start and folderWork.exists():
    IOtools.shutil_rmtree(folderWork)

# ---------------------------------------------------------------------------------------------------------------------
# 1. Define the optimization problem (as in optimization_01, with two design variables)
# ---------------------------------------------------------------------------------------------------------------------

class opt_class(STRATEGYtools.opt_evaluator):
    def __init__(self, folder, namelist):
        super().__init__(folder, namelist=namelist)

        # Two design variables, each within [0, 5]
        self.optimization_options["problem_options"]["dvs"] = ["x0", "x1"]
        self.optimization_options["problem_options"]["dvs_min"] = [0.0, 0.0]
        self.optimization_options["problem_options"]["dvs_max"] = [5.0, 5.0]

        # Match pair: "z" (model) is driven towards "zval" (target)
        self.optimization_options["problem_options"]["ofs"] = ["z", "zval"]
        self.name_objectives = ["zval_match"]

    def run(self, paramsfile, resultsfile):
        folderEvaluation, numEval, dictDVs, dictOFs = self.read(paramsfile, resultsfile)

        # The black box: z = x0^2 + x1^2, with a 2% error
        dictOFs["z"]["value"] = dictDVs["x0"]["value"] ** 2 + dictDVs["x1"]["value"] ** 2
        dictOFs["z"]["error"] = dictOFs["z"]["value"] * 2e-2

        # The target to match
        dictOFs["zval"]["value"] = 15.0
        dictOFs["zval"]["error"] = 0.0

        self.write(dictOFs, resultsfile)

    def scalarized_objective(self, Y):
        ofs_ordered_names = np.array(self.optimization_options["problem_options"]["ofs"])
        of = Y[..., ofs_ordered_names == "z"]
        cal = Y[..., ofs_ordered_names == "zval"]

        # Scalar residual to MAXIMIZE: negative L1 norm of the mismatch
        res = -1 / of.shape[-1] * torch.norm((of - cal), p=1, dim=-1)

        return of, cal, res

# ---------------------------------------------------------------------------------------------------------------------
# 2. Initialize from the default namelist and switch on batch acquisition
# ---------------------------------------------------------------------------------------------------------------------

namelist = __mitimroot__ / "templates" / "namelist.optimization.yaml"
opt_fun = opt_class(folderWork, namelist)
oo = opt_fun.optimization_options

oo["initialization_options"]["initial_training"] = 8        # LHS points to seed the surrogates
oo["convergence_options"]["maximum_iterations"] = 2         # two batches
oo["convergence_options"]["stopping_criteria_parameters"]["maximum_value"] = -1e-6  # do not stop early

# (1) 20 new evaluations per iteration
points_per_step, q = 20, 5
oo["acquisition_options"]["points_per_step"] = points_per_step
oo["acquisition_options"]["parameters"]["mc_samples"] = 128  # small, to keep this example fast

bo = oo["acquisition_options"]["optimizer_options"]["botorch"]
bo["keep_best"] = q                 # (2) 5 acquisition picks per iteration
bo["sequential_q"] = False          # (3) optimize the 5 picks jointly ...
bo["joint_init"] = "good"           #     ... starting from good, spread-out batches
bo["num_restarts"] = 8              #     8 starting batches (small, to keep this example fast)
bo["raw_samples"] = 256             #     Sobol single points scored to build them (joint_init_singles = null)
bo["maxiter"] = 100
bo["init_batch_limit"] = 64         # (4) score 64 points at a time
bo["batch_limit"] = 4               #     optimize 4 restarts at a time

so = oo["strategy_options"]
so["RandomFillAroundEach"] = True   # (5) 15 fill points = 3 around each of the 5 picks
so["RandomRangeBounds"] = 0.2       #     in a box of 0.2 x each range (+-10%) around each pick

# ---------------------------------------------------------------------------------------------------------------------
# 3. Run the optimization
# ---------------------------------------------------------------------------------------------------------------------

MITIM_BO = STRATEGYtools.MITIM_BO(opt_fun, cold_start=cold_start, askQuestions=False)
MITIM_BO.run()

# ---------------------------------------------------------------------------------------------------------------------
# 4. Check the batches: how many evaluations per iteration, and how spread out they are along the plateau
# ---------------------------------------------------------------------------------------------------------------------

data = pd.read_csv(folderWork / "Outputs" / "optimization_data.csv")
x = data[["x0", "x1"]].to_numpy()
n0 = oo["initialization_options"]["initial_training"]
print(f"\nTotal evaluations: {len(x)} (expected {n0} initial + {oo['convergence_options']['maximum_iterations']} x {points_per_step})")
for it in range(oo["convergence_options"]["maximum_iterations"]):
    batch = x[n0 + it * points_per_step : n0 + (it + 1) * points_per_step]
    if len(batch) == 0:
        break
    radius = np.hypot(batch[:, 0], batch[:, 1])
    angle = np.degrees(np.arctan2(batch[:, 1], batch[:, 0]))
    print(f"Iteration {it + 1}: {len(batch)} points, radius {radius.min():.2f}-{radius.max():.2f} "
          f"(optimum {np.sqrt(15):.3f}), angle along the plateau {angle.min():.0f}-{angle.max():.0f} deg")

# ---------------------------------------------------------------------------------------------------------------------
# 5. Plot results (opens the MITIM FigureNotebook GUI; skipped when there is no display, e.g. batch jobs)
# ---------------------------------------------------------------------------------------------------------------------

if os.environ.get("DISPLAY"):
    opt_fun.plot_optimization_results(analysis_level=2)
    opt_fun.fn.show()
