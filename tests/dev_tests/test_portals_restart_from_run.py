"""
test_portals_restart_from_run.py
================================
solution.restart_from_run restarts PORTALS from a finished run, here after raising the auxiliary heating on the
original input.gacode:
    - the seed carries the gradients of the previous run's best evaluation by Ricci metric
    - the flux surrogates get the previous run's flux points (as extrapointsFile = its surrogate_data.csv would)
    - the target surrogates get the previous evaluations' targets recomputed with the NEW heating, so at the first
      step they are trained on more than one genuine point (with initial_training 1 and the old targets excluded they
      had one, plus a made-up second point) and reproduce the exact powerstate targets
    - initial_training is 1
    - a resume (prep() again on the same folder) gives the same seed and restart points

TGLF-free: a cheap analytic critical-gradient transport model stands in for TGLF/NEO.

Run as:

    python tests/dev_tests/test_portals_restart_from_run.py
"""

import copy
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mitim_tools import __mitimroot__
from mitim_tools.misc_tools import IOtools
from mitim_tools.gacode_tools.PROFILEStools import gacode_state
from mitim_tools.opt_tools import STRATEGYtools
from mitim_modules.portals import PORTALSmain, PORTALStools
from mitim_modules.portals.utils import PORTALSrestart
from mitim_modules.powertorch.utils.TRANSPORTtools import portals_transport_model, write_json


class analytic_transport(portals_transport_model):
    '''
    Critical-gradient fluxes in GB units, depending on the gradients only
    '''

    def _fill(self, suffix, fluxes):
        n = len(next(iter(fluxes.values())))
        for v in ["QeGB", "QiGB", "GeGB", "GZGB", "MtGB", "QieGB"]:
            value = fluxes.get(v, np.zeros(n))
            setattr(self, f"{v}_{suffix}", value)
            setattr(self, f"{v}_{suffix}_stds", np.abs(value) * 0.02)

    @IOtools.hook_method(after=partial(write_json, file_name='fluxes_turb.json', suffix='turb'))
    def evaluate_turbulence(self):
        aLte = self.powerstate.plasma["aLte"][0, 1:].detach().cpu().numpy()
        aLti = self.powerstate.plasma["aLti"][0, 1:].detach().cpu().numpy()
        self._fill("turb", {"QeGB": 0.5 * np.clip(aLte - 2.0, 0, None) ** 1.5 + 0.02,
                            "QiGB": 1.0 * np.clip(aLti - 2.5, 0, None) ** 1.5 + 0.02})

    @IOtools.hook_method(after=partial(write_json, file_name='fluxes_neoc.json', suffix='neoc'))
    def evaluate_neoclassical(self):
        aLti = self.powerstate.plasma["aLti"][0, 1:].detach().cpu().numpy()
        self._fill("neoc", {"QeGB": np.full(aLti.shape, 0.01), "QiGB": 0.02 * aLti})


def portals_case(folder, initial_training, maximum_iterations):
    portals_fun = PORTALSmain.portals(folder)
    portals_fun.optimization_options["initialization_options"]["initial_training"] = initial_training
    portals_fun.optimization_options["convergence_options"]["maximum_iterations"] = maximum_iterations
    portals_fun.portals_parameters["solution"]["predicted_channels"] = ["te", "ti"]
    portals_fun.portals_parameters["solution"]["predicted_roa"] = [0.35, 0.55, 0.75]
    portals_fun.portals_parameters["transport"]["evaluator"] = analytic_transport
    return portals_fun


def run(portals_fun, profiles):
    portals_fun.prep(profiles, askQuestions=False)
    mitim_bo = STRATEGYtools.MITIM_BO(portals_fun, cold_start=True, askQuestions=False)
    mitim_bo.run()
    return mitim_bo


def more_heating(profiles, factor=1.5):
    for key in ["qbeame(MW/m^3)", "qbeami(MW/m^3)", "qrfe(MW/m^3)", "qrfi(MW/m^3)"]:
        if key in profiles.profiles:
            profiles.profiles[key] = profiles.profiles[key] * factor
    profiles.derive_quantities()
    return profiles


def check_seed(old, new_fun):
    index, _ = PORTALSrestart.best_ricci_evaluation(old)
    best = pd.read_csv(old / "Outputs" / "optimization_data.csv").iloc[index]
    seed = pd.read_csv(new_fun.folder / "Outputs" / "optimization_data.csv").iloc[0]
    for dv in new_fun.optimization_options["problem_options"]["dvs"]:
        assert np.isclose(seed[dv], best[dv], rtol=1e-6), f"seed {dv}={seed[dv]} is not the best-Ricci {best[dv]}"
    print(f"OK seed = gradients of evaluation #{index} of the previous run (best Ricci metric)")


def check_settings(old, new_fun):
    so = new_fun.optimization_options["surrogate_options"]
    file_restart = new_fun.folder / "Outputs" / PORTALSrestart.RESTART_POINTS_FILE
    assert [Path(f).resolve() for f in so["extrapointsFile"]] == [file_restart.resolve()], so["extrapointsFile"]
    assert all(o in so["extrapointsModels"] for o in new_fun.optimization_options["problem_options"]["ofs"]), "a model reads no restart points"
    assert new_fun.optimization_options["initialization_options"]["initial_training"] == 1

    # Flux models: exactly the previous surrogate_data.csv rows (what extrapointsFile + avoid '_tar' would give)
    restart = pd.read_csv(file_restart)
    old_data = pd.read_csv(old / "Outputs" / "surrogate_data.csv")
    old_flux = old_data[~old_data["Model"].str.contains("_tar_")].reset_index(drop=True)
    new_flux = restart[~restart["Model"].str.contains("_tar_")].reset_index(drop=True)
    pd.testing.assert_frame_equal(new_flux, old_flux)

    # Target models: one row per previous evaluation
    n_old = len(pd.read_csv(old / "Outputs" / "optimization_data.csv").dropna(subset=["Qe_tar_1"]))
    assert (restart["Model"] == "Qe_tar_1").sum() == n_old
    print(f"OK flux points = previous surrogate_data.csv ({len(old_flux)} rows); targets of its {n_old} evaluations recomputed; initial_training 1")


def check_target_models(mitim_bo, n_old):
    step = mitim_bo.steps[0]
    x0 = torch.from_numpy(mitim_bo.train_X[0]).to(torch.double)
    X = x0 * torch.from_numpy(1 + np.random.default_rng(0).uniform(-0.3, 0.3, (32, x0.shape[0])))

    for gp in step.GP["individual_models"]:
        if "_tar_" not in gp.output:
            continue
        # genuine points (counted before the one-point trick would add a made-up one)
        assert gp.num_training_points == n_old + 1, f"{gp.output}: {gp.num_training_points} training points"

        predicted = gp.predict(X)[0].detach().cpu().numpy().ravel()
        surrogate_parameters = copy.copy(gp.surrogate_parameters)
        surrogate_parameters["powerstate"] = copy.deepcopy(gp.surrogate_parameters["powerstate"])
        powerstate = PORTALStools.constructEvaluationProfiles(X, surrogate_parameters, recalculateTargets=True)
        var = {"Qe": "QeMWm2", "Qi": "QiMWm2"}[gp.output.split("_")[0]]
        exact = powerstate.plasma[var][: X.shape[0], powerstate.indexes_simulation[int(gp.output.split("_")[-1])]].detach().cpu().numpy()
        error = np.max(np.abs(predicted / exact - 1))
        assert error < 1e-3, f"{gp.output}: target surrogate off by {error:.2%} at the first step"

    print(f"OK first step: every target surrogate trained on {n_old + 1} points, exact powerstate targets reproduced")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        old = tmp / "previous_run"
        run(portals_case(old, 3, 2), gacode_state(__mitimroot__ / "tests" / "data" / "input.gacode"))

        # New engineering parameters on the ORIGINAL input.gacode (so the seed gradients really come from the graft)
        def restarted():
            portals_fun = portals_case(tmp / "restarted_run", 5, 1)
            portals_fun.portals_parameters["solution"]["restart_from_run"] = str(old)
            return portals_fun

        profiles = more_heating(gacode_state(__mitimroot__ / "tests" / "data" / "input.gacode"))
        new_fun = restarted()
        mitim_bo = run(new_fun, profiles)
        sys.stdout = sys.__stdout__      # MITIM_BO tees stdout into its run log

        check_seed(old, new_fun)
        check_settings(old, new_fun)
        check_target_models(mitim_bo, len(pd.read_csv(old / "Outputs" / "optimization_data.csv").dropna(subset=["Qe_tar_1"])))

        # Resume (a chained job calls prep() again on the same folder): same seed, same restart points
        file_restart = new_fun.folder / "Outputs" / PORTALSrestart.RESTART_POINTS_FILE
        before = file_restart.read_bytes()
        resumed = restarted()
        resumed.prep(profiles, cold_start=False, askQuestions=False)
        sys.stdout = sys.__stdout__
        assert file_restart.read_bytes() == before, "restart points changed on resume"
        files = resumed.optimization_options["surrogate_options"]["extrapointsFile"]
        assert [Path(f).resolve() for f in files] == [file_restart.resolve()], files
        check_seed(old, resumed)
        print("OK resume: same restart points and seed")

    print("\nAll restart_from_run checks passed")


if __name__ == "__main__":
    main()
