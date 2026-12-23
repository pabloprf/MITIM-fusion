"""
Restart a PORTALS run from a finished one (namelist `solution.restart_from_run`), typically after a change of
engineering parameters (heating, Zeff, impurity content) carried by the new input.gacode.

What it does, at prep():
    - Seed: the gradients of the previous run's best evaluation by Ricci metric are grafted at the control points
      of the new input.gacode (the profiles outside the predicted region and every engineering parameter stay the
      user's).
    - Flux surrogates: trained also on the previous run's Outputs/surrogate_data.csv (turbulent and neoclassical
      models only).
    - Target surrogates: the targets of every previous evaluation are recomputed under the NEW parameters
      (target model only, no transport), so they start from as many points as the previous run had instead of one.
    - initial_training = 1 (the seed).
All rows go into one file, Outputs/restart_from_run_points.csv, used as extra points by the surrogates (the flux rows of
any extrapointsFile given are folded in).
"""

import copy
import numpy as np
import pandas as pd
import torch
from mitim_tools.misc_tools import IOtools
from mitim_tools.opt_tools import SURROGATEtools
from mitim_tools.opt_tools import BOTORCHtools
from mitim_tools.misc_tools.LOGtools import printMsg as print

RESTART_POINTS_FILE = "restart_from_run_points.csv"


def best_ricci_evaluation(folder):
    '''
    Index and Ricci metric of the best evaluation (lowest Ricci metric, as plotted by PORTALSanalyzer) of a PORTALS run
    '''
    from mitim_modules.portals.utils import PORTALSanalysis

    pa = PORTALSanalysis.PORTALSanalyzer.from_folder(folder)
    chiR = None if pa.chiR_Ricci is None else np.array(pa.chiR_Ricci, dtype=float)
    if chiR is None or not np.isfinite(chiR).any():
        raise ValueError(f"[MITIM] restart_from_run: no Ricci metric could be computed for the run in {folder}")

    index = int(np.nanargmin(chiR))
    return index, float(chiR[index])


def channel_major_dvs(portals_fun):
    '''
    Gradient DV names in the order powerstate.modify() expects (channel by channel, radius by radius)
    '''
    nr = portals_fun.powerstate.plasma["rho"].shape[-1] - 1
    return [f"aL{ch}_{i+1}" for ch in portals_fun.powerstate.predicted_channels for i in range(nr)]


def read_previous_evaluations(folder, dvs, ofs):
    '''
    DVs of the previous run's evaluations that have all their outputs (failed evaluations are skipped)
    '''
    df = pd.read_csv(folder / "Outputs" / "optimization_data.csv")

    missing = [name for name in dvs + ofs if name not in df.columns]
    if missing:
        raise ValueError(f"[MITIM] restart_from_run: the previous run does not have the DVs/outputs {missing}; "
                         "it must predict the same channels at the same radii")

    evaluated = np.isfinite(df[dvs + ofs].to_numpy(dtype=float)).all(axis=1)
    return df.loc[evaluated, dvs].to_numpy(dtype=float)


def check_same_problem(folder, portals_fun):
    '''
    Surrogate data is per channel and radius index: the previous run must solve the same channels at the same radii
    '''
    old = IOtools.read_mitim_yaml(folder / "namelist.portals.yaml")["solution"]
    new = portals_fun.portals_parameters["solution"]

    if list(old["predicted_channels"]) != list(new["predicted_channels"]):
        raise ValueError(f"[MITIM] restart_from_run: predicted_channels differ ({old['predicted_channels']} in the previous run, "
                         f"{new['predicted_channels']} now)")

    # Compared in the coordinate the user gives (r/a or rho): the equilibrium may differ slightly between the runs
    key = "predicted_roa" if new.get("predicted_roa") is not None else "predicted_rho"
    x_old = np.array(old[key] if old.get(key) is not None else [], dtype=float)
    x_new = np.array(new[key], dtype=float)
    if x_old.shape != x_new.shape or not np.allclose(x_old, x_new, rtol=0, atol=1e-4):
        raise ValueError(f"[MITIM] restart_from_run: {key} differs ({x_old} in the previous run, {x_new} now)")

    if "fidelity_level" in portals_fun.optimization_options["problem_options"]["dvs"]:
        raise NotImplementedError("[MITIM] restart_from_run is not implemented for multi-fidelity runs")


def best_dvs(folder):
    '''
    Gradients (DV name -> value) of the previous run's best evaluation by Ricci metric
    '''
    index, chiR = best_ricci_evaluation(folder)
    df = pd.read_csv(folder / "Outputs" / "optimization_data.csv")
    dvs = {name: float(df[name].iloc[index]) for name in df.columns if name.startswith("aL")}
    print(f"\t- restart_from_run: seeding with evaluation #{index} of {IOtools.clipstr(folder)} (best Ricci metric, {chiR:.3f})", typeMsg="i")
    return dvs


def targets_at(portals_fun, X):
    '''
    Targets (real units) and their standard deviations at each row of X (channel-major gradients), computed with the
    target model of THIS run (its input.gacode, its target options), as an evaluation does before transport
    '''
    method = portals_fun.powerstate.target_options["options"]["target_evaluator_method"]
    if method != "powerstate":
        raise NotImplementedError(f"[MITIM] restart_from_run recomputes the previous targets without transport, "
                                  f"which needs target_evaluator_method 'powerstate' (got {method!r})")

    var_of_channel = {"te": "QeMWm2", "ti": "QiMWm2", "ne": "Ce", "nZ": "CZ", "w0": "MtJm2"}
    name_of_channel = {"te": "Qe", "ti": "Qi", "ne": "Ge", "nZ": "GZ", "w0": "Mt"}

    values, stds = {}, {}
    for row in X:
        powerstate = copy.deepcopy(portals_fun.powerstate)
        powerstate._repeat_tensors(batch_size=1)
        powerstate.modify(torch.from_numpy(row).unsqueeze(0).to(powerstate.dfT))
        powerstate.calculateProfileFunctions()
        powerstate.calculateTargets(relative_error_assumed=powerstate.target_options["options"]["percent_error"])

        for ch in powerstate.predicted_channels:
            for i in range(powerstate.plasma["rho"].shape[-1] - 1):
                key = f"{name_of_channel[ch]}_tar_{i+1}"
                values.setdefault(key, []).append(powerstate.plasma[var_of_channel[ch]][0, i + 1].item())
                stds.setdefault(key, []).append(powerstate.plasma[f"{var_of_channel[ch]}_stds"][0, i + 1].item())

    return values, stds


def target_rows(portals_fun, X):
    '''
    Recomputed targets of the previous evaluations, written as the surrogates write Outputs/surrogate_data.csv
    (physics-transformed inputs and outputs, as SURROGATEtools.writeFileTraining does)
    '''
    values, stds = targets_at(portals_fun, X)

    # A private copy: the input transformation rebatches the powerstate it is given
    surrogate_parameters = copy.copy(portals_fun.surrogate_parameters)
    surrogate_parameters["powerstate"] = copy.deepcopy(portals_fun.powerstate)
    surrogate_parameters["parameters_combined"] = {}

    variables = surrogate_parameters["surrogate_transformation_variables_lasttime"]
    Xdv = torch.from_numpy(X).to(portals_fun.powerstate.dfT)

    dfs = []
    for output in values:
        Y = torch.tensor(values[output]).unsqueeze(-1).to(Xdv)
        Yvar = torch.tensor(stds[output]).unsqueeze(-1).to(Xdv) ** 2

        x, _ = surrogate_parameters["transformationInputs"](Xdv, output, surrogate_parameters, variables)
        y, yvar = BOTORCHtools.Transformation_Outcomes(1, output, surrogate_parameters)(Xdv, Y, Yvar)

        dfs.append(SURROGATEtools.create_df_portals(x, y, yvar, variables[output], output))

    return pd.concat(dfs, ignore_index=True)


def write_restart_points(portals_fun, folder, extra_files=()):
    '''
    Outputs/restart_from_run_points.csv: the flux-model rows of the previous run's surrogate_data.csv (and of any
    extra_files) plus the targets of its evaluations recomputed under this run's parameters. Target rows of those
    files are left out: they were computed with other parameters. Returns the file.
    '''
    file_old = folder / "Outputs" / "surrogate_data.csv"
    if not file_old.exists():
        raise FileNotFoundError(f"[MITIM] restart_from_run: {file_old} does not exist (was the run pruned?)")

    dvs = channel_major_dvs(portals_fun)
    if dvs != [d for d in portals_fun.optimization_options["problem_options"]["dvs"]]:
        raise ValueError(f"[MITIM] restart_from_run: unexpected DV layout {portals_fun.optimization_options['problem_options']['dvs']}")

    ofs = [o for o in portals_fun.optimization_options["problem_options"]["ofs"] if "_tar_" in o]
    X = read_previous_evaluations(folder, dvs, ofs)

    old = pd.concat([pd.read_csv(f) for f in [file_old] + list(extra_files)], ignore_index=True)
    flux = old[~old["Model"].str.contains("_tar_")]
    targets = target_rows(portals_fun, X)

    file_new = portals_fun.folder / "Outputs" / RESTART_POINTS_FILE
    file_new.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([flux, targets], ignore_index=True).to_csv(file_new, index=False)

    print(f"\t- restart_from_run: {len(flux)} flux-model points from the previous run and the targets of its {X.shape[0]} "
          f"evaluations recomputed with this run's parameters -> {IOtools.clipstr(file_new)}", typeMsg="i")

    return file_new


def setup_surrogate_reuse(portals_fun, folder):
    '''
    Point the surrogates to the restart points (any extrapointsFile already given is folded in, without its targets),
    let the target models read them too, and start from the seed alone
    '''
    so = portals_fun.optimization_options["surrogate_options"]
    previous = so.get("extrapointsFile")
    previous = [] if previous is None else (list(previous) if isinstance(previous, (list, tuple)) else [previous])

    file_new = portals_fun.folder / "Outputs" / RESTART_POINTS_FILE
    previous = [IOtools.expandPath(f) for f in previous if IOtools.expandPath(f) != IOtools.expandPath(file_new)]
    file_new = write_restart_points(portals_fun, folder, extra_files=previous)
    so["extrapointsFile"] = [str(file_new)]

    # The default avoids '_tar' (targets of other runs are not this run's targets); the only targets in the file were recomputed
    avoid = so.get("extrapointsModelsAvoidContent")
    so["extrapointsModelsAvoidContent"] = [a for a in (avoid or []) if a != "_tar"]

    portals_fun.optimization_options["initialization_options"]["initial_training"] = 1
