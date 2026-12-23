"""
CAPABILITY: Restart PORTALS from a finished run after changing engineering parameters
------------------------------------------------------------------------------------
This script teaches how to reuse a finished PORTALS run when only the engineering
parameters change (here, the auxiliary heating), so that the new solution is found in
a few evaluations instead of a full run from scratch.

Key teaching points:
    1. A first PORTALS run (TGLF + NEO) is done as usual.
    2. The heating of the input.gacode is raised by 50%. The NEW input.gacode carries
       every engineering change: heating, Zeff, impurity content, boundary condition...
    3. One namelist knob, solution.restart_from_run = <folder of the finished run>,
       makes the second run:
         - start from the gradients of the first run's best evaluation (by Ricci metric),
           grafted onto the new input.gacode at the control points;
         - train its flux surrogates (TGLF, NEO) also on every point the first run
           evaluated: at fixed gradients the fluxes in gyroBohm units do not depend on the heating;
         - recompute, with the NEW heating, the targets of every point of the first run
           (target model only, no transport, seconds), so the target surrogates start
           from many points and not from one;
         - start from that single seed point (initial_training = 1).
       The restart points are written to Outputs/restart_from_run_points.csv.
    4. Both runs must predict the same channels at the same radii.

BE WARNED: the iteration caps below are for a quick check only; let real runs converge.
"""

from mitim_tools.opt_tools import STRATEGYtools
from mitim_modules.portals import PORTALSmain
from mitim_tools.gacode_tools import PROFILEStools
from mitim_tools import __mitimroot__
from mitim_tools.misc_tools import IOtools
import pandas as pd

cold_start = True

(__mitimroot__ / "tests" / "scratch").mkdir(parents=True, exist_ok=True)
inputgacode = __mitimroot__ / "tests" / "data" / "input.gacode"

folderFirst = __mitimroot__ / "tests" / "scratch" / "capability_portals_restart" / "first_run"
folderRestart = __mitimroot__ / "tests" / "scratch" / "capability_portals_restart" / "restart_more_heating"

if cold_start and folderFirst.parent.exists():
    IOtools.shutil_rmtree(folderFirst.parent)


def portals_setup(folder, maximum_iterations):
    '''
    Same problem for both runs: te and ti predicted at three radii
    '''
    portals_fun = PORTALSmain.portals(folder)
    portals_fun.optimization_options["convergence_options"]["maximum_iterations"] = maximum_iterations
    portals_fun.portals_parameters["solution"]["predicted_channels"] = ["te", "ti"]
    portals_fun.portals_parameters["solution"]["predicted_roa"] = [0.35, 0.55, 0.75]
    return portals_fun


def read_state():
    plasma_state = PROFILEStools.gacode_state(inputgacode)
    plasma_state.correct(options={"recalculate_ptot": True, "remove_fast": True, "quasineutrality": True})
    return plasma_state


# ---------------------------------------------------------------------------------------------------------------------
# 1. First run, from scratch (initial_training simple-relax points, then BO iterations)
# ---------------------------------------------------------------------------------------------------------------------

portals_first = portals_setup(folderFirst, maximum_iterations=5)
portals_first.optimization_options["initialization_options"]["initial_training"] = 3
portals_first.prep(read_state())
STRATEGYtools.MITIM_BO(portals_first, cold_start=cold_start, askQuestions=False).run()

# ---------------------------------------------------------------------------------------------------------------------
# 2. New engineering parameters: auxiliary heating x1.5 (electron and ion beam / RF power densities)
# ---------------------------------------------------------------------------------------------------------------------

plasma_state = read_state()
for key in ["qbeame(MW/m^3)", "qbeami(MW/m^3)", "qrfe(MW/m^3)", "qrfi(MW/m^3)"]:
    if key in plasma_state.profiles:
        plasma_state.profiles[key] = plasma_state.profiles[key] * 1.5
plasma_state.derive_quantities()

# ---------------------------------------------------------------------------------------------------------------------
# 3. Restart from the first run: ONE knob (initial_training is set to 1 by it)
# ---------------------------------------------------------------------------------------------------------------------

portals_restart = portals_setup(folderRestart, maximum_iterations=5)
portals_restart.portals_parameters["solution"]["restart_from_run"] = folderFirst
portals_restart.prep(plasma_state)

mitim_bo = STRATEGYtools.MITIM_BO(portals_restart, cold_start=cold_start, askQuestions=False)
mitim_bo.run()

# What the surrogates were given from the first run: flux points (as it trained on them) and recomputed targets
points = pd.read_csv(folderRestart / "Outputs" / "restart_from_run_points.csv")
print("\nRestart points per surrogate model (first run's flux points; its targets recomputed with the new heating):")
print(points["Model"].value_counts().sort_index().to_string())

# ---------------------------------------------------------------------------------------------------------------------
# 4. Plot the restarted run
# ---------------------------------------------------------------------------------------------------------------------

portals_restart.plot_optimization_results(analysis_level=2)
portals_restart.fn.show()

# Compare both runs from the terminal with:
#   mitim_plot_portals tests/scratch/capability_portals_restart/first_run
#   mitim_plot_portals tests/scratch/capability_portals_restart/restart_more_heating
