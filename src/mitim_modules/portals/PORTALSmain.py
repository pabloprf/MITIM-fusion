import shutil
import contextlib
import torch
import datetime
import copy
from collections import OrderedDict
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import dill as pickle_dill
from collections import OrderedDict
from mitim_tools.misc_tools import IOtools
from mitim_tools.gacode_tools import PROFILEStools
from mitim_modules.portals import PORTALStools
from mitim_modules.portals.utils import (
    PORTALSinit,
    PORTALSanalysis,
    PORTALSrestart,
)
from mitim_tools.opt_tools import STRATEGYtools
from mitim_tools.opt_tools.utils import BOgraphics
from mitim_tools.misc_tools.LOGtools import printMsg as print
from mitim_tools import __mitimroot__
from IPython import embed


@contextlib.contextmanager
def _dropped_derived(root, max_depth=12):
    """Temporarily strip every reachable gacode_state.derived so a pickle written inside this block
    is lean; restore on exit so the live objects are untouched. The dropped 'derived' dicts (~80% of
    extra.pkl's arrays: geometry/gradients) are recomputable and rebuilt lazily on read in
    PORTALSanalysis via derive_quantities().

    NOTE: this strip walks *every* reachable gacode_state; the rebuild-on-read in
    PORTALSanalysis.prep_metrics is a whitelist (integer-keyed powerstate.profiles + the
    'profiles_original'/'profiles_modified' string keys). If a new standalone gacode_state is
    added to the stored dict, extend that rebuild too or it will read back with derived={}."""
    saved, seen = [], set()
    def walk(o, d=0):
        if d > max_depth or id(o) in seen:
            return
        seen.add(id(o))
        if isinstance(o, PROFILEStools.gacode_state) and getattr(o, "derived", None):
            saved.append((o, o.derived)); o.derived = {}
        children = (o.values() if isinstance(o, dict)
                    else o if isinstance(o, (list, tuple))
                    else getattr(o, "__dict__", {}).values())
        for v in children:
            walk(v, d + 1)
    walk(root)
    try:
        yield
    finally:
        for o, dd in saved:
            o.derived = dd


class portals(STRATEGYtools.opt_evaluator):
    def __init__(
        self,
        folder,                             # Folder where the PORTALS workflow will be run
        portals_namelist=None,
        tensor_options=None,
        ):

        if tensor_options is None:
            tensor_options = {
                "dtype": torch.double,
                "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            }

        print("\n-----------------------------------------------------------------------------------------")
        print(f"\t\t\t PORTALS class module {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("-----------------------------------------------------------------------------------------\n")

        super().__init__(
            folder,
            tensor_options=tensor_options
            )

        # Read PORTALS namelist (if not provided, use default)
        if portals_namelist is None:
            self.portals_namelist = __mitimroot__ / "templates" / "namelist.portals.yaml"
            print(f"\t- No PORTALS namelist provided, using default in {IOtools.clipstr(self.portals_namelist)}")
        else:
            self.portals_namelist = portals_namelist
            print(f"\t- Using provided PORTALS namelist in {IOtools.clipstr(self.portals_namelist)}")
        self.portals_parameters = IOtools.read_mitim_yaml(self.portals_namelist)

        # Older user namelists predate the harvest block; MAESTRO also injects extra keys into it
        self.portals_parameters.setdefault("harvest", {"enabled": True, "file": None})
        self.portals_parameters["solution"].setdefault("plot_after_each_evaluation", False)

        # Read optimization namelist (always the default, the values to be modified are in the portals one)
        if self.portals_parameters["optimization_namelist_location"] is not None:
            self.optimization_namelist = self.portals_parameters["optimization_namelist_location"]
        else:
            self.optimization_namelist = __mitimroot__ / "templates" / "namelist.optimization.yaml"
        self.optimization_options = IOtools.read_mitim_yaml(self.optimization_namelist)

        # Apply the optimization options to the proper namelist and drop it from portals_parameters
        if 'optimization_options' in self.portals_parameters:
            self.optimization_options = IOtools.deep_dict_update(self.optimization_options, self.portals_parameters['optimization_options'])
            del self.portals_parameters['optimization_options']

        # Grab all the flags here in a way that, after changing the dictionary extenrally, I make sure it's the same flags as PORTALS expects
        self.potential_flags = IOtools.deep_grab_flags_dict(self.portals_parameters)

    def prep(
        self,
        mitim_state,
        cold_start=False,
        seedInitial=None,
        askQuestions=True,
    ):

        # Grab exploration ranges
        # float (common to all radii/channels) or dict {channel: [per-radius]} -- e.g. absolute ranges
        # frozen from a previous MAESTRO beat; the dict form is expanded/consumed below as-is
        ymax = self.portals_parameters["solution"]["exploration_ranges"]["ymax"]
        ymin = self.portals_parameters["solution"]["exploration_ranges"]["ymin"]
        limits_are_relative = self.portals_parameters["solution"]["exploration_ranges"]["limits_are_relative"]
        fixed_gradients = self.portals_parameters["solution"]["exploration_ranges"]["fixed_gradients"]
        yminymax_atleast = self.portals_parameters["solution"]["exploration_ranges"]["yminymax_atleast"]
        enforce_finite_aLT = self.portals_parameters["solution"]["exploration_ranges"]["enforce_finite_aLT"]
        define_ranges_from_profiles = self.portals_parameters["solution"]["exploration_ranges"]["define_ranges_from_profiles"]
        start_from_folder = self.portals_parameters["solution"]["exploration_ranges"]["start_from_folder"]
        reevaluate_targets = self.portals_parameters["solution"]["exploration_ranges"]["reevaluate_targets"]
        restart_from_run = self.portals_parameters["solution"].get("restart_from_run")
        if restart_from_run is not None:
            restart_from_run = IOtools.expandPath(restart_from_run)
            if start_from_folder is not None:
                raise ValueError("[MITIM] restart_from_run and exploration_ranges.start_from_folder cannot be used together")

        # Multi-fidelity detection — turbulence_model / neoclassical_model may be a plain
        # string (single fidelity, as today) or an int-keyed dict (multi-fidelity). When
        # multi-fidelity, an extra `fidelity_level` design variable gets appended at the
        # end of the DV vector so the acquisition optimizer can pick a fidelity to evaluate.
        #
        # `fidelity_level` is a RESERVED DV name. Optimizers that can't handle the extra
        # DV (sr, root — they iterate index-paired Δx_i ∝ residual_i and need
        # len(DVs)==len(residuals)) are auto-wrapped at the dispatch boundary in
        # mitim_tools/opt_tools/OPTtools.py: the wrapper strips fidelity_level, runs the
        # solver in reduced-DV space against a residual_function that pads
        # fidelity_level=N-1 (highest fidelity) before delegating, and re-pads the
        # returned x_opt. Fidelity-aware optimizers (botorch, ga) are no-ops.
        # See OPTtools._METHODS_HANDLE_FIDELITY_LEVEL for the registry.
        def _n_fidelities(spec):
            return len(spec) if isinstance(spec, dict) else 1

        turb_spec = self.portals_parameters["transport"]["evaluator_instance_attributes"]["turbulence_model"]
        neo_spec = self.portals_parameters["transport"]["evaluator_instance_attributes"]["neoclassical_model"]
        n_fidelities = max(_n_fidelities(turb_spec), _n_fidelities(neo_spec))
        add_fidelity_level_variable = n_fidelities > 1

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Make sure that options that are required by good behavior of PORTALS
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        print(">> PORTALS flags pre-check")

        # Check that I haven't added a deprecated variable that I expect some behavior from
        IOtools.check_flags_mitim_namelist(self.portals_parameters, self.potential_flags, avoid = ["run", "read", "portals_transformation_variables", "harvest"], askQuestions=askQuestions)

        key_rhos = "predicted_roa" if self.portals_parameters["solution"]["predicted_roa"] is not None else "predicted_rho"

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Initialization
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        ymax = self._expand_range(ymax, "ymax", key_rhos)
        ymin = self._expand_range(ymin, "ymin", key_rhos)

        # enforce_finite_aLT caps the RELATIVE lower excursion (1.0 = down to zero gradient); it has no
        # meaning for absolute ranges, which already carry the bound values
        if (enforce_finite_aLT is not None) and limits_are_relative:
            for prof in ['te', 'ti']:
                if prof in ymin:
                    ymin[prof] = np.array(ymin[prof]).clip(min=None,max=enforce_finite_aLT)

        # Initialize
        print(">> PORTALS initalization module (START)", typeMsg="i")
        PORTALSinit.initializeProblem(
            self,
            self.folder,
            mitim_state,
            ymax,
            ymin,
            start_from_folder=start_from_folder,
            restart_dvs=PORTALSrestart.best_dvs(restart_from_run) if restart_from_run is not None else None,
            define_ranges_from_profiles=define_ranges_from_profiles,
            fixed_gradients=fixed_gradients,
            limits_are_relative=limits_are_relative,
            cold_start=cold_start,
            yminymax_atleast=yminymax_atleast,
            tensor_options = self.tensor_options,
            seedInitial=seedInitial,
            checkForSpecies=askQuestions,
            add_fidelity_level_variable=add_fidelity_level_variable,
            n_fidelities=n_fidelities,
        )
        print(">> PORTALS initalization module (END)", typeMsg="i")

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Option to cold_start
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        if start_from_folder is not None:
            self.reuseTrainingTabular(start_from_folder, self.folder, reevaluate_targets=reevaluate_targets)

        # Restart from a finished run: its flux data plus its evaluations' targets recomputed with this run's parameters
        if restart_from_run is not None:
            PORTALSrestart.check_same_problem(restart_from_run, self)
            PORTALSrestart.setup_surrogate_reuse(self, restart_from_run)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Ignore targets in surrogate_data.csv
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        if 'extrapointsModels' not in self.optimization_options['surrogate_options'] or \
            self.optimization_options['surrogate_options']['extrapointsModels'] is None or \
            len(self.optimization_options['surrogate_options']['extrapointsModels'])==0:

            self._define_reuse_models()

        else:
            print("\t- extrapointsModels already defined, not changing")

        # CGYRO extra points harvested on idle nodes (transport.options.cgyro.run.load_balance
        # strategy 'extra_points') are appended to Outputs/extra_points.csv; make the
        # surrogates read it unless the user pointed extrapointsFile elsewhere
        _lb = ((self.portals_parameters['transport']['options'].get('cgyro') or {}).get('run') or {}).get('load_balance') or {}
        if _lb.get('strategy') == 'extra_points' and isinstance(self.optimization_options['surrogate_options'].get('extrapointsFile'), list):
            self.optimization_options['surrogate_options']['extrapointsFile'].append(str(self.folder / 'Outputs' / 'extra_points.csv'))
            print(f"\t- load_balance 'extra_points': surrogates will also train on {self.folder / 'Outputs' / 'extra_points.csv'}", typeMsg='i')
        elif _lb.get('strategy') == 'extra_points' and self.optimization_options['surrogate_options'].get('extrapointsFile') is None:
            self.optimization_options['surrogate_options']['extrapointsFile'] = str(self.folder / 'Outputs' / 'extra_points.csv')
            print(f"\t- load_balance 'extra_points': surrogates will also train on {self.optimization_options['surrogate_options']['extrapointsFile']}", typeMsg='i')

        # Make a copy of the namelist that was imported to the folder
        shutil.copy(self.portals_namelist, self.folder / "portals.namelist_original.yaml")

        # Write the parameters (after script modification) to a yaml namelist for tracking purposes
        IOtools.write_mitim_yaml(self.portals_parameters, self.folder / "namelist.portals.yaml")

        # Evaluations of a previous launch are not plotted again while a restart walks through them (see save_figures)
        self.evaluations_in_figures = self._evaluations_on_disk()

    def _define_reuse_models(self):
        '''
        The user can define a list of strings to avoid reusing surrogates.
        e.g. 
            '_tar' to avoid reusing targets
            '_5' to avoid reusing position 5
        '''

        self.optimization_options['surrogate_options']['extrapointsModels'] = []

        # Define avoiders
        if self.optimization_options['surrogate_options']['extrapointsModelsAvoidContent'] is None:
            self.optimization_options['surrogate_options']['extrapointsModelsAvoidContent'] = ['_tar']

        # Define extrapointsModels
        for key in self.surrogate_parameters['surrogate_transformation_variables_lasttime'].keys():
            add_key = True
            for avoid in self.optimization_options['surrogate_options']['extrapointsModelsAvoidContent']:
                if avoid in key:
                    add_key = False
                    break
            if add_key:
                self.optimization_options['surrogate_options']['extrapointsModels'].append(key)

    def run(self, paramsfile, resultsfile):
        # Read what PORTALS sends
        FolderEvaluation, numPORTALS, dictDVs, dictOFs = self.read(paramsfile, resultsfile)

        a, b = IOtools.reducePathLevel(self.folder, level=1)
        name = f"portals_{b}_ev{numPORTALS}"  # e.g. portals_jet37_ev0

        # Run
        powerstate, dictOFs = runModelEvaluator(
            self,
            FolderEvaluation,
            dictDVs,
            name,
            numPORTALS=numPORTALS,
            dictOFs=dictOFs,
            remove_folder_upon_completion=not self.portals_parameters["solution"]["keep_full_model_folder"],
        )

        # Write results
        self.write(dictOFs, resultsfile)

        """
		************************************************************************************************************************************
		Extra operations
		************************************************************************************************************************************
		"""

        # Extra operations: Store data that will be useful to store and interpret in a machine were this was not run

        if self.optimization_extra is not None:
            # Drop the (recomputable) 'derived' dicts before pickling -- ~80% of extra.pkl's array
            # bytes are derived geometry/gradients, rebuilt on read. Set drop_derived=False to keep.
            drop_derived = getattr(self, "store_lean_powerstates", True)
            dictStore = IOtools.unpickle_mitim(self.optimization_extra)  #TODO: This will fail in future versions of torch
            dictStore[int(numPORTALS)] = {"powerstate": powerstate}
            dictStore["profiles_modified"] = PROFILEStools.gacode_state(self.folder / "Initialization" / "input.gacode_modified")
            dictStore["profiles_original"] = PROFILEStools.gacode_state( self.folder / "Initialization" / "input.gacode_original")
            cm = _dropped_derived(dictStore) if drop_derived else contextlib.nullcontext()
            # Rewritten in full after every evaluation: write atomically so a kill mid-write (e.g. SLURM
            # wall) cannot leave a truncated pickle that then breaks the resume
            file_tmp = self.optimization_extra.with_name(self.optimization_extra.name + "_tmp")
            with cm, open(file_tmp, "wb") as handle:
                pickle_dill.dump(dictStore, handle, protocol=4)
            file_tmp.replace(self.optimization_extra)

    def _expand_range(self, y, name, key_rhos):
        """
        Exploration range as {channel: array over the predicted radii}. A scalar (int or float) applies
        to all channels and radii; a dict is taken as is, but each predicted channel must be present
        with one value per predicted radius (a frozen range from a previous MAESTRO beat built on a
        different grid would otherwise give wrong-length bounds silently).
        """
        channels = self.portals_parameters["solution"]["predicted_channels"]
        n_rhos = len(self.portals_parameters["solution"][key_rhos])

        if IOtools.isfloat(y) or IOtools.isint(y):
            return {prof: np.array([float(y)] * n_rhos) for prof in channels}

        if not isinstance(y, dict):
            raise TypeError(f"exploration_ranges.{name} must be a number or a dict {{channel: [per-radius values]}}, got {type(y).__name__}")

        missing = [prof for prof in channels if prof not in y]
        if missing:
            raise KeyError(f"exploration_ranges.{name} lacks predicted channels {missing}")
        for prof in channels:
            if len(y[prof]) != n_rhos:
                raise ValueError(f"exploration_ranges.{name}['{prof}'] has {len(y[prof])} values but {key_rhos} has {n_rhos} radii")

        return {prof: np.array(y[prof], dtype=float) for prof in channels}

    def scalarized_objective(self, Y):
        """
        Notes
        -----
                - Y is the multi-output evaluation of the model in the shape of (dim1...N, num_ofs), i.e. this function should not care
                  about number of dimensions
        """

        ofs_ordered_names = np.array(self.optimization_options["problem_options"]["ofs"])

        """
		-------------------------------------------------------------------------
		Prepare transport dictionary
		-------------------------------------------------------------------------
			Note: var_dict['Qe_tr_turb'] must have shape (dim1...N, num_radii)
		"""

        var_dict_parts = {}
        for of in ofs_ordered_names:
            var = '_'.join(of.split("_")[:-1])
            var_dict_parts.setdefault(var, []).append(Y[..., ofs_ordered_names == of])

        var_dict = {var: torch.cat(parts, dim=-1).to(Y) for var, parts in var_dict_parts.items()}

        """
		-------------------------------------------------------------------------
		Calculate quantities
		-------------------------------------------------------------------------
			Note: of and cal must have shape (dim1...N, num_radii*num_channels)
				  res must have shape (dim1...N)
		"""

        of, cal, _, res = PORTALStools.calculate_residuals(self.powerstate, self.portals_parameters,specific_vars=var_dict)

        return of, cal, res

    def analyze_results(self, plotYN=True, fn=None, cold_start=False, analysis_level=2):
        """
        analysis_level = 2: Standard as other classes. Run best case, plot transport model analysis
        analysis_level = 3: Read from Execution and also calculate metrics (4: full metrics)
        """
        return analyze_results(
            self, plotYN=plotYN, fn=fn, cold_start=cold_start, analysis_level=analysis_level
        )

    def reuseTrainingTabular(
        self, folderRead, folderNew, reevaluate_targets=0, cold_startIfExists=False):
        """
        reevaluate_targets:
                0: No
                1: Quick targets from powerstate with no transport calculation
                2: Full original model (either with transport model targets or powerstate targets, but also calculate transport)
        """

        (folderNew / "Outputs").mkdir(parents=True, exist_ok=True)

        shutil.copy2(folderRead / "Outputs" / "optimization_data.csv", folderNew / "Outputs")
        shutil.copy2(folderRead / "Outputs" / "optimization_extra.pkl", folderNew / "Outputs")

        optimization_data = BOgraphics.optimization_data(
            self.optimization_options["problem_options"]["dvs"],
            self.optimization_options["problem_options"]["ofs"],
            file=folderNew / "Outputs" / "optimization_data.csv",
        )

        self.optimization_options["initialization_options"]["initial_training"] = len(optimization_data.data)
        self.optimization_options["initialization_options"]["read_initial_training_from_csv"] = True
        self.optimization_options["initialization_options"]["initialization_fun"] = None

        print(
            f'- Reusing the training set ({self.optimization_options["initialization_options"]["initial_training"]} points) from optimization_data in {folderRead}',
            typeMsg="i",
        )

        if reevaluate_targets > 0:
            print("- Re-evaluate targets", typeMsg="i")

            (folderNew / "TargetsRecalculate").mkdir(parents=True, exist_ok=True)

            for numPORTALS in range(len(optimization_data.data)):

                FolderEvaluation = folderNew / "TargetsRecalculate" / f"Evaluation.{numPORTALS}"

                FolderEvaluation.mkdir(parents=True, exist_ok=True)

                # ------------------------------------------------------------------------------------
                # Produce design variables
                # ------------------------------------------------------------------------------------
                dictDVs = OrderedDict()
                for i in self.optimization_options["problem_options"]["dvs"]:
                    dictDVs[i] = {"value": np.nan}
                dictOFs = OrderedDict()
                for i in self.optimization_options["problem_options"]["ofs"]:
                    dictOFs[i] = {"value": np.nan, "error": np.nan}

                for i in dictDVs:
                    dictDVs[i]["value"] = optimization_data.data[i].to_numpy()[numPORTALS]

                # ------------------------------------------------------------------------------------
                # Run to evaluate new targets
                # ------------------------------------------------------------------------------------

                a, b = IOtools.reducePathLevel(self.folder, level=1)
                name = f"portals_{b}_targets_ev{numPORTALS}"

                self_copy = copy.deepcopy(self)
                if reevaluate_targets == 1:
                    self_copy.powerstate.transport_options["evaluator"] = None
                    self_copy.powerstate.target_options["options"]["targets_evolve"] = "target_evaluator_method"

                _, dictOFs = runModelEvaluator(
                    self_copy,
                    FolderEvaluation,
                    dictDVs,
                    name,
                    cold_start=cold_startIfExists,
                    dictOFs=dictOFs,
                )

                # ------------------------------------------------------------------------------------
                # From the optimization_data, change ONLY the targets, since I still want CGYRO!
                # ------------------------------------------------------------------------------------

                for i in dictOFs:
                    if "_tar" in i:
                        print(f"Changing {i} in file")

                        optimization_data.data[i].iloc[numPORTALS] = dictOFs[i]["value"].cpu().numpy().item()
                        optimization_data.data[i + "_std"].iloc[numPORTALS] = dictOFs[i]["error"].cpu().numpy().item()

            # ------------------------------------------------------------------------------------
            # Update new Tabulars
            # ------------------------------------------------------------------------------------

            optimization_data.data.to_csv(optimization_data.file, index=False)

    def after_evaluation(self, *args, **kwargs):
        '''
        Opt-in: refresh the saved figures with the evaluations done so far
        '''

        if self.portals_parameters["solution"].get("plot_after_each_evaluation", False):
            self.save_figures()

    def save_figures(self, dpi=120):
        '''
        Equivalent of `mitim_plot_portals <folder> --full --save <folder>/Outputs/figures_saved`, from inside the run
        '''

        # Plot only when there are new evaluations: a restarted run walks again through those already on disk
        evaluated = self._evaluations_on_disk()
        if evaluated == getattr(self, "evaluations_in_figures", None):
            return

        folder_save = self.folder / "Outputs" / "figures_saved"
        print(f"\n- Saving figures of the {evaluated} evaluations so far to {IOtools.clipstr(folder_save)}", typeMsg="i")
        time1 = datetime.datetime.now()

        # Agg forced as in the script (a stale DISPLAY on a cluster node makes Qt abort), previous backend put back at the end
        backend = matplotlib.get_backend()
        matplotlib.use("Agg", force=True)

        # A failure here must never stop the run
        try:
            from mitim_tools.misc_tools.GUItools import FigureNotebook

            portals = PORTALSanalysis.PORTALSanalyzer.from_folder(self.folder)
            portals.fn = FigureNotebook("PORTALS", geometry="1600x1000", show=False)
            if isinstance(portals, PORTALSanalysis.PORTALSinitializer):
                portals.plotMetrics(fig=None)
            else:
                portals.plotPORTALS(plot_transport_models=True, noshow=True)
            portals.fn.save(folder_save, dpi=dpi, force_clean_folder=True)

            self.evaluations_in_figures = evaluated
            print(f"\t- Figures saved, took {IOtools.getTimeDifference(time1)}")
        except Exception as e:
            print(f"- Could not save the figures after this evaluation ({type(e).__name__}: {e}), run continues", typeMsg="w")
        finally:
            plt.close("all")
            matplotlib.use(backend, force=False)

    def _evaluations_on_disk(self):
        '''
        Number of evaluations with all their outputs in Outputs/optimization_data.csv
        '''

        file = self.folder / "Outputs" / "optimization_data.csv"
        if not file.exists():
            return 0
        return int(pd.read_csv(file).drop(columns="source", errors="ignore").notna().all(axis=1).sum())

    def finalize_evaluation(self, *args, **kwargs):
        '''
        If the case has converged, do something
        '''
        
        suffix = datetime.date.today().strftime("%Y%m%d")
        
        portals = PORTALSanalysis.PORTALSanalyzer.from_folder(self.folder)
        powerstate = portals.powerstates[portals.ibest]
        
        powerstate.profiles.write_state(self.folder / "Outputs" / f"input.gacode_final_{suffix}")
        powerstate.profiles_transport.write_state(self.folder / "Outputs" / f"input.gacode_transport_final_{suffix}")
        
        print(f"\n- Final profiles (iteration {portals.ibest}) written to Outputs/input.gacode_final_{suffix} and Outputs/input.gacode_transport_final_{suffix}", typeMsg="i")

        # Push the staged harvest records to the user's central file (MAESTRO beats set push=False and let MAESTRO push once)
        harvest = self.portals_parameters.get("harvest", {})
        if harvest.get("enabled", False) and harvest.get("push", True):
            from mitim_tools.harvest_tools import HARVESTtools
            try:
                HARVESTtools.harvest_database(harvest.get("file")).push([self.folder / "Outputs" / "harvest"])
            except Exception as e:
                print(f"- harvest push failed ({type(e).__name__}: {e}); staging kept in Outputs/harvest, push later with `mitim_harvester {self.folder}`", typeMsg="w")

        # Opt-in: drop the CGYRO restart blobs of every evaluation but the result one (only on convergence, so a run
        # stopped by maximum_iterations can still be extended with warm starts)
        if kwargs.get("converged", False) and self.portals_parameters["transport"]["options"].get("cgyro", {}).get("prune_restarts_at_convergence", False):
            from mitim_modules.portals.scripts.prune_portals import prune_cgyro_restarts
            prune_cgyro_restarts(self.folder, portals.ibest, apply=True)

def runModelEvaluator(
    self,
    FolderEvaluation,
    dictDVs,
    name,
    cold_start=False,
    numPORTALS=0,
    dictOFs=None,
    remove_folder_upon_completion=False,
    ):

    # Copy powerstate (that was initialized) but will be different per call to the evaluator
    powerstate = copy.deepcopy(self.powerstate)

    # ---------------------------------------------------------------------------------------------------
    # Prep run
    # ---------------------------------------------------------------------------------------------------

    folder_model = FolderEvaluation / "transport_simulation_folder"
    folder_model.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------------------------------------
    # Prepare evaluating vector X
    # ---------------------------------------------------------------------------------------------------

    X = torch.zeros(len(powerstate.predicted_channels) * (powerstate.plasma["rho"].shape[1] - 1)).to(powerstate.dfT)
    cont = 0
    for ikey in powerstate.predicted_channels:
        for ix in range(powerstate.plasma["rho"].shape[1] - 1):
            X[cont] = dictDVs[f"aL{ikey}_{ix+1}"]["value"]
            cont += 1
    X = X.unsqueeze(0)

    # Ensure that the powerstate has the right dimensions
    powerstate._repeat_tensors(batch_size=X.shape[0])

    # ---------------------------------------------------------------------------------------------------
    # Run model through powerstate
    # ---------------------------------------------------------------------------------------------------

    # In certain cases, I want to cold_start the model directly from the PORTALS call instead of powerstate
    powerstate.transport_options["cold_start"] = cold_start

    # Multi-fidelity: if the optimizer chose a fidelity_level DV, round it to int and route
    # it into the transport instance via the existing evaluator_instance_attributes setattr
    # pipeline (STATEtools.calculateTransport applies these attributes to the transport
    # instance before calling .evaluate()).
    if "fidelity_level" in dictDVs:
        fidelity_level = int(round(float(dictDVs["fidelity_level"]["value"])))
        powerstate.transport_options["evaluator_instance_attributes"]["fidelity_level"] = fidelity_level

    # Evaluate X (DVs) through powerstate.calculate(). This will populate .plasma with the results
    powerstate.calculate(X, nameRun=name, folder=folder_model, evaluation_number=numPORTALS)

    # ---------------------------------------------------------------------------------------------------
    # Produce dictOFs
    # ---------------------------------------------------------------------------------------------------

    if dictOFs is not None:
        dictOFs = map_powerstate_to_portals(powerstate, dictOFs)

    # ---------------------------------------------------------------------------------------------------
    # Remove folder
    # ---------------------------------------------------------------------------------------------------
    if remove_folder_upon_completion:
        print(f"\t- To avoid exceedingly large PORTALS runs, removing ...{IOtools.clipstr(folder_model)}")
        IOtools.shutil_rmtree(folder_model)

    return powerstate, dictOFs

def map_powerstate_to_portals(powerstate, dictOFs):

    for var in powerstate.predicted_channels:
        # Write in OFs
        for i in range(powerstate.plasma["rho"].shape[1] - 1): # Ignore position 0, which is rho=0
            if var == "te":
                var0, var1 = "Qe", "QeMWm2"
            elif var == "ti":
                var0, var1 = "Qi", "QiMWm2"
            elif var == "ne":
                var0, var1 = "Ge", "Ce"
            elif var == "nZ":
                var0, var1 = "GZ", "CZ"
            elif var == "w0":
                var0, var1 = "Mt", "MtJm2"

            """
            TRANSPORT calculation
            ---------------------
            """

            dictOFs[f"{var0}_tr_turb_{i+1}"]["value"] = powerstate.plasma[f"{var1}_tr_turb"][0, i+1]
            dictOFs[f"{var0}_tr_turb_{i+1}"]["error"] = powerstate.plasma[f"{var1}_tr_turb_stds"][0, i+1]

            dictOFs[f"{var0}_tr_neoc_{i+1}"]["value"] = powerstate.plasma[f"{var1}_tr_neoc"][0, i+1]
            dictOFs[f"{var0}_tr_neoc_{i+1}"]["error"] = powerstate.plasma[f"{var1}_tr_neoc_stds"][0, i+1]

            """
            TARGET calculation
            ---------------------
                If that radius & profile position has target, evaluate
            """

            dictOFs[f"{var0}_tar_{i+1}"]["value"] = powerstate.plasma[f"{var1}"][0, i+1]
            dictOFs[f"{var0}_tar_{i+1}"]["error"] = powerstate.plasma[f"{var1}_stds"][0, i+1]

    """
    Turbulent Exchange
    ------------------
    """
    if 'Qie_tr_turb_1' in dictOFs:
        for i in range(powerstate.plasma["rho"].shape[1] - 1):
            dictOFs[f"Qie_tr_turb_{i+1}"]["value"] = powerstate.plasma["QieMWm3_tr_turb"][0, i+1]
            dictOFs[f"Qie_tr_turb_{i+1}"]["error"] = powerstate.plasma["QieMWm3_tr_turb_stds"][0, i+1]

    return dictOFs

def analyze_results(self, plotYN=True, fn=None, cold_start=False, analysis_level=2, onlyBest=False, tabs_colors=None,):
    if plotYN:
        print("\n *****************************************************")
        print("* MITIM plotting module - PORTALS")
        print("*****************************************************\n")

    # ----------------------------------------------------------------------------------------------------------------
    # Interpret stuff
    # ----------------------------------------------------------------------------------------------------------------

    portals_full = PORTALSanalysis.PORTALSanalyzer(self)

    # ----------------------------------------------------------------------------------------------------------------
    # Plot full information from analysis class
    # ----------------------------------------------------------------------------------------------------------------

    if plotYN:
        portals_full.fn = fn
        portals_full.plotPORTALS(tabs_colors_common=tabs_colors, plot_transport_models=analysis_level>2)

    # ----------------------------------------------------------------------------------------------------------------
    # Running cases: Original and Best
    # ----------------------------------------------------------------------------------------------------------------

    if analysis_level >= 3:
        portals_full.runCases(onlyBest=onlyBest, cold_start=cold_start, fn=fn)

    return portals_full.opt_fun.mitim_model.optimization_object
