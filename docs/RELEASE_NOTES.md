# v5.4.0 — PORTALS-CGYRO run control, harvest database, MAESTRO boundary and TRANSP control

This release is centered on running nonlinear gyrokinetics inside PORTALS for days without supervision. PORTALS-CGYRO
gains a run-control layer (`gk_control`): a cost guard that stops radii far above their target, in-link continuation of
wall-hit radii, `load_balance: extra_points` with SLURM arrays, `mitim_kill_cgyro`, a live view of the evaluation still running, restart
pruning, selectable flux averaging, CGYRO on CPU-only machines and an FFT-friendly radial grid, together with a long
list of fixes to submission, re-attachment and SLURM polling found in long production chains. Every code evaluation of a
PORTALS or MAESTRO run can now be archived into a per-user harvest database. MAESTRO gets a single `bc` beat for the
boundary condition, a prescribed-equilibrium and frozen-field TRANSP mode, graded pruning, scan interpretation and
several initializer and EPED improvements, and `to_profiles` from TRANSP now carries fast ions, particle sources and
all power channels. New experimental-data access (DIII-D and C-Mod through MDSplus), RAPIDS with user gradient
scalings, and PORTALS-GX complete the release.

### New Features

*   💥 **PORTALS can save its figures after every evaluation.** `solution.plot_after_each_evaluation: true` refreshes
    `Outputs/figures_saved/` with the PNGs of `mitim_plot_portals --full --save` each time new evaluations are in
    (before the surrogates are fitted), to follow long runs (e.g. PORTALS-CGYRO) without loading them.

*   💥 **Nonlinear CGYRO: CPU-only machines, FFT-friendly radial grid and better multi-node decomposition.** On
    machine blocks with `gpus_per_node: 0`, `resources_per_call` is CPU cores per radius, split into MPI ranks x
    `allocation.omp_threads_cpu` threads, with one SLURM array element per radius (example:
    `tests/capability_tests/cgyro_08_run_cpu.py`). `transport.options.cgyro.run.preprocess_options.fft_friendly` (true
    in the PORTALS namelist template) moves `BOX_SIZE`/`N_RADIAL` to the nearest grid with a fast radial FFT length
    (11-28% cheaper per a/cs on A100), within `fft_tol` (6%); a changed grid needs a cold start. On multi-node radial
    calls, `TOROIDALS_PER_PROC` is now the smallest valid value whose toroidal group count fits within one node's
    ranks (Perlmutter, 8 A100 over 2 nodes: step time 129.1 -> 101.6 s); an explicit value in `extraOptions` is still
    respected.

*   🖥️ **Typed GPU requests in SLURM machine blocks**: new optional key `gres` in a machine's `slurm` block of
    `config_user.json` (e.g. `"gres": "gpu:a100:4"`) writes `#SBATCH --gres=...` instead of `--gpus-per-node`, for
    partitions that only accept typed GPU requests (heterogeneous GPU pools, multi-partition submissions).

*   🔬 **Experimental data from DIII-D and C-Mod (MDSplus)**: new `mitim_tools/experiment_tools/` pulls time
    traces, EFIT equilibria (and GEQDSK files) and profiles (DIII-D Thomson/CER; C-Mod Thomson, HIREXSR Ti and
    rotation) via the pure-python `mdsthin` client (optional extra: `pip install mitim-fusion[mds]`) over one reused
    SSH tunnel with on-disk caching; access is set once in a new `"mdsplus"` block of `config_user.json`.
    `overview(...)` draws traces, flux surfaces and window-averaged profiles, and `overview_together([ov_cmod,
    ov_diiid])` overlays both machines. For DIII-D, `DIIIDExperiment(shot, time, …)` adds QUICKFIT profile fits
    (optional, `pip install mitim-fusion[quickfit]`) and `to_gacode()` into an `input.gacode`. See
    `tests/capability_tests/diiid_01_fetch_and_plot.py`, `diiid_02_experiment_class.py` and
    `cmod_01_fetch_and_plot.py`.

*   💥 **Stopping hopeless CGYRO radii of a running PORTALS evaluation, by hand or automatically.**
    `mitim_kill_cgyro <portals folder>` lists each radius of the evaluation in flight; `--rho ...` or `--all` asks the
    chosen radii to stop. Each one ends right after its next restart write (later iterations can still warm-start from
    it), is accepted as finished, and its fluxes are averaged over the simulated trace. The new
    `transport.options.cgyro.run.cost_guard` (off by default) does it automatically: the watchdog stops a radius whose
    wall cost per a/cs is high while its heat flux stays far above the turbulent target (a single burst or a
    still-rising flux does not trigger it), and a Cash-Karp abort while over-driven is accepted the same way
    (`accept_abort`). Thresholds are in `templates/namelist.portals.yaml`; the guard needs `python3` on the compute
    node.

*   💥 **Claude Code agent `portals-cgyro` shipped in `.claude/agents/`: an operator for live PORTALS-CGYRO
    runs.** It checks each radius' cost per a/cs, time step and saturation, stops hopeless radii with
    `mitim_kill_cgyro` only under a written rule, and holds chains whose links keep failing. It never changes
    physics or grids and never deletes data, and it writes one line per action to `Outputs/agent_actions.log`.
    For a watch lasting days: `claude --bg --agent portals-cgyro "Watch <run folder> on <ssh alias>"`.

*   💥 **Opt-in pruning of CGYRO restart files once a PORTALS run converges.** New namelist knob
    `transport.options.cgyro.prune_restarts_at_convergence` (default `false`): when the run stops on a
    convergence criterion, the restart files of every evaluation except the result one are deleted
    (outputs, traces and harvest records are untouched). `mitim_prune_portals <folder> [--apply]
    [--keep best|last] [--force]` does the same on a finished run, dry-run by default.

*   💥 **New tabs in `mitim_plot_portals --complete`: live CGYRO evaluation, near-identical evaluations, fluxes
    vs gradients.** "CGYRO live" reads the in-progress outputs of the evaluation in flight (remote scratch over SFTP,
    nothing is written) and plots per radius the Qe/Qi/Ge traces with the averaging window and turbulent target, the
    cost of 1 a/cs, the age of the last output and the time left to `MAX_TIME`. "CGYRO near best" / "CGYRO near last"
    draw the evaluations whose gradients sit within 10% of the best (last) one back to back. "Fluxes vs Gradients"
    (`PORTALSanalyzer.plotFluxesVsGradients()`) scatters every evaluated flux against every evolved gradient, one
    color per radius, with 1-sigma error bars; `flux_type` selects turbulent (default), neoclassical or the sum.

*   💥 **Harvest: archive every code evaluation of PORTALS/MAESTRO runs into a per-user database** (`harvest:
    {enabled, file, scan_trick_members}` in the PORTALS namelist or `maestro.harvest`; file from `harvest.file` or
    `preferences.harvest_file`, with neither set the run is not harvested). Every TGLF/NEO/CGYRO/GX/QuaLiKiz run and
    every full-EPED evaluation is stored as an input -> output record with its provenance, staged per run and pushed
    at the end into a netCDF-4 file. `mitim_harvester <folder>` pushes a dead run or rebuilds the file, and
    `--from-disk` backfills runs made without harvest; `mitim_plot_harvest` and `HARVESTtools.harvest_database` load,
    plot and write records back as input files. Example: `portals_04_harvest.py`.

*   💥 **Selectable time-averaging of nonlinear CGYRO/GX fluxes**: new `read.averaging` block
    (`transport.options.{cgyro,gx}.read.averaging`) with `method: fixed | quends | howard_gkav` (classic `tmin`
    window, Sandia QUENDS transient trim, or N.T. Howard's stationarity scan) and `uncertainty: acf | quends`
    (autocorrelation vs block-mean standard error). The window per radius is written to `fluxes_turb.json` and shown
    in an "Averaging" tab and `mitim_plot_cgyro --averaging`. Example:
    `tests/capability_tests/cgyro_07_flux_averaging_methods.py`.

*   💥 **Thermal D-D neutron rate**: new `PLASMAtools.sigmav_dd_neutron` (Bosch-Hale
    D(d,n)3He parametrization [Bosch & Hale, Nucl. Fusion 32 (1992) 611, Table VII]) and
    `mitim_state.derived['ndd_thermal']` — volume-integrated thermal D(d,n)3He neutron rate (n/s)
    from the thermal deuterium population. Validated against interpretive-TRANSP THNTX_DD on
    DIII-D runs (agreement 0.94-1.04). MITIM's fusion power remains DT-only.

*   💥 **Separatrix initializer from `rz_boundary_file` now shape-faithful**: the boundary fitted from the R,Z
    file carries its FULL MXH moments into the initial state (`shape_cos0+`/`shape_sin3+`, previously zeroed), and the
    `delta`/`zeta` scalars are written in the GACODE-MXH convention (delta = sin(s1), zeta = -s2) instead of the
    geometric squareness (an ARC pointed double-null boundary was over-rounded by +24% in cross-section area; now
    +0.2%). Analytic (scalar) separatrix initialization is unchanged.

*   💥 **MAESTRO boundary-condition beats unified into a single `bc` beat**: `beat_type: bc` with `method:
    confinement | sharpness` replaces the separate beat types: common knobs (location, servo/relaxation, density
    treatment) at the `parameters_prepare` top level, method-specific ones in
    `confinement_parameters`/`sharpness_parameters` (misplaced or unknown keys now raise); numerics are bit-identical.
    New method `betap`: closed-form Te_bc from a prescribed edge poloidal-beta gradient d(beta_p)/d(psi_N) (default
    2.0). New knobs: `relaxation` (default 1.0 = previous behavior) blends the applied Te_bc with that of the previous
    bc beat; `servo_mode: response_fit` takes the step from a local linear fit of the delivered H or xi against the
    previously applied Te_bc; and, for `confinement`, `sep_max_frac` caps the applied separatrix Te/Ti at
    `sep_max_frac * Te_bc`, so that with `Te_bc_min_Tesep_factor: null` (default floor 1.2 x Tesep) Te_bc can go
    arbitrarily low.

*   💥 **SOL / separatrix estimates collapsed into `mitim_state.calculate_sol()`**: always computes the legacy
    2-point `Te_lcfs_estimate` (now DEPRECATED: its `Bp = eps*Bt/q95` is ~2.4x below the true outboard-midplane
    value), the new `Te_lcfs_2pt` (same model with the exact `Bpol_omp`) and, with `lengyel=True`, the
    extended-Lengyel `Te_lcfs_lengyel` (optional `[lengyel]` extra; `mode='seeded'` = the package's detachment-seeded
    driver, `mode='clean'` = unseeded pure conduction at the state's own Zeff). Teaching script:
    `tests/capability_tests/profiles_02_sol_estimates.py`.

*   💥 **MAESTRO scan interpretation** (`mitim_modules.maestro.utils.MAESTROscan` + new
    `mitim_plot_maestro_scan` CLI): scan-level analysis of a folder of `case_*` MAESTRO runs —
    seed-spread violin panels of performance scalars (seed-only spread; deterministic scan inputs
    split into x-axis/color series, benchmark runs overlaid at interpolated positions), per-seed
    profile-spread figures with per-seed Pfus readouts, per-beat evolution traces, cumulative
    beat timing (wall time or CPU-hours) with a reference run's chain, and a per-case PDF report.

*   💥 **MAESTRO initialization: fewer inputs to guess**: with `initialization_type: geqdsk`, Ip and a left
    `null` are read from the equilibrium file itself (|CURRENT| in MA; a = separatrix half-width) for the fGped ->
    neped conversion; explicit values still take precedence. `profiles_initialization.parameters.BetaN` now accepts
    `"H98y2"` or `"H89p"` (optionally with a target, e.g. `"H98y2=1.1"`): an achievable BetaN is estimated by
    inverting the tau_E scaling with the engineering parameters (loss power = Paux only, so on the low side), so
    engineering scans no longer need a per-case guess.

*   💥 **EPED physics-based stability rule** (`postprocess_eped` rule `'W'`, exposed in `EPED.read()` and the
    MAESTRO eped-beat knob `stability_rule`): the pedestal can now be selected with the EPED1 diamagnetic criterion
    gamma > C*omega_*pi(n)/2 (C = 1 is EPED1 as published) instead of the flat gamma/omega_A > 0.03 cut;
    `stability_threshold = None` resolves per rule. A launch whose num_heights x num_modes would overflow the EPED
    runner's silent 1024-job table now asks for confirmation at submission.

*   💥 **MAESTRO transp beat: prescribed equilibrium, frozen-field mode and ITER seed**:
    `machine_initialization: null` hands TRANSP the state's own nested flux surfaces as data (LEVGEO=8): no TEQ seed
    machine and no shape morph, so any target shape works from t=0. `frozen_field: true` additionally pins q to the
    input (no GS solve, no current diffusion), turning the beat into a pure source calculator (TORIC/NUBEAM). With a
    seed machine, `machine_initialization: ITER` is now available, and reactor-scale targets (ARC-class) should morph
    from it rather than from CMOD. Test: `tests/dev_tests/test_transp_prescribed_eq.py`.

*   💥 **MAESTRO lengyel beat: `mode: 'clean'` and multiple diluting impurities**: the clean mode applies the
    non-detached forward-conduction separatrix temperature (the package-native clean-Lengyel mode above) to the
    profiles WITHOUT touching densities/impurities, giving the bc beat a physics-based Tsep scale instead of the
    namelist constant. `parameters_prepare` also accepts list-valued `dilution_impurity_species`,
    `dilution_impurity_charges`, `dilution_impurity_masses` and `dilution_impurity_min_concentrations` (same length):
    each species is added as thermal if missing and floored to its minimum concentration. Test chain:
    `tests/dev_tests/test_lengyel_clean_beat.py`.

*   💥 **MAESTRO graded pruning** (`maestro.prune_level`, 0-3, replacing the `keep_all_files` boolean): 0 keeps
    everything; 1 drops per-beat execution scratch nothing reads back, with every plot tab intact; 2 also wipes
    `run_<name>/`; 3 adds the PORTALS output prune and the initializer prune. Overridable per beat
    (`maestro.<beat>.prune_level`); `mitim_prune_maestro --level N` applies any level to a finished run, and
    `mitim_plot_maestro` shows placeholder tabs on pruned runs.

*   💥 **MAESTRO fixed thermal helium-ash support with explicit gates**: `plasma.species.mix`
    now accepts `fixed_helium_ash` with `fHe/ZHe/AHe`, and TRANSP applies helium as a separate
    impurity contribution in the same low-Z closure flow as other impurities only when the gate is
    enabled. Lengyel adds optional `parameters_prepare.lengyel_fixed_helium_ash` (bool): when true,
    helium is added as a second fixed impurity species; defaults preserve legacy behavior.

*   🎯 **MAESTRO PORTALS beats: seed from the previous best and stop chains that do not converge**: new
    `first_point` knob (`previous_best` default, `flux_match`, `namelist`): the beat starts from the incoming state's
    gradients with a single training point, because the flux-match seed against the previous surrogate often landed
    subcritical. New `maestro.max_unconverged_portals_beats` stops a chain (remaining beats skipped, still finalized,
    `Outputs/maestro_stopped.txt`) once that many PORTALS beats ended unconverged (`null` = never); beats with
    `count_unconverged: false` (the template's `portals_soft`) are not counted.

*   💥 **PORTALS-GX runs end to end, on 1-N GPUs per radius.** GX as PORTALS turbulence model now completes
    evaluations (flux collection, Qie from GX's electron turbulent heating, harvest), with presets
    `Nonlinear_reduced2_analogue` / `Nonlinear_reduced3_analogue` matched to CGYRO's ky grid, box and kx range,
    `restart_from_cases` warm starts (t_max is added time, as CGYRO's MAX_TIME), resume of preempted array
    elements from their own checkpoint, and multi-GPU radii that scale ~ideally (2.06x/4.07x on 2/4 A100).

*   💥 **RAPIDS can take its core gradients from a user scaling.** `rapids_evaluator(..., core_scaling=fn)` calls
    `fn(p, rhotop, imposed=None) -> {'aLTe', 'aLTi'}` at the pedestal top at every iteration of the BetaN loop (the
    given `core` is then only the first guess; `thr_scaling`, `scaling_start`); MITIM ships no scaling. New default
    `require_power_through_top=True`: a case that radiates more than it is heated inside the pedestal top is not a
    solution and raises. Example: `tests/capability_tests/rapids_01_scenario_evaluation.py`.

*   ✨ **PORTALS-CGYRO SLURM-array runs (`run_type: "submit"`): `load_balance: extra_points` and in-link
    continuation of wall-hit radii.** A radius whose array element finishes while the slowest radius still leaves
    enough time gets its extra case as its own job, harvested into `Outputs/extra_points.csv` as in bash mode; extras
    are submitted with `--nice` and wait while any of the user's main CGYRO jobs is pending (`extra_points.nice`,
    `yield_to_pending_mains`, `rescues_first`). With `rescue_interrupted`, an element that ends
    TIMEOUT/PREEMPTED/NODE_FAIL after a restart write is resubmitted in place to its original end time
    (`max_continuations_per_rho`, default 2) instead of failing the link. Optional `allocation.qos_cap`/`fallback_qos`
    move submissions above a per-user QOS cap to a fallback QOS.

*   ✨ **BO batches with several acquisition picks.** `strategy_options.RandomFillAroundEach` (default false):
    the random points that complete a batch up to `points_per_step` are split evenly between boxes of size
    `RandomRangeBounds` around every acquisition pick instead of all around the best one.
    `optimizer_options.botorch.joint_init: "good"` (with `sequential_q: false`, `keep_best > 1`) builds each restart's
    starting batch from the best single points, spread apart, instead of random batches; `batch_limit` /
    `init_batch_limit` score and optimize in chunks (lower peak memory). Example:
    `tests/capability_tests/optimization_02_batch_acquisition.py`.

### Bug Fixes

*   🐛 **A remote session no longer blocks a driver when the server stops answering.** Every paramiko call that waits
    on the server is bounded (`FARMINGtools.SSH_CONNECT_TIMEOUT`, `SSH_BANNER_TIMEOUT`, `SSH_AUTH_TIMEOUT`,
    `SSH_CHANNEL_OPEN_TIMEOUT`, `SFTP_IDLE_TIMEOUT`); a timeout is a transient error, so the session is rebuilt and
    retried. A laptop driver had sat 10-15 min in `open_sftp` (paramiko's channel-open default is 1 h) and stopped polling.

*   🐛 **A code launched through SLURM on a machine whose `slurm` block names no partition (Perlmutter: qos, account,
    constraint) is no longer capped to the driver's own allocation.** `cores_per_node` was cut to the CPUs of the
    driver job, which refused multi-node CPU launches (64 nodes). Any non-empty `slurm` block now counts as a SLURM launch.

*   🐛 **PORTALS-CGYRO submission robustness fixes** (reattach, stall-rescue, in-place-rescue and read paths).
    Truncated runs are no longer accepted as finished: every radius must carry CGYRO's completion marker (`EXIT` in
    `out.cgyro.info` or `mitim_budget.tag`) in bash, submit/fetch and re-attach modes, and a crashed radius ends with
    a non-zero exit code. A radius continued in its own folder has its output binaries cut to the restart output, runs
    only its remaining time and keeps writing checkpoints; a restart write broken by a filesystem outage is repaired
    from `bin.cgyro.restart.old`; radii that already finished in the scratch folder are not relaunched. Status polls
    keep polling on states such as `REQUEUED` or `CONFIGURING`, wait for rescue jobs, and read a deleted scratch
    folder as a gone job. Without a terminal, a failed CGYRO read raises instead of asking whether to run `cgyro -t`.
    In bash mode, radial calls sharing a node each own their GPU(s).

*   🐛 **SLURM jobs of GK runs: no cross-talk between runs, and a radius stopped on purpose is not FAILED.** A
    driver without a recorded jobid fell back to `squeue -n <name>` / `scancel -n <name>` and could follow or cancel
    another run's `cgyro_ev<N>` job; both now take only the jobs submitted from this job's folder, and GK jobs are
    named after their run (`cgyro_<run folder>_ev<N>`; MAESTRO `<case>_<Beat_n>`). A radius stopped and accepted by
    the watchdog (`mitim_budget.tag`: `wall_budget`, `mitim_kill_cgyro`, cost guard) ended with status 143, so `sacct`
    reported FAILED; it now exits 0.

*   🐛 **RAPIDS geometry and heating on the new design**: the toroidal flux (and so rho and B_unit) is now that of the
    vacuum field on the rescaled surfaces (B_unit was ~30% low against MAESTRO), the RF power delivered equals the
    requested one on the new geometry (it was ~36% short), and species missing from the radiation table are renamed to
    the closest-Z ion as in MAESTRO's PORTALS beats (shared `TRANSFORMtools.enforce_impurity_radiation_existence`).
    RAPIDS results change: older databases do not reproduce.

*   🐛 **Reading standalone CGYRO runs works again and returns fluxes in physical units**: `mitim_plot_cgyro` (and any
    `CGYRO()` built without radii) read nothing since the 2026-09-22 SIMtools refactor. Runs prepared by MITIM
    (PROFILE_MODEL=1) gave `QeMWm2`, `QiMWm2`, `MtJm2` = 0: the gyroBohm units now come from the `input.gacode` /
    `input.gacode_torun` next to the run, or from `read(input_gacode=...)`. `Ggb` is in 1E20/s/m^2. A run killed
    while writing an output step (field files one time slice longer than `out.cgyro.time`) no longer crashes the read.

*   🐛 **GK flux averaging: the autocorrelation lag is now the first 1/e crossing of the ACF**, not the lag closest
    to 1/e anywhere in it. Error bars shrink where the old estimate had picked a late lag.

*   🐛 **TRANSP no longer crashes with a floating-point error at the first NUBEAM call**: the limiter and vessel handed
    to TRANSP were a placeholder circle of radius 2·R0, far enough from a small machine-initialization seed for the
    psi(R,Z) extrapolation to overflow (seen on MAESTRO designs with a = 1.0 m, R/a = 4.0). They are now a rounded box
    enclosing the plasma boundary of every time slice with a 0.3·a margin (`TRANSPhelpers.enclosing_wall`).

*   🐛 **MAESTRO Lengyel beat no longer shifts fast-ion temperatures**: the new separatrix temperature is applied to
    electrons and thermal ions only. Fast species were shifted by their own edge value (2/3 W/n where n -> 0, which a
    TRANSP conversion can leave at thousands of keV), giving negative alpha temperatures and a total pressure
    (`ptot`, beta_N) below the thermal one in chains without a pedestal top.

*   🐛 **SLURM polls of PORTALS-CGYRO no longer misread a queued or unanswered job**: a PENDING element whose
    folder holds older files was scancelled as "stalled" when `sacct` had no record yet (the guard now falls back to
    `squeue`), and `squeue` printing nothing (slurmctld timeout) was read as "job finished", so drivers fetched arrays
    still running and died with "CGYRO returned without finishing". "Not found" is now believed only when `squeue`
    answers, and it is re-polled once 60 s later.

*   🐛 **Batch runs survive SLURM step refusals instead of dying at a prompt**: inside an allocation, a dispatch
    whose srun was refused ("Unable to create step", seen on Perlmutter for the NEO call of PORTALS-CGYRO chain links)
    is re-run after 60/120/240 s; if outputs are still missing, a non-interactive run raises `MissingOutputsError`
    instead of prompting. Once a job is past its `--time-min`, Perlmutter refuses every new step: the waits are then
    skipped, a job submitted with `--time-min` is warned at its first dispatch, and NEO re-runs at once without srun
    (identical outputs).

*   🐛 **C-Mod TRANSP/MAESTRO paths import again off the PSFC workstations**: `CMODtools` imported `eqtools` from a hardcoded workstation path at module load, so the C-Mod branches of `NMLtools` (namelist structures, ICRF antennas), `TRANSPbeat` and `TRANSPhelpers` failed with `ModuleNotFoundError` anywhere else. The workstation-only retrieval (MDSplus trees, IDL, scrunch2) and its scripts are removed; `getTRANSP_MDS` now reads TRANSP runs through `CMODConnection`.

*   🐛 **PORTALS radiation target: a thermal species missing from `radiation_chebyshev.csv` (e.g. `B`, or a
    `LUMPED` ion) no longer removes its own bremsstrahlung from the total.** The line term was
    `Pcool(table species) - brems(all species)`, so an absent species turned its bremsstrahlung into negative
    line radiation (ARC V3A with boron: -10 MW; with a lumped impurity: -12 MW). The subtraction now covers only
    the species in the table; absent species radiate pure bremsstrahlung. Runs with every species in the table
    are unchanged.

*   🐛 **`load_balance: extra_points` no longer throws away extra cases that ran to `MAX_TIME`.** Only
    extras stopped by the watchdog (`mitim_budget.tag`) were kept, so the ones that finished on their own,
    the best converged, were discarded and never reached `Outputs/extra_points.csv`. An extra is now kept
    if CGYRO wrote its `EXIT` line or it was stopped past `min_time`.

*   🐛 **MITIM-launched CGYRO no longer dies at startup on OpenMPI 5 builds** (`MPI_FILE_WRITE_AT in
    cgyro_write_hosts failed`, e.g. laptop pixi and Perlmutter CPU builds). The MPI-IO backend was forced
    to `romio321`, which only OpenMPI 4 ships; it is now `OMPI_MCA_io=^ompio`, which keeps ROMIO (fast on
    NFS) under any OpenMPI version and is ignored by MPICH.

*   🐛 **POPCON initialization from a plasma state was silently wrong in three places**:
    `MITIMpopcon.update_from_gacode` hardcoded `areal_elongation = 1.5` (the popcon volume did not follow the state),
    built the density-peaking offset with the wrong sign (on an ARC case the peaking came out 44% too high and P_fus
    47% too high), and picked impurity species by an ordinal enum, mapping a lumped Z = 5.3 impurity to Lithium.
    Species are now looked up by atomic number (`closest_cfspopcon_species`) with the concentration rescaled to
    preserve n_z*Z.

*   🐛 **NEO-VGEN ExB shear no longer spikes at the last predicted radius**: with
    `transport.options.neo.vgen_exb_shear` active, the prescribed edge beyond the outermost predicted radius put a
    gradient kink one grid point out, and the `VEXB_SHEAR` handed to TGLF spiked at the boundary control point,
    suppressing the boundary turbulent flux several-fold. New knobs in `vgen_exb_shear`: `edge_treatment:
    continue_core` runs VGEN on a copy whose edge is a C1 continuation of the core, and `smooth_profiles` controls the
    pre-VGEN spline. The default `edge_treatment: prescribed` keeps the previous behavior.

*   🐛 **TRANSP `to_profiles` now carries fast ions, particle sources and all power channels**:
    NBI-heated extractions lost the beam species and thermal H (JET DT 42847V04: ~12% of the pressure missing); one
    `[fast]` species per injected isotope is now written with a pressure-consistent temperature, and the fast alphas
    of the `nalpha=1` analytic model (NUBEAM off) are no longer dropped with their heating. `qpar_beam` and
    `qpar_wall` were left at zero, so PORTALS density predictions ran against a Gamma=0 target. Total radiation is
    pinned to TRANSP's `PRAD` (the internal `PRAD_BR/CY/LI` split is only 5-20% of it on decks with measured
    radiation), `qrfe`/`qrfi` sum ICRH+ECH+LH, and `qioni` carries `-P0NET`. Multi-valued `AIMPS` lines are now parsed
    (Ar came out A~36 instead of 40).

*   🐛 **Headless MAESTRO `--save` no longer killed by matplotlib's Qt backend**: on SLURM
    nodes without a display, matplotlib could pick Qt/xcb and SIGABRT the whole process
    during summary-report generation (nodes missing `libxcb-cursor0`), marking a
    physics-complete run as FAILED. `mitim_run_maestro` now forces the Agg backend on
    headless Linux (explicit `MPLBACKEND` still wins; macOS untouched).

*   🐛 **TRANSP launches survive two cluster-side failures**: when the apptainer container is denied the
    InfiniBand/RDMA queue-pair at mpirun startup (a transient, node-dependent failure), `checkUntilFinished`
    relaunches the run (up to 2 attempts) instead of stopping the chain. MPI TRANSP submitted via sbatch on
    hyperthreaded partitions crashed at startup ("mpirun ... no available cpus in the allocation") because `--ntasks
    N` buys N hyperthreads; the new `cpus_per_task` argument in `defineRunParameters()` (also via `transp_run.run()`
    and the transp-beat run kwargs; default None) is set to 2 there.

*   🐛 **NEO: no more 60 s waits per retrieval, and no silent failure at extreme Ti/Te**: `out.neo.rotation`
    was listed as a mandatory output although NEO never writes it with `ROTATION_MODEL=1`, so each retrieval slept 60
    s and re-pulled every output (~3.7 h of pure sleep in a 14-beat MAESTRO chain); it is now optional. With zero
    rotation, the Sonic preset's `ROTATION_MODEL=2` could fail to converge for Ti/Te ≲ 1e-2 and exit 0 with empty
    transport files; `to_neo` now selects model 1 when w0≡0 (identical fluxes), and the empty-output error includes
    the reason NEO wrote to `out.neo.run`.

*   🐛 **TRANSP beat wrote a negative ICRF antenna frequency for negative-`bcentr` states**:
    `frqicha` was derived from the signed field, so any state stored with the opposite sign
    convention (legitimate in gacode) got `frqicha < 0` in the deck; the resonance condition
    only involves |B| (field direction reaches TRANSP via `nlbccw`), so |bcentr| is now used.

*   🐛 **MAESTRO Transition tabs showed spurious flux-surface offsets between beats with
    different radial grids**: the equilibria overlay picked surfaces by nearest-grid-point
    snap, so two states with different rho grids drew rings at different surfaces — up to
    half a grid spacing (~5 mm) of fake geometry "drift". Surfaces (and the psi_N=0.995
    curve) are now interpolated at the requested coordinate; only real differences remain.

*   🐛 **MAESTRO initializer: delivered auxiliary power and unreachable BetaN**: with the freegs profile
    correction, sources were normalized on the solved flux surfaces but the geometry was then overwritten without
    renormalizing: delivered/requested fell to ~0.96/0.88/0.83 at kappa_sep 1.5/1.735/1.97; the aux channels are now
    renormalized against the written geometry. When the BetaN target is unreachable at low density and the seed
    exceeds TRANSP's 100 keV input ceiling (TRDAT `CKDRNG` rejection), the target is now lowered by 25% and re-solved
    until the on-axis temperature is TRANSP-safe. `BetaN: null` no longer crashes the pressure guess.

*   🐛 **MAESTRO chains with restarted or repeated TRANSP beats**: a restarted TRANSP beat staged the previous
    attempt's outputs into the new run and aborted at NSTEP 1; staging is now a whitelist of the actual inputs (ufiles
    + namelist), so re-running a MAESTRO folder needs no manual cleanup. A chain with two or more TRANSP beats and a
    frozen boundary failed in `write_ufiles` with a ragged-array `ValueError`; the frozen curve is now tagged per time
    slice and stores the plasma boundary (last time slice) instead of the machine-initialization one. Batch failures
    in the TRDAT and CDF-retrieval paths raise with the diagnosed cause instead of a blank "interactive response
    required".

*   🐛 **TGLF `processDominated` returned TEM values under the ETG keys**: `g_ETG_max`/
    `k_ETG_max`/`f_ETG_max` were copies of the TEM maxima (so `eta_ITGETG` always equalled
    `eta_ITGTEM`); the ETG-range values computed in the same function are now returned.

*   🐛 **MAESTRO EPED beat: teped-lowering retries now also fire on NaN returns**: full EPED can
    complete but return NaN when the marginal point falls outside the explored `TEPED_BOUND`
    window (e.g. low-shaping/low-Ip cases unstable already at the window floor); this bypassed the
    retry loop and killed the beat on the first attempt. Such returns now get the same
    floor-lowering retries as the exception path, and the final error reports the EPED inputs.

*   🐛 **MAESTRO PORTALS beats: best evaluation handed forward, frozen ranges and resume**: with only the
    Ricci stop active (`maximum_value: null`, `minimum_inputs_variation: null`), `getBest()` failed silently and the
    LAST evaluation of an unconverged beat was carried to the next beat; the min-residual point is now handed forward.
    `use_previous_ranges` wrote the frozen ranges to a key PORTALS never reads, so every beat re-boxed around its own
    seed gradients; they now go into the portals namelist overlay on the active grid. A beat resumed after a mid-write
    SLURM kill no longer dies: `optimization_extra.pkl` is written atomically and a missing `optimization_object.pkl`
    warns instead of prompting.

*   🐛 **`optimization_data.csv` no longer corrupts after a re-evaluated point**: rows were
    addressed by their `Iteration` value through a DataFrame label, and a candidate coincident
    with an earlier evaluation got no row, after which every later write landed on the wrong row
    (blank-y rows, y under the wrong x, missing evaluations; 388 of 535 lmodes_v6 beats). The table
    now keeps one row per evaluation (`Iteration` = index in the training set) and the evaluator
    writes y by evaluation index.

*   🐛 **Blocking SLURM job arrays no longer lose their slowest tasks**: `sbatch --wait` on an array returns when
    the last-started task ends (seen on engaging), after which MITIM retrieved and deleted the scratch folder
    under the tasks still running. The execution script now waits until no task of the array is queued.
    Multi-rank GX also writes its parallel-HDF5 output without Open MPI's NFS locks, which stalled it.

*   🐛 **PORTALS convergence is decided by the Ricci metric alone**: a run stopped by stagnating inputs
    (`minimum_inputs_variation`) or by the residual target with Ricci above `ricci_value` was flagged converged
    (`MITIM_BO.converged`, MAESTRO's `portals_converged.txt`). Such beats now count toward
    `maestro.max_unconverged_portals_beats`, keep their CGYRO restarts under `prune_restarts_at_convergence`, and
    need `--force` in `mitim_prune_portals`. Stopping itself is unchanged.

*   🐛 **PORTALS-CGYRO start-up restarts stored once**: the simple-relax evaluations promoted into `Execution/`
    now hard-link their CGYRO/GX restart files to the `Initialization/` originals instead of copying them
    (about 13-15 GB saved per run); `mitim_prune_portals` keeps every name of the kept data and counts it once.

### Changes for developers (internal execution)

*   🔎 **PORTALS-CGYRO submission and run control reorganized into named objects (behaviour-preserving).**
    `FARMINGtools`, `SIMtools`, `CGYROtools` and `transport_cgyro` (1970 → 700 lines) are split into named objects
    (`RetryPolicy`, `SbatchScript`, `RadialCall`/`WorkPlan`, `CompletionSpec`, `SubmissionRecord`, ...), and
    gyrokinetic run control now lives in `mitim_tools.simulation_tools.gk_control` (`markers`, `watchdog`,
    `cost_guard`, `completion`, `status`, `rescue`, `submission` with the single `GKSubmission` engine,
    `extra_points`, `live`). Old names still work; generated scripts and specs are checked byte-identical by
    `tests/dev_tests/test_gk_control_golden.py`.

### Back-compatibility considerations and defaults

*   🔮 **MAESTRO namelist keys retired**: `beat_type: sharpness` and `beat_type: confinement` are REMOVED (no
    aliases): namelists must use `beat_type: bc` with `method:`; old run folders (`run_sharpness/`,
    `run_confinement/`) are still read by `mitim_plot_maestro`/`mitim_check_maestro` with a notice.
    `maestro.keep_all_files` is deprecated in favor of `prune_level` (true -> 0, false -> 3); the boolean still works
    with a deprecation notice, and the default remains keep-everything.

*   🔮 **New MAESTRO PORTALS-beat defaults**: a PORTALS beat that follows another one now starts from the
    previous beat's best solution (`first_point: previous_best`) instead of a flux match against the previous
    surrogate; set `first_point: flux_match` to recover the old seed (`try_flux_match_only_for_first_point` is still
    accepted with a notice). The template's `exploration_ranges` in `namelist.maestro.yaml` now default to `ymax:
    4.0`, `yminymax_atleast: [null, 4]` (previously the PORTALS defaults 3.0 / [0, 2]); standalone PORTALS is
    unchanged.

*   🔮 **TRANSP `to_profiles(time_window>0)` is now a true time average**: `time_window` is the HALF-width (slices
    with |t - time_extraction| <= time_window), averages are trapezoidal in time, fast-ion temperatures come from the
    window-averaged energy and density (2/3 <W>/<n>, not <T>), and the flux surfaces are averaged slice by slice
    before the MXH fit. `time_window=0` (the default) is unchanged. Any CDF with a thermal H population above 1e15
    m^-3 now also gets an `H` thermal species, and `ptot(Pa)` (previously left at zero) is now the kinetic thermal +
    fast pressure of the written species.

---

*Thanks to everyone who contributed to this release: @AudreySaltzman, @josephb-hall. Portions of this release were developed with AI-assisted coding (Claude Code).*
