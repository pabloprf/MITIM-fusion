# vX.Y.Z — TITLE

DESCRIPTION

### New Features

*   💾 **Startup backup of `optimization_data.csv`.** Each optimization start copies the existing tabular to
    `Outputs/optimization_data_backup_<YYYYmmdd-HHMMSS>.csv` before it can be overwritten (cold start), cleaned
    (`_validate`) or rewritten, so a file truncated by a job killed mid-write can be restored.
    `evaluation_options.backup_tabular: false` turns it off.
*   📐 **Gradient metric ξ between two plasma states.** `state.gradient_metric(reference)` returns the local gradient
    metric ξ (0 = same a/LTe, a/LTi, a/Lne as the reference, 1 = saturated) of the PORTALS-TGLF validation, e.g. to score
    a PORTALS-TGLF solution against PORTALS-CGYRO. Channels, r/a radii and σ are arguments.
*   🎯 **PORTALS surrogates: large variance for evaluations far from flux-matching (on by default).** New
    `surrogate_options.training_transform` hook (callable returning the training values and variances the surrogates
    are fitted to). With `PORTALStools.training_transform_portals`, the turbulent fluxes of a radius where the heat flux misses
    its target by more than `factor` times the heat-flux target are fitted with a standard deviation of `std_fraction` times their
    value, so an early excursion no longer biases the surrogate near the solution. On by default (`training_transform: null` turns it off). The default
    `yminymax_atleast` also goes from `[0,2]` to `[0,3]`, so radii with flat seed gradients get a range that reaches flux-matching.
*   🩺 **PORTALS-CGYRO monitoring.** `mitim_kill_cgyro --status` is a read-only table that refuses any stop flag, and
    `--cancel` withdraws a stop request, saying per radius whether it may already have been acted on. The "CGYRO near
    best" tab of `mitim_plot_portals --complete` gains a cost row (wall s per a/cs). The `portals-cgyro` agent gets more
    probe alerts, a recipe for stops from inside the driver's allocation, opt-in owner stop rules, and sends the Metrics,
    near-best and live tabs at each evaluation end.


*   📏 **PORTALS-CGYRO options by radius.** `transport.options.cgyro.run.extraOptions_radial` selects radii by position
    (`"roa>=0.85": {MAX_TIME: 300}`; `roa` or `rho`, with `>=`, `<=`, `>`, `<`) and gives them their own CGYRO options, e.g. a
    shorter run or a larger radial box at the edge. A value of `extraOptions` can also be a list with one value per radius.
*   🔁 **PORTALS restart from a finished run.** `solution.restart_from_run: <folder>` restarts from a finished run (e.g. after
    changing heating or Zeff). It seeds with the gradients of its best evaluation by Ricci metric, reuses its flux surrogate
    data, and recomputes the targets of its evaluations with the new `input.gacode`, so the target surrogates do not start
    from a single point; `initial_training` is 1. Example: `tests/capability_tests/portals_07_restart_from_run.py`.
*   🛑 **Opt-in PORTALS-CGYRO stops by radius.** `run.graceful_stop_before_limit` stops the last allowed element of a
    radius at a restart write before its SLURM time limit (time left from `squeue`, margin from the measured restart
    interval) instead of ending in TIMEOUT. `run.cost_guard.stationary` stops a slow radius once its Qe and Qi are
    stationary over the last 160 a/cs (halves and slope tests, no flux-ratio clause); such a radius keeps its own std, and
    the rule works without the rest of the cost guard. Both are off by default.

### Bug Fixes

*   🐛 **TGLF and NEO results in physical units are evaluated at the simulated radius.** The `*_unn` fluxes, fluctuation
    levels, NEO bootstrap current and velocities, and the chi/D-V analyses took the gyroBohm units and profiles at the
    nearest `input.gacode` grid point instead of interpolating, off by up to tens of % near the edge on coarse grids
    (VITALS calibrations, standalone scans; PORTALS/MAESTRO fluxes were never affected, only the physical-unit TGLF tabs
    of `mitim_plot_portals --complete`). NEO momentum fluxes in physical units now use pi_gb (was s_gb / g_gb).
*   🐛 **PORTALS-CGYRO rescues keep one record per radius across driver links.** A continuation that hit its wall
    clock after the array left the queue is now continued (the evaluation used to raise); `max_continuations_per_rho`
    counts every in-place continuation, also the next link's, and a radius that spent it stops the next link with an
    error instead of a new launch; a dead job of an earlier link is never continued next to the radius's new element
    (two CGYRO jobs once wrote to one folder). A start-up node fault is resubmitted once on another node, failed nodes
    stay excluded, and the slurm `exclude` of `config_user.json` is re-read at every submission.
*   🐛 **Codes launched through Open MPI survive a refused daemon launch.** When mpirun's per-node daemon `srun` fails
    ("srun returned non-zero exit status ... from launching the per-node daemon", seen for NEO on multi-node jobs),
    the dispatch is re-run after the same waits as a SLURM step refusal instead of failing the PORTALS link, and the
    staged inputs are kept until the retry decision, so the one blocking-mode retry has something to send again.
*   🐛 **CGYRO fluxes: zero `ky_cflux` outputs and premature cost-guard stops.** All-zero `bin.cgyro.ky_cflux` outputs
    (a CGYRO write glitch on large grids) are read from `bin.cgyro.ky_flux`, with a warning, instead of pulling the
    averages down; repeated `out.cgyro.time` rows are read once. The cost guard no longer stops a radius on a flux
    stretch shorter than `window` nor while its flux is still falling (saturation test now two-sided).

*   🐛 **MDSplus fetchers no longer take real data for an absent signal.** When the server-side resample of a long raw
    node fails (it raises, or returns a scalar), the DIII-D/C-Mod fetchers read the full record once and average it
    locally instead of caching the signal as a "no data" miss; a cached miss now also records its reason.

*   🐛 **Warning when the best evaluation sits on a DV bound.** At the end of an optimization (PORTALS included), a best
    point with a DV within 1% of its range from `dvs_min`/`dvs_max` is reported in the log and in
    `optimization_results.out`; `PORTALSanalyzer` repeats it on reading and `plotMetrics` marks that gradient with a red
    open square. Such a point, converged or not, may be pinned by the bound rather than solved.

*   🐛 **Optimization and MAESTRO logs survive a resume and can be followed live.** A run resumed without `--cold` (MAESTRO:
    without `--coldstart`) appends to `Outputs/optimization_log.txt` (`maestro.log`) after a "Run resumed" line instead
    of wiping it, and the log is line-buffered: before, it stayed empty until the run ended when the run printed little.
*   🐛 **NEO and TGLF no longer fail or hang in multi-node allocations with Open MPI 5.** `mpirun` started daemons on the
    other nodes of the job, and most of several calls started at once died or hung without an error. Each call now keeps
    them on its own node (`PRTE_MCA_ras/plm=^slurm` on that call only; values you export win), and
    `call_timeout_seconds` (tglf/neo `run`, default 1800 s) ends a call that still hangs.
*   🐛 **A repeat after missing outputs re-runs only the radii that lack them.** Before, one failed radius re-ran the whole
    dispatch and overwrote its own log; that radius's folder (files under 50 MB) is now kept in `failed_attempts/attempt_<k>/`
    next to the run.

### Changes for developers (internal execution)

*   🔎 **NEW CHANGE**, description

### Back-compatibility considerations and defaults

*   🔮 **Standalone TGLF keeps every species by default.** `ApplyCorrections` now defaults to `False` (as PORTALS and
    MAESTRO already passed), so fast and low-density ions are no longer removed silently, which also left the plasma
    non-quasineutral. `ApplyCorrections=True` restores the removal, with a warning listing each removed species and the
    quasineutrality error left. PORTALS and MAESTRO results are unchanged.

---

*Thanks to everyone who contributed to this release: USER LIST. Portions of this release were developed with AI-assisted coding (Claude Code).*
