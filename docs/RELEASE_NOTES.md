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


### Bug Fixes

*   🐛 **TGLF and NEO results in physical units are evaluated at the simulated radius.** The `*_unn` fluxes, fluctuation
    levels, NEO bootstrap current and velocities, and the chi/D-V analyses took the gyroBohm units and profiles at the
    nearest `input.gacode` grid point instead of interpolating, off by up to tens of % near the edge on coarse grids
    (VITALS calibrations, standalone scans; PORTALS/MAESTRO fluxes were never affected, only the physical-unit TGLF tabs
    of `mitim_plot_portals --complete`). NEO momentum fluxes in physical units now use pi_gb (was s_gb / g_gb).

### Changes for developers (internal execution)

*   🔎 **NEW CHANGE**, description

### Back-compatibility considerations and defaults

*   🔮 **Standalone TGLF keeps every species by default.** `ApplyCorrections` now defaults to `False` (as PORTALS and
    MAESTRO already passed), so fast and low-density ions are no longer removed silently, which also left the plasma
    non-quasineutral. `ApplyCorrections=True` restores the removal, with a warning listing each removed species and the
    quasineutrality error left. PORTALS and MAESTRO results are unchanged.

---

*Thanks to everyone who contributed to this release: USER LIST. Portions of this release were developed with AI-assisted coding (Claude Code).*
