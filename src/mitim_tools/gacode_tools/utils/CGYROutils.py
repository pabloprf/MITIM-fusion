import os
import re
import json
import math
import subprocess
import scipy
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from mitim_tools.misc_tools import IOtools
from mitim_tools.simulation_tools.gk_control import markers
from mitim_tools.simulation_tools import SIMtools
from mitim_tools.simulation_tools.utils.GKaveraging import GKaverager, PRIMARY_CHANNELS, apply_ac, _grab_ncorrelation, resolve_fixed_tmin  # noqa: F401 (apply_ac/_grab_ncorrelation re-exported for callers)
from mitim_tools.misc_tools.LOGtools import printMsg as print, InteractiveTerminalError
try:
    from pygacode.cgyro.data_plot import cgyrodata_plot
    from pygacode import gacodefuncs
except ModuleNotFoundError:
    print("\t- Could not find pygacode module in this environment. Please install it if you need CGYRO capabilities", typeMsg='w')
from IPython import embed


def _resolve_gb_units_from_input_gacode(folder, roa, max_parents=3, input_gacode=None):
    """
    PROFILE_MODEL=1 CGYRO runs (the MITIM default) write rho_star_norm, q_gb_norm,
    gamma_gb_norm and pi_gb_norm = 0.0 to out.cgyro.equilibrium because the
    dimensional anchor (T_e[keV], n_e, B_unit[T], a[m]) isn't supplied. If a
    dimensional input.gacode is sitting alongside the run (or in any of its parent
    folders up to `max_parents`; `input.gacode_torun`, the state a standalone MITIM
    run was prepared from, counts too), interpolate the gyroBohm units of that state
    at the simulation's r/a (= cgyrodata.rmin) and return them -- the same
    quantities CGYRO would have computed under PROFILE_MODEL=2 with the same
    dimensional inputs (cgyro_make_profiles.F90: deuterium reference mass, B_unit, a):
        rho_sa  rho_s/a              [-]
        q_gb    n_e T_e c_s rho_sa^2 [MW/m^2]
        g_gb    n_e c_s rho_sa^2     [1E20/s/m^2]  (CGYRO's gamma_gb_norm is in 1E19/s/m^2)
        pi_gb   n_e T_e a rho_sa^2   [J/m^2]

    Caveat the caller is expected to surface to the user: the dimensionless
    inputs in input.cgyro (T_e/T_norm, n_e/n_norm, gradients, nu, ...) are not
    guaranteed to be the ones derived from this input.gacode at this radius.
    For PORTALS that consistency holds by construction; for ad-hoc
    `mitim_plot_cgyro <folder>` use it's the user's responsibility.

    `input_gacode` (a file given explicitly, e.g. `read(input_gacode=...)`) is used before
    searching next to the run.

    Returns: (dict of the four units, source_path) or (None, None) if no readable
    input.gacode is found.
    """
    folder = Path(folder)
    candidates = [folder] + list(folder.parents)[:max_parents]
    files = ([Path(input_gacode)] if input_gacode is not None else []) + [d / name for d in candidates for name in ("input.gacode", "input.gacode_torun")]
    for f in files:
        if not f.exists():
            continue
        try:
            from mitim_tools.gacode_tools import PROFILEStools
            profiles = PROFILEStools.gacode_state(str(f))
            roa_grid = profiles.profiles["rmin(m)"] / profiles.profiles["rmin(m)"][-1]
            units = {k: float(np.interp(roa, roa_grid, np.abs(profiles.derived[k]))) for k in ("rho_sa", "q_gb", "g_gb", "pi_gb")}
            return units, f
        except Exception as e:
            print(f"\t- Found {f} but could not derive the gyroBohm units from it ({type(e).__name__}: {e}); skipping", typeMsg='w')
            continue
    return None, None


def compute_box_and_nradial(
    q,
    shear,
    rmin,
    ky_min,
    L_x=90.0,
    N_radial=256,
    min_box_size=100,
    fft_friendly=False,
    fft_tol=0.06,
):
    """
    Pick CGYRO BOX_SIZE and N_RADIAL from local equilibrium quantities.

    Port of an IDL recipe: targets a radial box length of ~L_x (in the IDL
    author's convention) and ~N_radial radial modes, with N_RADIAL
    constrained so N_RADIAL/BOX_SIZE is a positive integer and N_RADIAL
    is even.

    rmin is r/a (i.e., the CGYRO RMIN parameter), ky_min is the CGYRO KY
    parameter (k_theta * rho_s at the surface). Returns (BOX_SIZE, N_RADIAL)
    as Python ints.

    fft_friendly (default False: the plain recipe above): move the pair to the nearest
    one whose radial FFT length is fast (see fft_friendly_grid); fft_tol is the largest
    relative change allowed in box length and in kx_max.
    """

    # Only the magnitude of the magnetic shear sets the box-length scale:
    # reversed-shear radii (s<0, e.g. inner hybrid/advanced-scenario points)
    # would otherwise yield negative BOX_SIZE/N_RADIAL silently written into
    # input.cgyro; exactly zero shear makes the heuristic diverge.
    shear = abs(shear)
    if shear == 0.0:
        raise ValueError(
            "[MITIM] compute_box_and_nradial: magnetic shear is zero at this radius — "
            "the box-size heuristic diverges. Set BOX_SIZE/N_RADIAL explicitly via "
            "extraOptions (or disable preprocess_options) for this case."
        )

    rhostar_int = ky_min / (q / rmin)
    box_fac = (rmin / (q * shear)) / rhostar_int
    box_calc = L_x / box_fac

    box_floor = int(math.floor(box_calc))
    box_ceil = box_floor + 1

    # Literal port of the IDL guard. The raw integer comparison only matches
    # the original "never smaller than 100 rho_s" comment when box_fac ~ 1.
    if box_floor*box_fac < min_box_size:
        box_size = box_ceil
    else:
        candidates = [box_floor, box_ceil]
        deltas = [abs(c * box_fac - L_x) for c in candidates]
        box_size = candidates[int(np.argmin(deltas))]

    r_fac = N_radial / box_size
    if (r_fac - math.floor(r_fac)) >= 0.5:
        r_test = int(math.floor(r_fac)) + 1
    else:
        r_test = int(math.floor(r_fac))
    if (r_test * box_size) % 2 != 0:
        r_test += 1
    n_radial_out = int(r_test * box_size)

    if fft_friendly:
        box_size, n_radial_out = fft_friendly_grid(box_size, n_radial_out, tol=fft_tol)

    return int(box_size), n_radial_out


def _is_smooth(n, max_prime=7):
    for p in (2, 3, 5, 7):
        if p > max_prime:
            break
        while n % p == 0:
            n //= p
    return n == 1


def fft_friendly_grid(box_size, n_radial, tol=0.06, max_prime=7):
    """
    Nearest (BOX_SIZE, N_RADIAL) to the given pair whose nonlinear radial FFT length is fast.

    CGYRO's radial FFT has 3*N_RADIAL/2 points and CGYRO flags any prime factor above 7
    ("WARNING: large prime factor" in out.cgyro.info). Such lengths cost ~20% more per radius on
    GPUs (cuFFT). Because N_RADIAL is a multiple of BOX_SIZE, a BOX_SIZE with a large prime
    (31, 38=2*19, ...) can only be fixed by moving BOX_SIZE itself.

    Candidates keep N_RADIAL even and a multiple of BOX_SIZE, and change the box length
    (L_x/rho_s = BOX_SIZE/(KY*|s|), so proportional to BOX_SIZE) and kx_max (proportional to
    (N_RADIAL/2-1)/BOX_SIZE) by at most `tol` each. The pair with the smallest worst-case change
    wins; ties go to the smaller N_RADIAL, then to more factors of 2. A pair that is already fast,
    or has no candidate within `tol`, is returned unchanged.
    """
    box_size, n_radial = int(box_size), int(n_radial)
    if n_radial % 2 == 0 and _is_smooth(3 * n_radial // 2, max_prime):
        return box_size, n_radial

    kx0 = (n_radial / 2 - 1) / box_size
    best = None
    for b in range(max(1, math.floor(box_size * (1 - tol))), math.ceil(box_size * (1 + tol)) + 1):
        for n in range(b, 2 * n_radial + 1, b):
            if n % 2 or not _is_smooth(3 * n // 2, max_prime):
                continue
            dev = round(max(abs(b / box_size - 1), abs(((n / 2 - 1) / b) / kx0 - 1)), 9)
            if dev > tol:
                continue
            key = (dev, n, -(n & -n))
            if best is None or key < best[0]:
                best = (key, b, n)

    if best is None:
        print(f"\t\t* BOX_SIZE={box_size} N_RADIAL={n_radial}: radial FFT length {3 * n_radial // 2} has a prime "
              f"factor > {max_prime} and no fast grid lies within {tol:.0%} in box length and kx_max; kept", typeMsg="w")
        return box_size, n_radial

    _, b, n = best
    print(f"\t\t* FFT-friendly grid: BOX_SIZE {box_size} -> {b}, N_RADIAL {n_radial} -> {n} "
          f"(radial FFT {3 * n_radial // 2} -> {3 * n // 2}; box length {b / box_size - 1:+.1%}, "
          f"kx_max {((n / 2 - 1) / b) / kx0 - 1:+.1%})", typeMsg="i")
    return b, n


def self_connected_modes(box_size, n_radial, n_toroidal):
    """
    Toroidal mode indices n in 1..N_TOROIDAL-1 (ky = n*KY) that connect to themselves after one poloidal turn.

    At the ends of the field line CGYRO connects radial index ir to ir +- n*BOX_SIZE modulo N_RADIAL
    (cgyro_rhs.F90: itorbox = itor*box_size*sign_qs, modulo(ir +- itorbox - 1, n_radial)). Mode n therefore
    visits N_RADIAL / gcd(N_RADIAL, n*BOX_SIZE) radial indices, one per poloidal turn; when that count is 1
    its parallel domain is a single turn that closes on itself. With N_RADIAL = r*BOX_SIZE the count is
    r / gcd(r, n), so no simulated mode closes on itself once r >= N_TOROIDAL.
    """
    box_size, n_radial = int(box_size), int(n_radial)
    return [n for n in range(1, int(n_toroidal)) if n_radial // math.gcd(n_radial, n * box_size) == 1]


class CGYROlinear_scan:
    def __init__(self, labels, results, irho = 0):   

        self.labels = labels
        self.irho = irho

        # Store the data in a structured way        
        self.aLTi = []
        self.ky = []
        self.g_mean = []
        self.f_mean = []
        
        self.neTe_mean = []
        
        self.Qe_mean = []
        self.Qi_mean = []

        for label in labels:
            self.ky.append(results[label]['output'][irho].ky[0])
            self.aLTi.append(results[label]['output'][irho].aLTi)
            self.g_mean.append(results[label]['output'][irho].g_mean[0])
            self.f_mean.append(results[label]['output'][irho].f_mean[0])
            self.Qe_mean.append(results[label]['output'][irho].Qe_mean)
            self.Qi_mean.append(results[label]['output'][irho].Qi_mean)

            try:
                self.neTe_mean.append(results[label]['output'][irho].neTe_kx0_mean[0])
            except:
                self.neTe_mean.append(np.nan)

        self.ky = np.array(self.ky)
        self.aLTi = np.array(self.aLTi)
        self.g_mean = np.array(self.g_mean)
        self.f_mean = np.array(self.f_mean)
        self.neTe_mean = np.array(self.neTe_mean)
        self.Qe_mean = np.array(self.Qe_mean)
        self.Qi_mean = np.array(self.Qi_mean)
        
        
        # Organize them by ky
        order = np.argsort(self.ky)
        self.ky = self.ky[order]
        self.aLTi = self.aLTi[order]
        self.g_mean = self.g_mean[order]
        self.f_mean = self.f_mean[order]
        self.neTe_mean = self.neTe_mean[order]
        self.Qe_mean = self.Qe_mean[order]
        self.Qi_mean = self.Qi_mean[order]
        self.labels = [self.labels[i] for i in order]
        self.results = {label: results[label] for label in self.labels}
        

class CGYROoutput(SIMtools.GACODEoutput):
    def __init__(self, folder, suffix = None, tmin=0.0, tmin_is_rel=True, minimal=False, last_tmin_for_linear=True, averaging=None, state_for_units=None, **kwargs):
        '''
        state_for_units: input.gacode file to take the gyroBohm units from when CGYRO did not write them
          (PROFILE_MODEL=1), before searching next to the run. CGYRO.read(input_gacode=...) sets it.

        tmin sets the left edge of the window used for signal analysis (averaging method "fixed").
          tmin >= 0                    : absolute time (a/cs).
          tmin <  0, tmin_is_rel=True  : fraction of the total simulation time
                                         counted from the end. e.g. tmin=-0.25
                                         -> the last 25% of the run.
          tmin <  0, tmin_is_rel=False : absolute offset (a/cs) from the end.
                                         e.g. tmin=-200 -> the last 200 a/cs
                                         of the run (self.tmin = t[-1] - 200).
        averaging: dict selecting how the saturated window and the uncertainties are obtained,
          e.g. {'method': 'fixed' | 'quends' | 'howard_gkav', 'quends': {...}}. See GKaveraging.py.
          The fixed window above is the default and the fallback of the other methods.
          Linear runs always use the last time point.
        '''
        
        super().__init__()
        self._averaging_options = {'method': 'fixed', **(averaging or {})}

        self.folder = folder
        self.suffix_read = suffix
        
        if isinstance(self.folder, str):
            self.folder = Path(self.folder)

        self.cgyrodata = self.read_using_cgyroplot(self.folder, suffix)

        # --------------------------------------------------------------
        # Read timing information (out.cgyro.timing)
        # --------------------------------------------------------------

        self._read_timing(suffix)

        # CGYRO version line (timestamp [gacode hash [date]][platform][tag]); always in the minimal retrieval
        candidates = ([self.folder / f"out.cgyro.version{suffix}"] if suffix else []) + [self.folder / "out.cgyro.version"]
        version_file = next((f for f in candidates if f.exists()), None)
        self.cgyro_version = version_file.read_text().strip() if version_file is not None else ""

        # --------------------------------------------------------------
        # Read inputs
        # --------------------------------------------------------------

        self.params1D = {}
        for var in self.cgyrodata.__dict__:
            par = self.cgyrodata.__dict__[var]
            if isinstance(par, bool) or IOtools.isnum(par):
                self.params1D[var] = par
            elif isinstance(par, (list, np.ndarray)) and par.ndim==1 and len(par) <= 5:
                for i, p in enumerate(par):
                    self.params1D[f"{var}_{i}"] = p
    
        # --------------------------------------------------------------
        # Postprocess with MITIM-curated structures and variables
        # --------------------------------------------------------------

        # Check for linear run
        if 'phib' in self.cgyrodata.__dict__:
            print('\t- This is a linear run', typeMsg='i')
            self.linear = True
            if last_tmin_for_linear:
                print('\t- Forcing tmin to the last time point', typeMsg='i')
                tmin = self.cgyrodata.t[-1]
            
        else:
            self.linear = False

        if self.cgyrodata.getflux(cflux='auto'):
            self._fill_zero_cflux_rows()
        self.cgyrodata.getnorm("elec")
        self.cgyrodata.getgeo()
        self.cgyrodata.getxflux()

        # Understand positions
        if -1 in self.cgyrodata.z:
            self.electron_flag = np.where(self.cgyrodata.z == -1)[0][0]
        else:
            self.electron_flag = None
        self.all_flags = np.arange(0, len(self.cgyrodata.z), 1)
        self.ions_flags = self.all_flags[self.all_flags != self.electron_flag]

        self.all_names = [f"{gacodefuncs.specmap(self.cgyrodata.mass[i],self.cgyrodata.z[i])}({self.cgyrodata.z[i]},{self.cgyrodata.mass[i]:.1f})" for i in self.all_flags]

        self.fields = np.arange(self.cgyrodata.n_field)
        self.aLTi = self.cgyrodata.dlntdr[0]
        self.aLTe = self.cgyrodata.dlntdr[self.electron_flag]
        self.aLne = self.cgyrodata.dlnndr[self.electron_flag]
        
        self.roa = self.cgyrodata.rmin
    

        # ************************
        # Normalization
        # ************************
        
        self.t = self.cgyrodata.tnorm
        
        self.tmin = resolve_fixed_tmin(self.t, tmin=tmin, tmin_is_rel=tmin_is_rel)
        self._tmin_fixed_request = (tmin, tmin_is_rel)
        
        self.ky = self.cgyrodata.kynorm
        self.kx = self.cgyrodata.kxnorm
        self.theta = self.cgyrodata.theta
        
        if self.cgyrodata.theta_plot == 1:
            self.theta_stored = np.array([0.0])
        else:
            self.theta_stored = np.array([-1+2.0*i/self.cgyrodata.theta_plot for i in range(self.cgyrodata.theta_plot)])
        
        # GyroBohm units as CGYRO wrote them: Qgb [MW/m^2], Ggb [1E20/s/m^2] (CGYRO's
        # gamma_gb_norm is in 1E19/s/m^2; converted to the MITIM convention), Pgb [J/m^2]
        self.Qgb = self.cgyrodata.q_gb_norm
        self.Ggb = self.cgyrodata.gamma_gb_norm * 1e-1
        self.Pgb = self.cgyrodata.pi_gb_norm

        # PROFILE_MODEL=1 (MITIM default) leaves rho_star_norm and the gyroBohm
        # units = 0 in out.cgyro.equilibrium, which would zero out every fluctuation
        # amplitude at _process_fluctuations() and every flux in physical units at
        # _process_fluxes(). If an input.gacode is available alongside the run,
        # recover them from it at r/a=self.roa. When PROFILE_MODEL=2 (already
        # populated) we still cross-check rho_star_norm against input.gacode if
        # present, but always trust CGYRO's own values as the effective ones.
        rho_star_norm_effective = self.cgyrodata.rho_star_norm
        self._rho_star_norm_source = ('out.cgyro.info', None)
        gb_units, source = _resolve_gb_units_from_input_gacode(self.folder, float(self.roa), input_gacode=state_for_units)
        if rho_star_norm_effective <= 0.0:
            if gb_units is not None:
                print(
                    f"\t* CGYRO ran with PROFILE_MODEL=1 (rho_star_norm=0 and gyroBohm units=0 in its output); "
                    f"computed rho_star_norm={gb_units['rho_sa']:.4e}, Qgb={gb_units['q_gb']:.4e} MW/m^2 from {source} at r/a={self.roa:.4f}. "
                    f"Fluctuation amplitudes and fluxes in physical units use these *computed* values, not ones the simulation itself used "
                    f"(input.cgyro dimensionless inputs are assumed consistent with this input.gacode at this radius).",
                    typeMsg='w',
                )
                rho_star_norm_effective = gb_units['rho_sa']
                self.Qgb, self.Ggb, self.Pgb = gb_units['q_gb'], gb_units['g_gb'], gb_units['pi_gb']
                self._rho_star_norm_source = ('input.gacode', source)
            else:
                print(
                    f"\t* CGYRO ran with PROFILE_MODEL=1 (rho_star_norm=0 and gyroBohm units=0 in its output) and no input.gacode was found "
                    f"in {self.folder} or its first 3 parents; fluctuation amplitudes and fluxes in physical units (MW/m^2, J/m^2) will be zero. "
                    f"Drop an input.gacode next to the run to recover them.",
                    typeMsg='w',
                )
                self._rho_star_norm_source = ('zero', None)
        elif gb_units is not None:
            rho_sa = gb_units['rho_sa']
            rel_diff = abs(rho_sa - rho_star_norm_effective) / rho_star_norm_effective
            print(
                f"\t* rho_star_norm cross-check at r/a={self.roa:.4f}: "
                f"CGYRO (out.cgyro.info)={rho_star_norm_effective:.4e}, "
                f"input.gacode ({source})={rho_sa:.4e}, "
                f"relative diff={rel_diff*100:.2f}% -- using the CGYRO value.",
                typeMsg='i',
            )

        self.artificial_rhos_factor = rho_star_norm_effective / self.cgyrodata.rhonorm

        self._process_linear()

        # Fluxes first: the averaging window is selected from Qi/Qe/Ge and then reused by
        # every other signal (including the fluctuation analysis below)
        try:
            self._process_fluxes()
        except Exception as e:
                print(f'\t- Error processing fluxes: {e}', typeMsg='w')    
        self._build_averager()

        if (not minimal): # and (self.linear == False):
            self._read_big_fields()

            if 'kxky_phi' in self.cgyrodata.__dict__:
                try:
                    self._process_fluctuations()
                except Exception as e:
                    print(f'\t- Error processing fluctuations: {e}', typeMsg='w')
            else:
                print(f'\t- No fluctuations found in CGYRO data ({IOtools.clipstr(self.folder)}), skipping fluctuation processing and will not be able to plot default Notebook', typeMsg='w')
        else:
            print('\t- Minimal mode, skipping fluctuations processing', typeMsg='i')

        self._saturate_signals()
        
        self.remove_symlinks()

    def unnormalize(self, *args, **kwargs):
        # Physical units are resolved at construction (CGYRO's own, or an input.gacode: see __init__)
        pass

    # ---- harvest interface (SIMtools.GACODEoutput): inputs are the input.cgyro the trace ran with, fluxes are time averages by self.averaging
    def harvest_inputs(self):
        '''Every key of the input.cgyro of this radius (as run: for an in-place continuation MAX_TIME is the remaining time), parsed like TGLF/NEO inputs'''
        text = _read_run_file(getattr(self, 'folder', None), getattr(self, 'suffix_read', None), 'input.cgyro')
        return SIMtools.buildDictFromInput(text) if text else None

    def harvest_outputs(self):
        out = {}
        for k in ('Qe', 'Qi', 'Ge', 'Mt', 'Se'):
            for s in ('mean', 'std'):
                v = getattr(self, f'{k}_{s}', None)
                if v is not None:
                    out[f'{k}_{s}'] = float(v)
        for name, arr in (('mean', 'Gi_all_mean'), ('std', 'Gi_all_std')):
            vals = getattr(self, arr, None)
            if vals is not None:
                for i, v in enumerate(np.atleast_1d(vals)):
                    out[f'Gi_{i+1}_{name}'] = float(v)
        out.update(harvest_averaging_fields(self, ('Qe', 'Qi', 'Ge', 'Mt', 'Se')))
        out.update(harvest_run_fields(self))
        # Quantities CGYRO derived from the inputs (normalizations, box), never inputs themselves (0 = not computed, e.g. PROFILE_MODEL=1)
        out.update({f'derived_{k}': float(self.params1D[k]) for k in _HARVEST_DERIVED if k in getattr(self, 'params1D', {})})
        out['tmax_fluct'] = float(getattr(self, 'tmax_fluct', np.nan))   # only set by the non-minimal read
        out['linear'] = int(bool(getattr(self, 'linear', False)))
        return out

    def harvest_provenance(self):
        return {'averaging': harvest_averaging_provenance(self)}

    def harvest_hash_extra(self):
        '''A warm-started re-run with identical inputs but a longer trace is a different record'''
        return {'t_last': float(self.t[-1]) if getattr(self, 't', None) is not None and len(self.t) else None}

    def _read_timing(self, suffix=None):
        """
        Parse out.cgyro.timing (wall-clock seconds spent in each code section):
        a 'Setup time' block with one row of initialization timings, and a
        'Run time' table with one row per data output (last column = TOTAL).
        Stores (attributes absent if the file is missing or malformed):
            self.timing_setup : dict {section: seconds} of the setup block
            self.timing_names : run-phase section names (TOTAL excluded)
            self.timing       : (n_outputs, n_sections) seconds per output
            self.timing_total : (n_outputs,) TOTAL column
        """
        candidates = ([self.folder / f"out.cgyro.timing{suffix}"] if suffix else []) + [self.folder / "out.cgyro.timing"]
        file = next((f for f in candidates if f.exists()), None)
        if file is None:
            print("\t- No out.cgyro.timing found; timing information will not be available", typeMsg="i")
            return

        lines = file.read_text().splitlines()
        setup_names, setup_vals, run_names, run_rows = [], [], [], []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith("Setup time") and i + 2 < len(lines):
                setup_names = lines[i + 1].split()
                try:
                    setup_vals = [float(v) for v in lines[i + 2].split()]
                except ValueError:
                    setup_vals = []
                i += 3
                continue
            if line.startswith("Run time") and i + 1 < len(lines):
                run_names = lines[i + 1].split()
                i += 2
                # Consume the numeric rows of the table; stop at anything else
                # (a truncated last row from a killed run is simply dropped)
                while i < len(lines):
                    parts = lines[i].split()
                    if len(parts) != len(run_names):
                        break
                    try:
                        run_rows.append([float(v) for v in parts])
                    except ValueError:
                        break
                    i += 1
                continue
            i += 1

        if not run_rows:
            print(f"\t- Could not parse run-time table from {file}; timing information will not be available", typeMsg="w")
            return

        data = np.array(run_rows)
        if run_names[-1].upper() == "TOTAL":
            self.timing_total = data[:, -1]
            self.timing = data[:, :-1]
            self.timing_names = run_names[:-1]
        else:
            self.timing_total = data.sum(axis=1)
            self.timing = data
            self.timing_names = run_names

        if setup_names and len(setup_vals) == len(setup_names):
            self.timing_setup = dict(zip(setup_names, setup_vals))

    def _reconcile_time_vector(self):
        '''
        pygacode infers the number of flux moments as size(bin.cgyro.ky_flux) //
        (records per row * rows of out.cgyro.time). A run continued in place after a
        kill (rescue) can leave the time file one or two rows longer than the flux
        binary, which floors that count from 4 to 3 and silently drops the exchange
        moment (Se). When the two disagree, read only the rows the binary holds:
        the private read directory gets a trimmed regular copy of out.cgyro.time in
        place of its link (a bare run folder is never modified, only warned about),
        and so does every other per-output binary that holds one record per row of
        out.cgyro.time: bin.cgyro.freq kept 500 records against a ky_flux of 493
        and pygacode could not reshape it (D_pt03 SR ev3, 2026-10-22).
        '''
        d = self.folder_read
        ftime, fflux, fgrid = d / "out.cgyro.time", d / "bin.cgyro.ky_flux", d / "out.cgyro.grids"
        if not (ftime.exists() and fflux.exists() and fgrid.exists()):
            return
        rows = np.fromfile(ftime, dtype='float', sep=' ')
        nt = len(rows) // 4
        rows = self._drop_repeated_times(ftime, rows[:4 * nt].reshape(nt, 4))
        nt = len(rows)
        rows = rows.flatten()
        n_n, n_species, n_field = np.loadtxt(fgrid)[:3].astype(int)
        rec = int(n_n * n_species * n_field)
        size = fflux.stat().st_size
        # (rows held by the binary) for each precision (4/8 bytes) and moment count (3/4)
        # that divides the file exactly; the true combination is the one nearest nt
        cands = [size // (b * rec * m) for b in (4, 8) for m in (3, 4) if size % (b * rec * m) == 0]
        if nt == 0 or not cands:
            return
        nt_eff = min(cands, key=lambda n: abs(n - nt))
        if nt_eff >= nt:
            return
        msg = f"out.cgyro.time has {nt} rows but bin.cgyro.ky_flux holds {nt_eff} (run continued in place after an interruption?)"
        if self._read_tmpdir is None:
            print(f"\t- {msg}; reading as is, the flux-moment count may be wrong", typeMsg='w')
            return
        print(f"\t- {msg}; reading the first {nt_eff} rows", typeMsg='w')
        ftime.unlink()
        np.savetxt(ftime, rows[:4 * nt_eff].reshape(nt_eff, 4), fmt='%.8E')
        for name in self._PER_OUTPUT_BINARIES:
            self._trim_binary(d / f"bin.cgyro.{name}", nt, nt_eff)

    def _drop_repeated_times(self, ftime, rows):
        '''
        The (nt, 4) rows of out.cgyro.time without those whose t does not advance past the previous one:
        two CGYRO jobs resumed in the same folder (a duplicate launch) each append their own rows, while
        the binaries keep one record per output. In the private read directory the time file is replaced
        by the kept rows; a bare run folder is only warned about.
        '''
        keep = np.ones(len(rows), dtype=bool)
        t_max = -np.inf
        for i, t in enumerate(rows[:, 0]):
            keep[i] = t > t_max
            t_max = max(t_max, t)
        if keep.all():
            return rows
        repeated = ", ".join(f"{t:g}" for t in rows[~keep, 0][:10])
        msg = f"out.cgyro.time repeats {int((~keep).sum())} time(s) ({repeated}), two jobs wrote to this folder?"
        if self._read_tmpdir is None:
            print(f"\t- {msg}; reading as is", typeMsg='w')
            return rows
        print(f"\t- {msg}; reading each time once", typeMsg='w')
        ftime.unlink()
        np.savetxt(ftime, rows[keep], fmt='%.8E')
        return rows[keep]

    def _fill_zero_cflux_rows(self):
        '''
        CGYRO has been seen to write outputs whose bin.cgyro.ky_cflux record is exactly zero while
        bin.cgyro.ky_flux, the fields and the frequencies of that output are normal (intermittent, on the
        largest grids). pygacode reads ky_cflux whenever gamma_e != 0 and n_n > 1, so those rows would pull
        every time average down by the fraction of zero rows. They are replaced by the ky_flux record of the
        same output: the two definitions agree in the time average (to a few %) but not output by output,
        so only the zero rows are taken from ky_flux, and the time grid stays uniform.
        '''
        data = self.cgyrodata
        _, fmt, raw = data.extract('.cgyro.ky_flux')
        if fmt == 'null':
            return
        shape = data.ky_flux.shape
        nd = int(np.prod(shape))
        # the same number of moments in both files, or the records would not line up
        if raw.size // (nd // shape[1]) != shape[1]:
            print("\t- bin.cgyro.ky_flux and bin.cgyro.ky_cflux hold different record sizes; zero ky_cflux rows not checked", typeMsg='w')
            return
        ky_flux = np.reshape(raw[:nd], shape, 'F')
        zero = np.all(data.ky_flux == 0.0, axis=(0, 1, 2, 3)) & np.any(ky_flux != 0.0, axis=(0, 1, 2, 3))
        if not zero.any():
            return
        rows = np.where(zero)[0]
        print(f"\t- bin.cgyro.ky_cflux is all zero at {len(rows)} of {zero.size} outputs (t = "
              f"{', '.join(f'{data.t[i]:g}' for i in rows[:10])}{' ...' if len(rows) > 10 else ''}) while bin.cgyro.ky_flux "
              f"is not; those outputs are read from bin.cgyro.ky_flux", typeMsg='w')
        data.ky_flux[..., rows] = ky_flux[..., rows]
        self.cflux_zero_rows = rows

    # The binaries CGYRO appends one record to at every output, besides ky_flux (as cgyro_inplace_truncate.sh)
    _PER_OUTPUT_BINARIES = ("ky_cflux", "lky_flux_n", "lky_flux_e", "lky_flux_v", "kxky_n", "kxky_e", "kxky_v", "kxky_phi",
                            "kxky_apar", "kxky_bpar", "freq", "hb", "phib", "aparb", "bparb")

    @staticmethod
    def _trim_binary(path, nt, nt_eff):
        '''Replace the link `path` by a regular copy of its first nt_eff records, when it holds exactly nt of them.'''
        if not path.exists():
            return
        size = path.stat().st_size
        if size == 0 or size % nt != 0:
            return
        with open(path, "rb") as f:
            head = f.read(size // nt * nt_eff)
        path.unlink()
        path.write_bytes(head)

    def read_using_cgyroplot(self, folder, suffix):

        original_dir = os.getcwd()
        self.temp_links = []
        self._read_tmpdir = None
        self.folder_read = Path(folder)

        # With job arrays, CGYRO output files for each rho live side-by-side in
        # the parent folder with a per-rho suffix (e.g. out.cgyro.info_0.8519).
        # pygacode expects canonical names, so we stage symlinks canonical ->
        # suffixed. They live in a PRIVATE temporary directory (not in the run
        # folder): two readers of the same folder at once (e.g. the PORTALS
        # driver and a concurrent mitim_plot_portals) used to create and delete
        # the same links under each other's feet, and one of them then failed
        # with a missing out.cgyro.* file (Perlmutter, 2026-09-15).
        if suffix:
            import glob
            import tempfile

            folder_abs = folder.resolve()
            self._read_tmpdir = tempfile.mkdtemp(prefix=f".mitim_read{suffix}_", dir=folder_abs)
            self.folder_read = Path(self._read_tmpdir)
            pattern = f"{folder_abs}{os.sep}*{suffix}"

            for suffixed_file in glob.glob(pattern):
                basename = os.path.basename(suffixed_file)
                # Strip suffix only from the basename, and only if it is a true
                # trailing suffix — avoids collateral damage when the suffix
                # substring happens to appear elsewhere in the path.
                if not basename.endswith(suffix) or os.path.isdir(suffixed_file):
                    continue
                link_name = os.path.join(self._read_tmpdir, basename[:-len(suffix)])
                try:
                    os.symlink(suffixed_file, link_name)
                    self.temp_links.append(link_name)
                except OSError as e:
                    print(f"\t- Warning: Could not create symlink for {basename}: {e}", typeMsg='w')
            print(f"\t- Staged {len(self.temp_links)} temporary links for suffix {suffix} in a private read directory")

        self._reconcile_time_vector()

        try:
            if "cgyrodata_plot" not in globals():
                raise ImportError(
                    "[MITIM] pygacode is not importable in this environment, so CGYRO outputs cannot be read. "
                    "Set GACODE_ROOT and source $GACODE_ROOT/shared/bin/gacode_setup (adds $GACODE_ROOT/f2py to PYTHONPATH)."
                )
            try:
                print(f"\t- Reading CGYRO data from {folder.resolve()}")
                cgyrodata = cgyrodata_plot(f"{self.folder_read.resolve()}{os.sep}")
            except FileNotFoundError:
                raise Exception(f"[MITIM] Could not find CGYRO data in {folder.resolve()}. Please check the folder path or run CGYRO first.")
            except Exception as e:
                print(f"\t- Error reading CGYRO data: {e}")
                # Without a terminal to answer (SLURM driver, log redirect) LOGtools refuses to ask: take it
                # as "no" and raise the read error itself, not InteractiveTerminalError
                try:
                    run_cgyro_t = print('- Could not read data, do you want me to try do "cgyro -t" in the folder?', typeMsg='q')
                except InteractiveTerminalError:
                    print(f"\t- No interactive terminal to offer `cgyro -t` in {folder.resolve()}; raising the original read error", typeMsg='w')
                    raise e from None
                if run_cgyro_t:
                    try:
                        subprocess.run(["cgyro", "-t"], cwd=str(self.folder_read))
                    except FileNotFoundError:
                        print("\t- 'cgyro' executable not found in PATH", typeMsg='w')
                cgyrodata = cgyrodata_plot(f"{self.folder_read.resolve()}{os.sep}")
        except Exception:
            # Guarantee cleanup if the read raises
            self.remove_symlinks()
            raise
        finally:
            os.chdir(original_dir)

        return cgyrodata

    def remove_symlinks(self):
        # Remove the private read directory with its temporary links (idempotent).
        tmpdir = getattr(self, "_read_tmpdir", None)
        if tmpdir is not None and os.path.isdir(tmpdir):
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)
            print(f"\t- Removed private read directory ({len(self.temp_links)} temporary links)")
        self._read_tmpdir = None
        self.temp_links = []

    def _process_linear(self):

        # check for convergence 
        self.linear_converged = False
        info_file = f"{self.folder_read.resolve()}/out.cgyro.info"
        if not os.path.exists(info_file):
            raise FileNotFoundError(f"[MITIM] Could not find CGYRO info file at {info_file}. Please check the folder path or run CGYRO first.")
        else:
            with open(info_file, 'r') as f:
                lines = f.readlines()
                for line in lines: 
                    if "EXIT: (CGYRO) Linear converged" in line:
                        self.linear_converged = True
                        break
        
            if 'fnorm' in self.cgyrodata.__dict__.keys():
                self.f = self.cgyrodata.fnorm[0,:,:]                # (ky, time)
                self.g = self.cgyrodata.fnorm[1,:,:]                # (ky, time)
            else:
                self.f = self.cgyrodata.freq[0,:,:]                # (ky, time)
                self.g = self.cgyrodata.freq[1,:,:]                # (ky, time)
                
            if self.g is np.nan or self.f is np.nan:
                raise ValueError(f"[MITIM] Could not find f or g in CGYRO data at {info_file}. Please check the folder path or run CGYRO first.")

        # Ballooning Modes (complex eigenfunctions)
        if 'phib' in self.cgyrodata.__dict__:
            self.phi_ballooning = self.cgyrodata.phib       # (ball, time)
            self.apar_ballooning = self.cgyrodata.aparb     # (ball, time)
            self.bpar_ballooning = self.cgyrodata.bparb     # (ball, time)
            self.theta_ballooning = self.cgyrodata.thetab   # (ball, time)

    def _read_big_fields(self):
        '''
        pygacode's getbigfield, tolerant to a run stopped in the middle of an output step.
        CGYRO writes the moments (n, e, v) and the fields (phi, apar, bpar) before out.cgyro.time,
        so a job killed while writing may leave some of those files with more time slices than
        the time vector. Slices beyond out.cgyro.time are dropped (as pygacode's getflux does).
        '''

        c = self.cgyrodata
        extract = c.extract
        moments = ['.cgyro.kxky_n', '.cgyro.kxky_e', '.cgyro.kxky_v']
        dropped = {}

        def extract_up_to_time_vector(f, cmplx=False):
            t, fmt, data = extract(f, cmplx=cmplx)
            size_time_slice = c.n_radial * c.theta_plot * c.n_n * (c.n_species if f in moments else 1)
            n_written = len(data) // size_time_slice
            if fmt == 'bin' and n_written > c.n_time:
                dropped[f'bin{f}'] = n_written - c.n_time
                data = data[:size_time_slice * c.n_time]
            return t, fmt, data

        c.extract = extract_up_to_time_vector
        try:
            c.getbigfield()
        finally:
            del c.extract   # back to pygacode's own method (a local function would not pickle)

        if len(dropped) > 0:
            print(f'\t- Run stopped while writing an output step: dropped time slices beyond out.cgyro.time ({c.n_time} entries) in {dropped}', typeMsg='w')

    def _process_fluctuations(self):
        # Fluctuations (complex numbers)
        
        gbnorm = False
        
        theta = -1

        moment, species, field = 'phi', None, 0
        self.phi, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)        # [COMPLEX] (nradial,ntoroidal,time)
        if 'kxky_apar' in self.cgyrodata.__dict__:
            field = 1
            self.apar, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)   # [COMPLEX] (nradial,ntoroidal,time)
            field = 2
            self.bpar, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)   # [COMPLEX] (nradial,ntoroidal,time)
        
        self.tmax_fluct = _detect_exploiding_signal(self.t, self.phi**2)
        if 'kxky_n' in self.cgyrodata.__dict__:
            moment, species, field = 'n', self.electron_flag, 0
            self.ne, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)         # [COMPLEX] (nradial,ntoroidal,time)

            species = self.ions_flags
            self.ni_all, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)     # [COMPLEX] (nradial,nions,ntoroidal,time)
            self.ni = self.ni_all.sum(axis=1)                                                         # [COMPLEX] (nradial,ntoroidal,time)

        if 'kxky_e' in self.cgyrodata.__dict__:
            moment, species, field = 'e', self.electron_flag, 0
            Ee, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)              # [COMPLEX] (nradial,ntoroidal,time)
            
            species = self.ions_flags
            Ei_all, _ = self.cgyrodata.kxky_select(theta,field,moment,species,gbnorm=gbnorm)          # [COMPLEX] (nradial,nions,ntoroidal,time)
            Ei = Ei_all.sum(axis=1)                                                        # [COMPLEX] (nradial,ntoroidal,time)
            # Transform to temperature
            self.Te         = 2/3 * Ee - self.ne
            self.Ti_all     = 2/3 * Ei_all - self.ni_all
            self.Ti         = 2/3 * Ei - self.ni

        # Sum over radial modes and divide between n=0 and n>0 modes, RMS
        variables = ['phi', 'apar', 'bpar', 'ne', 'ni_all', 'ni', 'Te', 'Ti', 'Ti_all']
        for var in variables:
            if var in self.__dict__:
                # Make sure I go to the real units for all of them *******************
                self.__dict__[var] = self.__dict__[var] * self.artificial_rhos_factor
                # ********************************************************************

                # Case with dimensions: (nradial,ntoroidal,time)
                if len(self.__dict__[var].shape) == 3:
                    axis_radial = 0
                    axis_toroidal = 1
                    var_ntor0 = self.__dict__[var][:,0,:]
                    var_ntorn = self.__dict__[var][:,1:,:]
                # Case with dimensions: (nradial,ntoroidal,nions,time)
                elif len(self.__dict__[var].shape) == 4:
                    axis_radial = 0
                    axis_toroidal = 2
                    var_ntor0 = self.__dict__[var][:,:,0,:]
                    var_ntorn = self.__dict__[var][:,:,1:,:]

                # Sum over radial modes
                self.__dict__[var+'_rms_sumnr'] = (abs(self.__dict__[var][:,:,:])**2).sum(axis=(axis_radial))**0.5                          # (ntoroidal, time) or (nions, ntoroidal, time)

                # Sum over radial modes AND separate n=0 and n>0 (sum) modes
                self.__dict__[var+'_rms_sumnr_n0'] = (abs(self.__dict__[var][:,0,:])**2).sum(axis=axis_radial)**0.5                        # (time) or (nions, time)
                self.__dict__[var+'_rms_sumnr_sumn1'] = (abs(self.__dict__[var][:,1:,:])**2).sum(axis=(axis_radial,axis_toroidal))**0.5    # (time) or (nions, time)

                # Sum over radial modes and toroidal modes
                self.__dict__[var+'_rms_sumnr_sumn'] = (abs(self.__dict__[var][:,:,:])**2).sum(axis=(axis_radial,axis_toroidal))**0.5      # (time) or (nions, time)

                # Separate n=0, n>0 (sum) modes, and all n (sum) modes
                self.__dict__[var+'_rms_n0'] = (abs(var_ntor0)**2)**0.5                                                    # (nradial,time) 
                self.__dict__[var+'_rms_sumn1'] = (abs(var_ntorn)**2).sum(axis=(axis_toroidal))**0.5       # (nradial,time)
                self.__dict__[var+'_rms_sumn'] = (abs(self.__dict__[var])**2).sum(axis=(axis_toroidal))**0.5         # (nradial,time)

        # Cross-phases
        if 'ne' in self.__dict__ and 'Te' in self.__dict__:
            self.neTe = _cross_phase(self.t, self.ne, self.Te) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.neTe_kx0 = self.neTe[np.argmin(np.abs(self.kx)),:,:]  # (ntoroidal, time)
        
        if 'ni' in self.__dict__ and 'Ti' in self.__dict__:
            self.niTi = _cross_phase(self.t, self.ni, self.Ti) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.niTi_kx0 = self.niTi[np.argmin(np.abs(self.kx)),:,:]
        
        if 'phi' in self.__dict__ and 'Te' in self.__dict__:
            self.phiTe = _cross_phase(self.t, self.phi, self.Te) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.phiTe_kx0 = self.phiTe[np.argmin(np.abs(self.kx)),:,:]

        if 'phi' in self.__dict__ and 'Ti' in self.__dict__:
            self.phiTi = _cross_phase(self.t, self.phi, self.Ti) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.phiTi_kx0 = self.phiTi[np.argmin(np.abs(self.kx)),:,:]

        self.phiTi_all = []
        if 'phi' in self.__dict__ and 'Ti_all' in self.__dict__:
            for ion in self.ions_flags:
                self.phiTi_all.append(_cross_phase(self.t, self.phi, self.Ti_all[:,ion,:]) * 180/ np.pi)
            self.phiTi_all = np.array(self.phiTi_all)
            self.phiTi_all_kx0 = self.phiTi_all[:,np.argmin(np.abs(self.kx)),:,:]

        if 'ne' in self.__dict__ and 'phi' in self.__dict__:
            self.phine = _cross_phase(self.t, self.phi, self.ne) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.phine_kx0 = self.phine[np.argmin(np.abs(self.kx)),:,:]
        
        if 'ni' in self.__dict__ and 'phi' in self.__dict__:
            self.phini = _cross_phase(self.t, self.phi, self.ni) * 180/ np.pi  # (nradial, ntoroidal, time)
            self.phini_kx0 = self.phini[np.argmin(np.abs(self.kx)),:,:]

        self.phini_all = []
        if 'phi' in self.__dict__ and 'ni_all' in self.__dict__:
            for ion in self.ions_flags:
                self.phini_all.append(_cross_phase(self.t, self.phi, self.ni_all[:,ion,:]) * 180/ np.pi)
            self.phini_all = np.array(self.phini_all)
            self.phini_all_kx0 = self.phini_all[:,np.argmin(np.abs(self.kx)),:,:]

        # Correlation length
        phi = (abs(self.phi[:,self.ky>0,:])).sum(axis=1) # Sum over toroidal modes n>0
        issues = {}
        phim, _ = apply_ac(self.t,phi,tmin=self.tmin, issues=issues)
        self.averaging.note_acf_issues('phi (correlation length)', issues)
        phim = np.append(0, phim)  # Add n=0 mode
        if np.isinf(phim).any() or np.isnan(phim).any():
            print(f"\t- Warning: Correlation length calculation failed due to infinite/nan values. Setting l_corr to NaN.", typeMsg='w')
            self.l_corr = np.nan
        else:
            self.lr_corr = np.nan #calculate_lcorr(phim, self.kx, self.cgyrodata.n_radial)

    def _process_fluxes(self):
        
        # ************************
        # Fluxes
        # ************************
        
        ky_flux = self.cgyrodata.ky_flux # (species, moments, fields, ntoroidal, time)

        fields = ['phi','apar','bpar'][:self.cgyrodata.n_field] 

        # Electron energy flux
        
        i_species, i_moment = -1, 1
        for i_field, field in enumerate(fields):
            if field == 'phi':
                self.Qe_ES_ky = ky_flux[i_species, i_moment, i_field, :, :]
            elif field == 'apar':
                self.Qe_EM_apar_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Qe_EM_ky = self.Qe_EM_apar_ky.copy()
            elif field == 'bpar':
                self.Qe_EM_aper_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Qe_EM_ky += self.Qe_EM_aper_ky

        if 'Qe_EM_ky' in self.__dict__:
            self.Qe_ky = self.Qe_ES_ky + self.Qe_EM_ky
        else:
            self.Qe_ky = self.Qe_ES_ky

        # Electron particle flux
        
        i_species, i_moment = -1, 0
        for i_field, field in enumerate(fields):
            if field == 'phi':
                self.Ge_ES_ky = ky_flux[i_species, i_moment, i_field, :, :]
            elif field == 'apar':
                self.Ge_EM_apar_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Ge_EM_ky = self.Ge_EM_apar_ky.copy()
            elif field == 'bpar':
                self.Ge_EM_aper_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Ge_EM_ky += self.Ge_EM_aper_ky

        if 'Ge_EM_ky' in self.__dict__:
            self.Ge_ky = self.Ge_ES_ky + self.Ge_EM_ky
        else:
            self.Ge_ky = self.Ge_ES_ky



        # Ions particle flux

        i_species, i_moment = self.ions_flags, 0
        for i_field, field in enumerate(fields):
            if field == 'phi':
                self.Gi_all_ES_ky = ky_flux[i_species, i_moment, i_field, :, :]
                # sum over species
                self.Gi_ES_ky = self.Gi_all_ES_ky.sum(axis=0)
            elif field == 'apar':
                self.Gi_all_EM_apar_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Gi_all_EM_ky = self.Gi_all_EM_apar_ky.copy()
                # sum over species
                self.Gi_EM_apar_ky = self.Gi_all_EM_ky.sum(axis=0)
            elif field == 'bpar':
                self.Gi_all_EM_aper_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Gi_all_EM_ky += self.Gi_all_EM_aper_ky
                # sum over species
                self.Gi_EM_aper_ky = self.Gi_all_EM_aper_ky.sum(axis=0)
        
        # Ions energy flux
        
        i_species, i_moment = self.ions_flags, 1
        for i_field, field in enumerate(fields):
            if field == 'phi':
                self.Qi_all_ES_ky = ky_flux[i_species, i_moment, i_field, :, :]
                # sum over species
                self.Qi_ES_ky = self.Qi_all_ES_ky.sum(axis=0)
            elif field == 'apar':
                self.Qi_all_EM_apar_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Qi_all_EM_ky = self.Qi_all_EM_apar_ky.copy()
                # sum over species
                self.Qi_EM_apar_ky = self.Qi_all_EM_apar_ky.sum(axis=0)
            elif field == 'bpar':
                self.Qi_all_EM_aper_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Qi_all_EM_ky += self.Qi_all_EM_aper_ky
                # sum over species
                self.Qi_EM_aper_ky = self.Qi_all_EM_aper_ky.sum(axis=0)

        # If electromagnetic contributions exist, sum them to get total fluxes
        if 'Ge_EM_ky' in self.__dict__:
            self.Ge_ky = self.Ge_ES_ky + self.Ge_EM_ky
        else:
            self.Ge_ky = self.Ge_ES_ky
        
        # (checking the per-species key: the field loop sets Gi_all_EM_ky, never a
        #  summed Gi_EM_ky -- the old check on 'Gi_EM_ky' silently dropped the
        #  electromagnetic contribution to the ion particle fluxes in EM runs)
        if 'Gi_all_EM_ky' in self.__dict__:
            self.Gi_all_ky = self.Gi_all_ES_ky + self.Gi_all_EM_ky
            # sum over species
            self.Gi_ky = self.Gi_all_ky.sum(axis=0)
            self.Gi_EM_ky = self.Gi_all_EM_ky.sum(axis=0)
        else:
            self.Gi_all_ky = self.Gi_all_ES_ky
            # sum over species
            self.Gi_ky = self.Gi_all_ky.sum(axis=0)
        self.Gi_ES_ky = self.Gi_all_ES_ky.sum(axis=0)

        if 'Qi_all_EM_ky' in self.__dict__:
            self.Qi_all_ky = self.Qi_all_ES_ky + self.Qi_all_EM_ky
            self.Qi_ky = self.Qi_all_ky.sum(axis=0)
            self.Qi_EM_ky = self.Qi_all_EM_ky.sum(axis=0)
        else:
            self.Qi_all_ky = self.Qi_all_ES_ky
            self.Qi_ky = self.Qi_all_ky.sum(axis=0)
            self.Qi_ES_ky = self.Qi_all_ES_ky.sum(axis=0)

        # Momentum flux, per species and summed over ALL species including electrons
        # (same convention as TGLF's Mt = Me + sum(Mi)). pygacode ky_flux moment
        # ordering: 0 = Gamma, 1 = Q, 2 = Pi, 3 = S (turbulent exchange).
        # Sign convention: CGYRO's native sign IS the physical GACODE convention --
        # no flip needed. The -SIGN_IT flip TGLFtools applies to Mt exists only to
        # undo TGLF's parity-mapped rotation inputs (tgyro_tglf_map.f90:197-199
        # flips vexb/vpar/vpar_shear in, tgyro_flux.f90:199,208 flips mflux out);
        # CGYRO receives MACH/GAMMA_E/GAMMA_P unflipped (orientation via
        # IPCCW/BTCCW), like NEO, whose momentum flux TGYRO also takes unflipped.

        i_species, i_moment = self.all_flags, 2
        for i_field, field in enumerate(fields):
            if field == 'phi':
                self.Mt_all_ES_ky = ky_flux[i_species, i_moment, i_field, :, :]
            elif field == 'apar':
                self.Mt_all_EM_apar_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Mt_all_EM_ky = self.Mt_all_EM_apar_ky.copy()
            elif field == 'bpar':
                self.Mt_all_EM_aper_ky = ky_flux[i_species, i_moment, i_field, :, :]
                self.Mt_all_EM_ky += self.Mt_all_EM_aper_ky

        if 'Mt_all_EM_ky' in self.__dict__:
            self.Mt_all_ky = self.Mt_all_ES_ky + self.Mt_all_EM_ky
            self.Mt_EM_ky = self.Mt_all_EM_ky.sum(axis=0)
        else:
            self.Mt_all_ky = self.Mt_all_ES_ky
        self.Mt_ky = self.Mt_all_ky.sum(axis=0)
        self.Mt_ES_ky = self.Mt_all_ES_ky.sum(axis=0)

        # Turbulent energy exchange (moment 3), written by recent CGYRO versions
        # (the number of flux moments is autodetected by pygacode from the file size;
        # older outputs only carry the 3 moments Gamma, Q, Pi)
        if ky_flux.shape[1] > 3:
            i_moment = 3
            for i_field, field in enumerate(fields):
                if field == 'phi':
                    self.S_all_ES_ky = ky_flux[self.all_flags, i_moment, i_field, :, :]
                elif field == 'apar':
                    self.S_all_EM_apar_ky = ky_flux[self.all_flags, i_moment, i_field, :, :]
                    self.S_all_EM_ky = self.S_all_EM_apar_ky.copy()
                elif field == 'bpar':
                    self.S_all_EM_aper_ky = ky_flux[self.all_flags, i_moment, i_field, :, :]
                    self.S_all_EM_ky += self.S_all_EM_aper_ky

            if 'S_all_EM_ky' in self.__dict__:
                self.S_all_ky = self.S_all_ES_ky + self.S_all_EM_ky
            else:
                self.S_all_ky = self.S_all_ES_ky

            # Electron exchange (the quantity PORTALS uses as Qie, matching TGLF's Se)
            self.Se_ky = self.S_all_ky[self.electron_flag, :, :]
            # Ion exchange, per species (input.gacode ion order) and summed
            self.Si_all_ky = self.S_all_ky[self.ions_flags, :, :]
            self.Si_ky = self.Si_all_ky.sum(axis=0)
        else:
            print('\t- This CGYRO output carries no turbulent-exchange moment (n_flux=3); Se/Si not available', typeMsg='i')

        # ************************
        # Sum total
        # ************************
        variables = ['Qe','Ge','Gi','Qi','Qi_all','Gi_all','Mt','Mt_all','Se','Si','Si_all']
        for var in variables:
            for i in ['', '_ES', '_EM_apar', '_EM_aper', '_EM']:
                if var+i+'_ky' in self.__dict__:
                    self.__dict__[var+i] = self.__dict__[var+i+'_ky'].sum(axis=-2)  # (time)

        # Convert to real units
        self.QeMWm2 = self.Qe * self.Qgb
        self.QiMWm2 = self.Qi * self.Qgb
        self.Qi_allMWm2 = self.Qi_all * self.Qgb
        self.MtJm2 = self.Mt * self.Pgb
        
    def _build_averager(self):
        '''
        Selects the saturated window from the primary fluxes (GB) and updates self.tmin to it.
        Linear runs keep the fixed window (last time point, see __init__).
        '''
        options = dict(self._averaging_options)
        method = options.pop('method')
        if self.linear and method != 'fixed':
            print(f"\t- Linear run: averaging method '{method}' ignored, using the last time point", typeMsg='i')
            method = 'fixed'

        traces = {k: self.__dict__[k] for k in PRIMARY_CHANNELS if k in self.__dict__}
        tmin, tmin_is_rel = (self.tmin, True) if self.linear else self._tmin_fixed_request

        self.averaging = GKaverager(self.t, traces, method=method, tmin=tmin, tmin_is_rel=tmin_is_rel,
                                    label=IOtools.clipstr(self.folder) if hasattr(self, 'folder') else '', **options)
        self.tmin = self.averaging.t_start

    def _saturate_signals(self):
        
        # ************************
        # Saturated
        # ************************
        
        flags = [
            'Qe',
            'QeMWm2',
            'Qe_ky',
            'Qi',
            'QiMWm2',
            'Qi_all',
            'Qi_allMWm2',
            'Qi_ky',
            'Qi_all_ky',
            'Ge',
            'Ge_ky',
            'Gi',
            'Gi_ky',
            'Gi_all',
            'Gi_all_ky',
            'Mt',
            'MtJm2',
            'Mt_ky',
            'Mt_all',
            'Se',
            'Se_ky',
            'Si',
            'Si_all',
            'Qe_ES',
            'Qi_ES',
            'Ge_ES',
            'Gi_ES',
            'Mt_ES',
            'Qe_EM',
            'Qi_EM',
            'Ge_EM',
            'Gi_EM',
            'Mt_EM',
            'g',
            'f',
        ]
            
        flags_fluctuations = [
            'phi_rms_sumnr',
            'apar_rms_sumnr',
            'bpar_rms_sumnr',
            'ne_rms_sumnr',
            'ni_rms_sumnr',
            'ni_all_rms_sumnr',
            'Te_rms_sumnr',
            'Ti_rms_sumnr',
            'Ti_all_rms_sumnr',
            'phi_rms_n0',
            'phi_rms_sumn1',
            'phi_rms_sumn',
            'apar_rms_n0',
            'apar_rms_sumn1',
            'apar_rms_sumn',
            'bpar_rms_n0',
            'bpar_rms_sumn1',
            'bpar_rms_sumn',
            'ne_rms_n0',
            'ne_rms_sumn1',
            'ne_rms_sumn',
            'ni_rms_n0',
            'ni_rms_sumn1',
            'ni_rms_sumn',
            'ni_all_rms_n0',
            'ni_all_rms_sumn1',
            'ni_all_rms_sumn',
            'Te_rms_n0',
            'Te_rms_sumn1',
            'Te_rms_sumn',
            'Ti_rms_n0',
            'Ti_rms_sumn1',
            'Ti_rms_sumn',
            'Ti_all_rms_n0',
            'Ti_all_rms_sumn1',
            'Ti_all_rms_sumn',
            'neTe_kx0',
            'niTi_kx0',
            'phiTe_kx0',
            'phine_kx0',
            'phini_kx0',
            'phiTi_kx0',
            'phini_all_kx0',
            'phiTi_all_kx0',
        ]
        
        for iflag in flags:
            if iflag in self.__dict__:
                self.__dict__[iflag+'_mean'], self.__dict__[iflag+'_std'] = self.averaging.mean_std(
                        self.__dict__[iflag],
                        label_print=iflag,
                        print_msg=iflag in ['Qi', 'Qe', 'Ge'],
                        )
                
        for iflag in flags_fluctuations:
            if iflag in self.__dict__:
                self.__dict__[iflag+'_mean'], self.__dict__[iflag+'_std'] = self.averaging.mean_std(
                        self.__dict__[iflag],
                        tmax=self.tmax_fluct,
                        label_print=iflag,
                        )

        self.averaging.report_acf_issues()


def harvest_averaging_fields(obj, names):
    '''
    Per-record description of how the fluxes of a CGYRO/GX output were averaged (harvest): the window
    [avg_tmin, avg_tmax] selected by obj.averaging (GKaverager), its sample count, the output spacing,
    the averager flag, and per flux the uncertainty diagnostics: ACF estimator -> <flux>_ncorr
    (effective samples) and <flux>_icor (decorrelation lag, in outputs); QUENDS -> <flux>_ess.
    '''
    t = getattr(obj, 't', None)
    av = getattr(obj, 'averaging', None)
    out = {'avg_tmin': np.nan, 'avg_tmax': np.nan, 'avg_npoints': np.nan, 'avg_dt': np.nan, 't_last': np.nan, 'avg_flag': ''}
    if t is None or len(t) == 0:
        return out
    out['t_last'] = float(t[-1])
    out['avg_dt'] = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    if av is None:
        return out
    out.update({'avg_tmin': float(av.t_start), 'avg_tmax': float(av.t_end), 'avg_npoints': float(av.n_window), 'avg_flag': str(av.flag)})
    it0 = int(np.argmin(np.abs(np.asarray(t) - av.t_start)))
    for k in names:
        S = getattr(obj, k, None)
        if S is None or np.ndim(S) != 1 or len(S) != len(t):
            continue
        if av.uncertainty == 'acf':
            try:
                n_corr, icor = _grab_ncorrelation(np.asarray(S, dtype=float)[it0:], issues={})   # already reported by the averager
                out[f'{k}_ncorr'], out[f'{k}_icor'] = float(n_corr), float(icor)
            except Exception:
                pass
        else:
            ess = (av.diagnostics.get('stats', {}).get(k, {}) or {}).get('effective_sample_size', None)
            if ess is not None:
                out[f'{k}_ess'] = float(ess)
    return out

def harvest_run_fields(obj):
    '''
    Per-record history, completion and cost of a CGYRO trace (harvest). A field that cannot be
    determined is NaN; this never raises.
      restart_warm         1: the trace started from another run's bin.cgyro.restart without its tag
                           (CGYRO restart_flag=2, cgyro_init_h.f90: t_current = 0), 0: cold start
      restart_source_iter  iteration whose restart it started from (restart_sources.json of a PORTALS iteration)
      restart_t_inherited  [a/cs] simulated time of the parent chain before this trace, summed along the
                           chain exactly as the trace plotter aligns time (CGYROplot._compute_offsets_for_rho),
                           so the total simulated time is restart_t_inherited + t_last (0 for a cold start)
      max_time             [a/cs] MAX_TIME of input.cgyro: CGYRO runs MAX_TIME/DELTA_T steps FROM where the
                           launch starts (additional time on a warm start or an in-place continuation)
      t_start              [a/cs] time the last launch started from: .mitim_t0 when present; else 0 unless
                           out.cgyro.info shows an in-place continuation (restart_flag=1), then NaN
      reached_max_time     1: CGYRO wrote its EXIT line after the last launch (nonlinear: all steps done),
                           0: truncated (killed, preempted, crashed, or stopped by the wall-budget watchdog)
      budget_stop          1: stopped on purpose by MITIM's wall-budget watchdog (mitim_budget.tag present)
      guard_stop           1: that stop came from the cost guard (run.cost_guard; the tag starts with GUARD)
      cost_s_per_acs       [s per a/cs] wall clock: median TOTAL of the out.cgyro.timing rows (one per
                           output) divided by the output spacing of t
      wall_s               [s] wall clock of the trace: setup + every TOTAL row of out.cgyro.timing
      n_mpi, n_omp         MPI ranks and OpenMP threads per rank of the last launch (out.cgyro.info)
      n_nodes              distinct hosts of the ranks (out.cgyro.hosts)
      gpu                  1: GPU build (platform tag of out.cgyro.version or 'GPU-aware' in out.cgyro.info)
    '''
    out = {k: np.nan for k in ('restart_warm', 'restart_source_iter', 'restart_t_inherited', 'max_time', 't_start',
                               'reached_max_time', 'budget_stop', 'guard_stop', 'cost_s_per_acs', 'wall_s', 'n_mpi', 'n_omp', 'n_nodes', 'gpu')}
    folder, suffix = getattr(obj, 'folder', None), getattr(obj, 'suffix_read', None) or ''
    read = lambda name: _read_run_file(folder, suffix, name)

    info = read('out.cgyro.info') or ''
    lines = info.splitlines()
    continued = 'Restart data found' in info

    try:
        chain = _harvest_restart_chain(folder, suffix)
        if chain is not None:
            out['restart_warm'], out['restart_source_iter'], out['restart_t_inherited'] = 1, float(chain[0]), chain[1]
        elif 'Initializing with restart data' in info:
            out['restart_warm'] = 1   # e.g. restart_from_folder: warm, but the parent trace is unknown
        elif info:
            out['restart_warm'], out['restart_t_inherited'] = 0, 0.0
    except Exception:
        pass

    try:
        m = re.findall(r'^\s*MAX_TIME\s*=\s*(\S+)', read('input.cgyro') or '', flags=re.M)
        if m:
            out['max_time'] = float(m[-1])
        t0 = read(markers.T0)
        if t0 is not None:
            out['t_start'] = float(t0.strip() or 0.0)
        elif info:
            out['t_start'] = np.nan if continued else 0.0
    except Exception:
        pass

    try:
        i_exit = max([i for i, l in enumerate(lines) if l.startswith('EXIT')], default=-1)
        i_launch = max([i for i, l in enumerate(lines) if 'n_MPI' in l], default=-1)
        if info:
            out['reached_max_time'] = int(i_exit > i_launch)
        if info or read(markers.BUDGET_TAG) is not None:
            out['budget_stop'] = int(read(markers.BUDGET_TAG) is not None)
            out['guard_stop'] = int((read(markers.BUDGET_TAG) or '').startswith(markers.GUARD_TOKEN))
        if i_launch >= 0 and i_launch + 1 < len(lines):
            vals = dict(zip([s.strip() for s in lines[i_launch].split('|')], lines[i_launch + 1].split()))
            out['n_mpi'], out['n_omp'] = float(vals.get('n_MPI', np.nan)), float(vals.get('n_OMP', np.nan))
    except Exception:
        pass

    try:
        hosts = {m for m in re.findall(r'host=(\S+)', read('out.cgyro.hosts') or '')}
        out['n_nodes'] = float(len(hosts)) if hosts else np.nan
        platform = re.findall(r'\]\[([^\]]*)\]', str(getattr(obj, 'cgyro_version', '') or ''))
        if platform or info:
            out['gpu'] = int(any('GPU' in p.upper() for p in platform) or 'GPU-aware' in info)
    except Exception:
        pass

    try:
        total, t = getattr(obj, 'timing_total', None), getattr(obj, 't', None)
        if total is not None and len(total):
            out['wall_s'] = float(np.sum(total) + sum((getattr(obj, 'timing_setup', None) or {}).values()))
            if t is not None and len(t) > 1:
                out['cost_s_per_acs'] = float(np.median(total) / np.median(np.diff(t)))
    except Exception:
        pass
    return out

# Scalars of pygacode's cgyrodata that CGYRO derives from the inputs (out.cgyro.info / grids), stored as out_derived_<name>
_HARVEST_DERIVED = ('rho', 'length', 'n_global', 'beta_star', 'z_eff', 'b_gs2', 'a_meters', 'b_unit', 'dens_norm', 'temp_norm',
                    'vth_norm', 'mass_norm', 'rho_star_norm', 'gamma_gb_norm', 'q_gb_norm', 'pi_gb_norm')

def _read_run_file(folder, suffix, name):
    '''Text of <folder>/<name><suffix> (job-array layout), else <folder>/<name>; None if neither exists (or no folder)'''
    if not folder:
        return None
    folder, suffix = Path(folder), suffix or ''
    for f in ([folder / f"{name}{suffix}"] if suffix else []) + [folder / name]:
        if f.is_file():
            return f.read_text(errors='ignore')
    return None

_ITERATION_FOLDER = re.compile(r'^(Evaluation\.|portals_sr_ev_)(\d+)$')

def _harvest_restart_chain(folder, suffix):
    '''
    (source_iter, inherited_t) of this radius when its PORTALS iteration warm-started it (an entry in
    <iteration>/transport_simulation_folder/<base>/restart_sources.json), None otherwise. The parent
    map is read with CGYROplot.load_restart_sources_for_iterations and walked with the plotter's own
    _compute_offsets_for_rho, fed the last time of each parent's out.cgyro.time (the plotter's
    out.t[-1]); inherited_t is NaN if a parent of the chain is missing on disk (never undercounted).
    Batched runs (<base>_plasma<p>) read the JSON of <base> and take the parents' plasma 0, as the
    restart resolver does.
    '''
    from types import SimpleNamespace
    from mitim_tools.gacode_tools.utils import CGYROplot

    if not folder or not suffix:
        return None
    folder = Path(folder)
    m = _ITERATION_FOLDER.match(folder.parent.parent.name)
    if m is None or folder.parent.name != 'transport_simulation_folder':
        return None
    rho = float(suffix.lstrip('_'))
    prefix, it = m.group(1), int(m.group(2))
    base = re.sub(r'_plasma\d+$', '', folder.name)
    parent_sub = f"{base}_plasma0" if base != folder.name else base
    root = folder.parent.parent.parent
    iterations = [(int(f.name[len(prefix):]), f / 'transport_simulation_folder') for f in root.glob(f"{prefix}*")
                  if _ITERATION_FOLDER.match(f.name) and f.name.startswith(prefix)]
    sources = CGYROplot.load_restart_sources_for_iterations(iterations, base_subfolder=base)
    source = sources.get(it, {}).get('parents', {}).get(f"{rho:.4f}")
    if source is None:
        return None

    missing = []

    class _TraceEnds(dict):
        '''Lazy {iteration: tool-like object carrying only t[-1]} for the plotter's walker'''
        def __contains__(self, i):
            if not dict.__contains__(self, i):
                try:
                    row = (root / f"{prefix}{i}" / 'transport_simulation_folder' / parent_sub / f"out.cgyro.time{suffix}").read_text().split('\n')
                    t_last = float(next(l for l in reversed(row) if l.strip()).split()[0])
                except (OSError, StopIteration, ValueError, IndexError):
                    missing.append(i)
                    return False
                self[i] = SimpleNamespace(rhos=[rho], results={'base_cgyro': {'output': [SimpleNamespace(t=np.array([t_last]))]}})
            return True

    inherited = CGYROplot._compute_offsets_for_rho(rho, 0, sources, _TraceEnds(), [it])[it]
    return source, (np.nan if missing else float(inherited))

def harvest_averaging_provenance(obj):
    '''One string per (run, code) for the harvest runs table: averaging method, uncertainty estimator and their parameters'''
    av = getattr(obj, 'averaging', None)
    if av is None:
        return ''
    window = {'fixed': 'mean over the fixed window [avg_tmin, avg_tmax]',
              'howard_gkav': "window [avg_tmin, avg_tmax] from N.T. Howard's stationarity scan (avg_flag)",
              'quends': 'window [avg_tmin, avg_tmax] from QUENDS transient trimming (avg_flag)'}.get(av.method, av.method)
    std = {'acf': 'std = sample std / sqrt(<flux>_ncorr), <flux>_ncorr = N / (3 <flux>_icor), <flux>_icor = lag at which the ACF drops to 1/e',
           'quends': 'std = QUENDS block-mean standard error over the window (<flux>_ess effective samples)'}.get(av.uncertainty, av.uncertainty)
    prov = {k: v for k, v in dict(getattr(av, 'provenance', {}) or {}).items() if k not in ('method', 'uncertainty')}
    return json.dumps({'method': av.method, 'window': window, 'uncertainty': av.uncertainty, 'std': std, **prov}, default=str)

def _cross_phase(t, f1, f2):
    """
    Calculate the cross-phase between two complex signals.
    
    Parameters:
    f1, f2 : np.ndarray
        Complex signals (e.g., fluctuations).
        
    Returns:
    np.ndarray
        Cross-phase in radians.
    """

    return np.angle(f1 * np.conj(f2))

def _detect_exploiding_signal(t,f1):

    try:
        idx = np.where(np.isnan(f1.sum(axis=(0,1))) | np.isinf(f1.sum(axis=(0,1))))[0][0]
        max_t = t[idx]
        if print(f"\t- Warning: Exploding signal detected at t>={max_t:.2f}", typeMsg='w'):
            return max_t
        else:
            return t[-1]
    except IndexError:
        return t[-1]  # No exploding signal detected, return last time point

def calculate_lcorr(phim, kx, nx, debug=False):
    """Calculate the correlation length in the radial direction.

    Completely based on pygacode
    """

    ave = np.roll(phim,-nx//2)
    ave[0] = 0.0
    corr = np.fft.fft(ave,nx)
    corr = np.fft.fftshift(corr)
    corr /= np.max(np.abs(corr))
    corr = corr.real
    delta_r = np.fft.fftfreq(nx)
    delta_r = np.fft.fftshift(delta_r)
    Lx = 2*np.pi/(kx[1]-kx[0])
    delta_r *= Lx
    
    corr_hilbert = scipy.signal.hilbert(corr)
    corr_env = np.abs(corr_hilbert)
    def absexp(x,tau):
        return np.exp(-np.abs(x)/tau)
    l_corr, _ = scipy.optimize.curve_fit(absexp, delta_r, corr_env, p0=10.0)

    if debug:
        fig, ax = plt.subplots()
        ax.plot(delta_r,0*delta_r,color='k',ls='--')
        ax.plot(delta_r,corr,color='m')
        ax.plot(delta_r,corr_env,color='b')
        ax.plot(delta_r,absexp(delta_r,l_corr),color='k',ls='-.')
        ax.set_xlim([np.min(delta_r),np.max(delta_r)])
        ax.set_ylim(-1,1)
        plt.show()
        embed()

    return l_corr[0]  # Return the correlation length in the radial direction


def fetch_CGYROoutput(folder_local, folders_remote, machine, minimal=True, delete_local=False):
    '''This is a helper function to bring back only the python object from a remote CGYRO run
    this is useful when nonlinear runs are too large to be transfered back. It is important to
    make sure MITIM is the same version in the remote and local machine. for now I'm writing the commit hash to a file
    and checking if they are the same and raising a warning if not.'''
    from mitim_tools.misc_tools import FARMINGtools
    import pickle
    # execute pickle_cgyro remotely
    folders_string = " ".join(folders_remote)

    if minimal:
        minimal_flag = "--minimal"
    else:
        minimal_flag = ""

    print("MINIMAL FLAG", minimal_flag)
    command = f"mitim_plot_cgyro --noplot --pickle {minimal_flag} {folders_string}"
    print(f"Executing remotely: {command}")
    FARMINGtools.perform_quick_remote_execution(
                folder_local,
                machine,
                command
                )

    # retrieve remote file
    remote_files = [f"{folder_remote}/{folder_remote.split('/')[-1]}_data.pkl" for folder_remote in folders_remote]
    FARMINGtools.retrieve_files_from_remote(
                folder_local,
                machine,
                remote_files
                )
    
    # read pickle file as CGYROoutput object
    c={}
    for i, folder_remote in enumerate(folders_remote):
        with open(f"{folder_local}/{folder_remote.rstrip('/').split('/')[-1]}_data.pkl", "rb") as f:
            c[folder_remote] = pickle.load(f)
        print(f"Retrieved CGYRO output from {folder_remote}")

    if delete_local:
        import os
        for i, folder_remote in enumerate(folders_remote):
            os.remove(f"{folder_local}/{folder_remote.rstrip('/').split('/')[-1]}_data.pkl")
            print(f"Deleted local pickle file {folder_local}/{folder_remote.rstrip('/').split('/')[-1]}_data.pkl")

    return c