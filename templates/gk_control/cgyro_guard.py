"""
Cost guard of one running CGYRO radius (namelist transport.options.cgyro.run.cost_guard).

templates/gk_control/cgyro_watchdog.sh runs it on the compute node as `python3 mitim_guard.py <radius folder>`,
next to the mitim_guard.json that CGYROtools.CostGuard staged (thresholds + turbulent targets of this
radius). Standard library only, Python >= 3.6. It prints ONE line and never raises:

    STOP t=.. cost=.. remaining=.. ratio=.. late/early=..    the radius is not worth its wall time
    STOP t=.. cost=.. remaining=.. reason=stationary ..      (stationary branch, when staged) slow, and its
                                               Qe and Qi have stopped moving: more wall time adds nothing
    WAIT ...                                   anything else, including "cannot tell"

With `--abort` (run once, after CGYRO ended on the Cash-Karp abort) it judges whether that abort
belongs to an over-driven radius: STOP t=.. ratio=.. when Qe or Qi, averaged over [max(abort_floor_time, t/2), t],
is >= abort_flux_ratio x target, and t >= abort_floor_time (null = no floor); WAIT otherwise. Without a floor an
early abort averages over the first nonlinear overshoot, which runs above the saturated flux (high-biased ratio).

Units and conventions (the same ones CGYROutils.CGYROoutput uses):
    t          [a/cs]   first column of out.cgyro.time
    cost       [s per a/cs] mean TOTAL of the out.cgyro.timing rows of the window, divided by the
               output spacing of t (so it does not assume one output per a/cs)
    flux ratio heat fluxes averaged over [max(floor_time, t/2), t], not over the short window, so
               a single burst cannot make the ratio (flux_outputs)
    fluxes     gyro-Bohm units as CGYRO writes them in bin.cgyro.ky_flux, summed over fields
               (phi, A_par, B_par) and ky; Qe is the LAST species, Qi the sum of all the others
    targets    turbulent targets in the same GB units: total target minus neoclassical
"""
import array
import json
import os
import sys

FILE = "mitim_guard.json"


def _numeric_rows(path, ncols=None):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts or (ncols is not None and len(parts) != ncols):
                continue
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue
    return rows


def simulated_times(folder):
    '''
    t of every row of out.cgyro.time, without the rows whose t does not advance: two CGYRO jobs
    resumed in the same folder each append their rows while the binaries get one record per output.
    '''
    t = []
    for r in _numeric_rows(os.path.join(folder, "out.cgyro.time")):
        if not t or r[0] > t[-1]:
            t.append(r[0])
    return t


def timing_totals(folder):
    '''TOTAL column [s] of every "Run time" row of out.cgyro.timing, one row per output.'''
    with open(os.path.join(folder, "out.cgyro.timing")) as f:
        lines = f.read().splitlines()
    totals, i = [], 0
    while i < len(lines):
        if lines[i].strip().startswith("Run time") and i + 1 < len(lines):
            names = lines[i + 1].split()
            i += 2
            while i < len(lines):
                parts = lines[i].split()
                if len(parts) != len(names):
                    break
                try:
                    totals.append(float(parts[-1]))
                except ValueError:
                    break
                i += 1
            continue
        i += 1
    return totals


def end_time(folder):
    '''[a/cs] time this launch runs to (.mitim_t_end, written at launch by cgyro_requeue_trim.sh), or None.'''
    try:
        with open(os.path.join(folder, ".mitim_t_end")) as f:
            return float(f.read().split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _input_value(folder, key):
    '''Value of a key in input.cgyro.gen ("<value>  <KEY>" per line), or None.'''
    try:
        with open(os.path.join(folder, "input.cgyro.gen")) as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1] == key:
                    return float(parts[0])
    except (OSError, ValueError):
        pass
    return None


def flux_file(folder, n_n):
    '''
    pygacode getflux(cflux='auto'): bin.cgyro.ky_cflux when gamma_e != 0 and n_n > 1, else
    bin.cgyro.ky_flux. gamma_e is read as GAMMA_E of input.cgyro.gen (PROFILE_MODEL=1, what MITIM runs).
    '''
    cflux = os.path.join(folder, "bin.cgyro.ky_cflux")
    if abs(_input_value(folder, "GAMMA_E") or 0.0) > 0.0 and n_n > 1 and os.path.isfile(cflux):
        return cflux
    return os.path.join(folder, "bin.cgyro.ky_flux")


def heat_fluxes(folder, nt, nwin):
    '''{"QeGB": mean, "QiGB": mean} over the last `nwin` records of the flux file (_flux_window).'''
    data, nwin, (n_species, n_moment, n_field, n_n) = _flux_window(folder, nt, nwin)
    record = n_species * n_moment * n_field * n_n
    q_species = [0.0] * n_species
    for k in range(nwin):
        for i_n in range(n_n):
            for i_field in range(n_field):
                base = k * record + n_species * (1 + n_moment * (i_field + n_field * i_n))
                for i_species in range(n_species):
                    q_species[i_species] += data[base + i_species]
    q_species = [q / nwin for q in q_species]
    return {"QeGB": q_species[-1], "QiGB": sum(q_species[:-1])}


def heat_flux_series(folder, nt, nwin):
    '''
    {"QeGB": [..], "QiGB": [..]} of each of the last `nwin` records, oldest first, and the number of
    those records whose energy flux is exactly zero for every species, field and ky (an output CGYRO
    wrote empty, not a quiet flux; after the ky_cflux -> ky_flux fallback of _flux_window).
    '''
    data, nwin, (n_species, n_moment, n_field, n_n) = _flux_window(folder, nt, nwin)
    record = n_species * n_moment * n_field * n_n
    series, zero_rows = {"QeGB": [], "QiGB": []}, 0
    for k in range(nwin):
        q_species = [0.0] * n_species
        nonzero = False
        for i_n in range(n_n):
            for i_field in range(n_field):
                base = k * record + n_species * (1 + n_moment * (i_field + n_field * i_n))
                for i_species in range(n_species):
                    q_species[i_species] += data[base + i_species]
                    nonzero = nonzero or data[base + i_species] != 0.0
        zero_rows += not nonzero
        series["QeGB"].append(q_species[-1])
        series["QiGB"].append(sum(q_species[:-1]))
    return series, zero_rows


def _flux_window(folder, nt, nwin):
    '''
    (values, nwin, (n_species, n_moment, n_field, n_n)) of the last `nwin` records of the flux file.

    One record per output holds (n_species, n_moment, n_field, n_n) in Fortran order; moment 1 is
    the energy flux. Precision (4 or 8 bytes) and the number of moments (3, or 4 with the exchange)
    are the pair whose record count is nearest the `nt` rows of out.cgyro.time, as in
    CGYROoutput._reconcile_time_vector. A count more than 2 rows away from nt is not trusted.
    '''
    with open(os.path.join(folder, "out.cgyro.grids")) as f:
        n_n, n_species, n_field = [int(float(v)) for v in f.read().split()[:3]]
    path = flux_file(folder, n_n)
    size = os.path.getsize(path)
    per_moment = n_species * n_field * n_n

    nrec, nbytes, n_moment = min(((size // (b * per_moment * m), b, m) for b in (4, 8) for m in (4, 3)),
                                 key=lambda c: abs(c[0] - nt))
    if abs(nrec - nt) > 2 or nrec < 1:
        raise ValueError("flux records ({}) do not match out.cgyro.time rows ({})".format(nrec, nt))

    nwin = min(nwin, nrec)
    record = per_moment * n_moment
    data = _records(path, nrec - nwin, nwin, record, nbytes)
    if path.endswith("ky_cflux"):
        # an all-zero ky_cflux record next to a normal ky_flux one is a CGYRO write glitch: take ky_flux
        # for that output (as CGYROoutput._fill_zero_cflux_rows)
        plain = os.path.join(folder, "bin.cgyro.ky_flux")
        if os.path.isfile(plain) and os.path.getsize(plain) == size:
            fallback = _records(plain, nrec - nwin, nwin, record, nbytes)
            for k in range(nwin):
                block = slice(k * record, (k + 1) * record)
                if not any(data[block]) and any(fallback[block]):
                    data[block] = fallback[block]
    return data, nwin, (n_species, n_moment, n_field, n_n)


def _records(path, start, n, record, nbytes):
    '''Records start .. start+n-1 (each `record` values of `nbytes` bytes) of a binary flux file.'''
    data = array.array("f" if nbytes == 4 else "d")
    with open(path, "rb") as f:
        f.seek(start * record * nbytes)
        data.frombytes(f.read(n * record * nbytes))
    return data


def flux_outputs(t, floor_time):
    '''
    Number of outputs in [max(floor_time, t_now/2), t_now], the stretch both rules average the heat
    fluxes over: long enough that one turbulent burst does not set the ratio, and it leaves out the
    linear overshoot before floor_time and, after an abort, keeps the last outputs of the dt collapse
    from dominating. Close to the fallback window PORTALS then stores the flux with.
    '''
    t_start = max(floor_time, 0.5 * t[-1])
    return max(1, sum(1 for ti in t if ti >= t_start))


def verdict(folder):
    with open(os.path.join(folder, FILE)) as f:
        g = json.load(f)
    # ratio_rule false: cost_guard off with only its stationary branch on
    if not g.get("ratio_rule", True):
        return stationary_verdict(folder, g)
    v = ratio_verdict(folder, g)
    # a radius continued in place may carry a file staged before the stationary branch existed
    if v.startswith("STOP") or not g.get("stationary"):
        return v
    s = stationary_verdict(folder, g)
    return s if s.startswith("STOP") else v + " | stationary: " + s[len("WAIT "):]


def window_cost(t, totals, window):
    '''
    [s per a/cs] over the outputs of the last `window` a/cs (None when the trace is shorter): the mean TOTAL
    over the output spacing, the smaller of the whole window and its last quarter, so a radius whose
    cost is coming back down is left alone.
    '''
    t_now = t[-1]
    nwin = sum(1 for ti in t if ti > t_now - window)
    if len(t) <= nwin or len(totals) < nwin:
        return None
    dt_output = (t_now - t[-1 - nwin]) / nwin
    nrecent = max(1, nwin // 4)
    return min(sum(totals[-nwin:]) / nwin, sum(totals[-nrecent:]) / nrecent) / dt_output


def ratio_verdict(folder, g):
    t, totals = simulated_times(folder), timing_totals(folder)
    if not t or not totals:
        return "WAIT no output rows yet"
    t_now = t[-1]

    # Window: the outputs of the last `window` a/cs
    cost = window_cost(t, totals, g["window"])
    if cost is None:
        return "WAIT t={:g} trace shorter than the {:g} a/cs window".format(t_now, g["window"])
    status, remaining_h = _cost_status(folder, t_now, cost)

    if cost < g["seconds_per_acs"]:
        return "WAIT " + status

    # Only a flux ABOVE its target counts: far below it at early times may just not have saturated
    nflux = flux_outputs(t, g["floor_time"])
    fluxes = heat_fluxes(folder, len(t), nflux)
    ratios = {k: fluxes[k] / target for k, target in g["targets_GB"].items() if k in fluxes and target > 0.0}
    if not ratios:
        return "WAIT " + status + " no positive heat-flux target"
    channel = max(ratios, key=ratios.get)
    status += " ratio={:.1f}x_{}".format(ratios[channel], channel)

    waived = remaining_h is not None and remaining_h >= g["waive_min_time_hours"]
    # The flux stretch must span a whole window: just past floor_time it holds a couple of outputs,
    # and one burst then sets both the ratio and the saturation test
    stretch = t_now - t[-nflux]
    stop = (ratios[channel] >= g["flux_ratio"]
            and t_now >= g["floor_time"]
            and stretch >= g["window"]
            and (t_now >= g["min_time"] or waived))
    if stop and g.get("rising_tolerance", 0.1) is not None:
        growth = late_over_early(folder, len(t), nflux, channel, fluxes[channel])
        status += " late/early={}".format("NA" if growth is None else "{:.2f}".format(growth))
        # two-sided: a flux still falling (an overshoot decaying) has not saturated either
        stop = growth is not None and abs(growth - 1.0) <= g.get("rising_tolerance", 0.1)
    elif stretch < g["window"]:
        status += " stretch={:g}<window".format(stretch)
    return ("STOP " if stop else "WAIT ") + status


def _cost_status(folder, t_now, cost):
    t_end = end_time(folder)
    remaining_h = None if t_end is None else max(t_end - t_now, 0.0) * cost / 3600.0
    status = "t={:g} cost={:.0f}s_per_acs remaining={}".format(
        t_now, cost, "NA" if remaining_h is None else "{:.1f}h".format(remaining_h))
    return status, remaining_h


def stationary_verdict(folder, g):
    '''
    Stationary branch (g["stationary"]): STOP a radius costing >= its seconds_per_acs (the cost of
    ratio_verdict) whose Qe and Qi are stationary over the last `window` a/cs, whatever their ratio to
    target. Over that window, for each heat flux with a positive target (as the ratio stop):
        mean of the 2nd half / mean of the 1st half within 1 +- halves_tolerance, and
        |slope x span / mean| < slope_tolerance, slope of the least-squares line through the window
        and span its length in t,
    with the window past floor_time, t >= min_time (waived as in ratio_verdict), and no all-zero flux
    record in it (heat_flux_series). A non-positive mean is never stationary.
    '''
    st = g["stationary"]
    t, totals = simulated_times(folder), timing_totals(folder)
    if not t or not totals:
        return "WAIT no output rows yet"
    t_now = t[-1]
    cost = window_cost(t, totals, g["window"])
    if cost is None:
        return "WAIT t={:g} trace shorter than the {:g} a/cs window".format(t_now, g["window"])
    status, remaining_h = _cost_status(folder, t_now, cost)
    status += " reason=stationary"
    if cost < st["seconds_per_acs"]:
        return "WAIT " + status
    window = st["window"]
    if t_now - window < max(g["floor_time"], t[0]):
        return "WAIT " + status + " window={:g}_not_past_floor_time".format(window)
    waived = remaining_h is not None and remaining_h >= g["waive_min_time_hours"]
    if not (t_now >= g["min_time"] or waived):
        return "WAIT " + status + " t<min_time"

    series, zero_rows = heat_flux_series(folder, len(t), sum(1 for ti in t if ti > t_now - window))
    if zero_rows:
        return "WAIT " + status + " zero_rows={}".format(zero_rows)
    channels = [k for k in ("QeGB", "QiGB") if g["targets_GB"].get(k, 0.0) > 0.0]
    if not channels:
        return "WAIT " + status + " no positive heat-flux target"

    stop = True
    for k in channels:
        y = series[k]
        n = len(y)
        x = t[-n:]
        if n < 4:
            return "WAIT " + status + " too few outputs in the window"
        half = n // 2
        early, late, mean = sum(y[:half]) / half, sum(y[half:]) / (n - half), sum(y) / n
        xm = sum(x) / n
        slope = sum((xi - xm) * (yi - mean) for xi, yi in zip(x, y)) / sum((xi - xm) ** 2 for xi in x)
        halves = late / early if early > 0.0 else None
        drift = abs(slope * (x[-1] - x[0]) / mean) if mean > 0.0 else None
        status += " {}:halves={},drift={}".format(k, "NA" if halves is None else "{:.2f}".format(halves),
                                                 "NA" if drift is None else "{:.2f}".format(drift))
        stop = (stop and halves is not None and abs(halves - 1.0) <= st["halves_tolerance"]
                and drift is not None and drift < st["slope_tolerance"])
    return ("STOP " if stop else "WAIT ") + status


def late_over_early(folder, nt, nflux, channel, mean_all):
    '''
    Saturation test of the triggering flux: mean of the 2nd half of the flux_outputs stretch over the
    mean of its 1st half (None when the stretch is too short to split or the 1st half is not
    positive). A ratio stop waits while the flux is still rising (it may not have saturated, and the
    ratio would only grow) or still falling (an overshoot decaying). The 1st-half mean is recovered from the whole-stretch mean.
    '''
    nlate = nflux // 2
    if nlate < 1:
        return None
    late = heat_fluxes(folder, nt, nlate)[channel]
    early = (nflux * mean_all - nlate * late) / (nflux - nlate)
    return late / early if early > 0.0 else None


def abort_verdict(folder):
    '''
    The Cash-Karp abort of CGYRO's adaptive integrator (dt collapses until the step iteration limit)
    ends a radius driven far above its target. No cost clause: the cost of the last outputs only
    measures the collapse. The flux is averaged over [max(abort_floor_time, t/2), t] (flux_outputs);
    abort_floor_time null (default) means no floor: an abort is judged whenever it happens.
    '''
    with open(os.path.join(folder, FILE)) as f:
        g = json.load(f)
    if not g.get("accept_abort", True):
        return "WAIT accept_abort is off"

    t = simulated_times(folder)
    if not t:
        return "WAIT no output rows"
    t_now = t[-1]
    floor = float(g.get("abort_floor_time") or 0.0)
    if t_now < floor:
        return "WAIT t={:g} abort before abort_floor_time".format(t_now)

    fluxes = heat_fluxes(folder, len(t), flux_outputs(t, floor))
    ratios = {k: fluxes[k] / target for k, target in g["targets_GB"].items() if k in fluxes and target > 0.0}
    if not ratios:
        return "WAIT t={:g} no positive heat-flux target".format(t_now)
    channel = max(ratios, key=ratios.get)
    status = "t={:g} ratio={:.1f}x_{}".format(t_now, ratios[channel], channel)
    threshold = g.get("abort_flux_ratio") or g["flux_ratio"]
    return ("STOP " if ratios[channel] >= threshold else "WAIT ") + status


if __name__ == "__main__":
    try:
        print(abort_verdict(sys.argv[1]) if "--abort" in sys.argv[2:] else verdict(sys.argv[1]))
    except Exception as e:
        print("WAIT guard error: {}".format(e))
