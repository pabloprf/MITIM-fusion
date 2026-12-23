"""
test_cgyro_graceful_stop.py
===========================
Graceful stop of the last element of a radius before its SLURM time limit (namelist
transport.options.cgyro.run.graceful_stop_before_limit): the watchdog of the launch after which
no in-place continuation follows (markers.LAST_ELEMENT in its folder, or every launch when
max_continuations_per_rho is 0) reads the wall time its job has left from squeue, and once that
is within max(min_margin, restart_intervals x restart interval) it drops mitim_stop itself: the
run ends right after the next restart write, mitim_budget.tag says reason=deadline and the radius
counts as finished, also below min_time.

The real templates/gk_control/cgyro_watchdog.sh around a fake CGYRO (a bash loop writing
out.cgyro.time every second and out.cgyro.tag every 7), with a fake `squeue` first on PATH.
The cases run in parallel (~1.5 min in total).

Run as:

    python tests/dev_tests/test_cgyro_graceful_stop.py

Exits non-zero on any assertion failure. Each test prints PASS on success.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from mitim_tools.gacode_tools import CGYROtools
from mitim_tools.simulation_tools import SIMtools
from mitim_tools.simulation_tools.gk_control import markers

RHO = 0.6712
RESTART_EVERY = 7   # [s] between fake restart writes (off the watchdog's 20 s ticks)
# min_margin 0.1 min = 6 s; the job has 50 s left at the first squeue (~20 s in)
GRACEFUL = {"enabled": True, "restart_intervals": 1.5, "min_margin_minutes": 0.1}


def _fake_cgyro(d, seconds):
    '''A CGYRO that writes one output per second (t = 1 a/cs each) and a restart every RESTART_EVERY outputs.'''
    return (f'i=0; while [ $i -lt {seconds} ]; do i=$((i+1)); echo " $i.0 1.0E-03" >> "{d}/out.cgyro.time"; '
            f'if [ $((i % {RESTART_EVERY})) = 0 ]; then printf "%s\\n%s\\n" $i "$i.0" > "{d}/out.cgyro.tag"; fi; sleep 1; done')


def _env(root, reply, **slurm):
    '''No SLURM variable of the machine running the test leaks in; a fake squeue answers `reply` and logs its arguments.'''
    bin_dir = root / "bin"
    if not bin_dir.exists():
        bin_dir.mkdir()
        (bin_dir / "squeue").write_text('#!/bin/sh\necho "$*" >> "$SQUEUE_LOG"\necho "$SQUEUE_REPLY"\n')
        (bin_dir / "squeue").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env.update(PATH=f"{bin_dir}:{os.environ['PATH']}", SQUEUE_REPLY=reply, **slurm)
    return env


def test_watchdog_params():
    '''The knob reaches the template: 0 off (default, and always for scheduler extras), 1 on for a flagged
    launch, 2 on for every launch (no continuations); the margin in seconds.'''
    wrap = lambda **k: CGYROtools.Watchdog.from_load_balance("/x", {"min_time": 300}, **k).wrap("cgyro")
    assert "_lb_gs=0; _lb_gs_k=1.5; _lb_gs_min=600;" in wrap()
    assert "_lb_gs=0;" in wrap(graceful={"enabled": False})
    assert "_lb_gs=1; _lb_gs_k=1.5; _lb_gs_min=6;" in wrap(graceful=GRACEFUL)
    assert "_lb_gs=2;" in wrap(graceful=GRACEFUL, graceful_every_launch=True)
    assert "_lb_gs=0;" in wrap(graceful=GRACEFUL, mode="stop")
    # the namelist knob is forwarded to CGYRO.run by the transport layer
    from mitim_modules.powertorch.physics_models import transport_cgyro
    assert "graceful_stop_before_limit" in transport_cgyro._forwardable_kwargs(CGYROtools.CGYRO, "run", set())
    print("PASS test_watchdog_params")


def test_deadline_stop():
    root = Path(tempfile.mkdtemp())
    try:
        cases = {
            # name: (graceful, every_launch, flag file, squeue reply, SLURM env, stopped)
            "last element":      (GRACEFUL, False, True, "0:50", {"SLURM_JOB_ID": "4242"}, True),
            "cap 0, array":      (GRACEFUL, True, False, "00:00:50", {"SLURM_JOB_ID": "4300", "SLURM_ARRAY_JOB_ID": "77", "SLURM_ARRAY_TASK_ID": "3"}, True),
            "not the last":      (GRACEFUL, False, False, "0:50", {"SLURM_JOB_ID": "4242"}, False),
            "empty flag":        (GRACEFUL, False, "", "0:50", {"SLURM_JOB_ID": "4242"}, False),
            "knob off":          (None, False, True, "0:50", {"SLURM_JOB_ID": "4242"}, False),
            "unlimited":         (GRACEFUL, False, True, "UNLIMITED", {"SLURM_JOB_ID": "4242"}, False),
            "no SLURM":          (GRACEFUL, False, True, "0:50", {}, False),
        }
        procs = {}
        t0 = time.time()
        for i, (name, (graceful, every, flag, reply, slurm, _)) in enumerate(cases.items()):
            d = root / f"case{i}"
            d.mkdir()
            if flag is not False:
                (d / markers.LAST_ELEMENT).write_text("1\n" if flag is True else flag)
            env = _env(root, reply, SQUEUE_LOG=str(d / "squeue.log"), **slurm)
            text = CGYROtools.Watchdog.from_load_balance(str(d), {"min_time": 300}, graceful=graceful,
                                                         graceful_every_launch=every).wrap(_fake_cgyro(d, 100))
            procs[name] = (d, subprocess.Popen(["/bin/bash", "-c", text], env=env))
        for name, (d, proc) in procs.items():
            proc.wait(timeout=150)
            stopped = cases[name][-1]
            tag = d / markers.BUDGET_TAG
            assert tag.exists() == stopped, f"{name}: stopped={tag.exists()}"
            calls = (d / "squeue.log").read_text().split("\n") if (d / "squeue.log").exists() else []
            if not stopped:
                if name in ("not the last", "empty flag", "knob off", "no SLURM"):
                    assert not calls, f"{name}: squeue must not be asked ({calls})"
                continue
            text = tag.read_text()
            # stopped well before the fake's own end (100 s), below min_time 300, and accepted as finished
            assert text.startswith("STOP t=") and "reason=deadline" in text, text
            t_stop = float(text.split()[1].split("=")[1])
            assert t_stop < 90, text
            # right after a restart write: one landed after the stop request, and the stop follows it closely
            m_stop, m_tag, m_end = ((d / f).stat().st_mtime_ns for f in (markers.STOP_REQUEST, "out.cgyro.tag", markers.BUDGET_TAG))
            assert m_stop < m_tag <= m_end and m_end - m_tag < 15e9, (m_stop, m_tag, m_end)
            assert not (d / markers.DISCARD_TAG).exists()
            shutil.copy(tag, d / f"{markers.BUDGET_TAG}_{RHO:.4f}")
            assert SIMtools.radius_finished(d, RHO, markers.CGYRO_COMPLETION, markers.BUDGET_TAG)[0]
            assert (d / markers.LAST_ELEMENT).exists(), "cap 0 writes the flag at launch"
            expected_id = "77_3" if "array" in name else "4242"
            assert calls[0] == f"-h -j {expected_id} -o %L", calls
            print(f"\t({name}: {text.strip()})")
        print(f"\t(all cases in {time.time() - t0:.0f} s)")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS test_deadline_stop")


if __name__ == "__main__":
    test_watchdog_params()
    test_deadline_stop()
