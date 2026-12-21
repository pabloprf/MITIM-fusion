"""
test_cgyro_stop_withdrawn.py
============================
A stop request (`mitim_stop` in the radius folder, as dropped by `mitim_kill_cgyro`) is honoured by the CGYRO
watchdog (templates/gk_control/cgyro_watchdog.sh) at the next restart write. If the request is withdrawn (the file
removed) while the watchdog waits for that write, the radius must keep running: the wait re-checks `mitim_stop`
and returns to normal watching.

A fake CGYRO (a bash loop appending to out.cgyro.time, writing out.cgyro.tag every ~60 s) stands in for the real
code, so the wait for the restart write is long enough to withdraw the request inside it. Runs in ~1.5 min.

Run as:

    python tests/dev_tests/test_cgyro_stop_withdrawn.py
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

mitim_root = Path(__file__).resolve().parents[2] / "src"
if str(mitim_root) not in sys.path:
    sys.path.insert(0, str(mitim_root))

from mitim_tools.gacode_tools import CGYROtools

# Endless fake CGYRO: one a/cs per 0.2 s, a restart write (out.cgyro.tag: step, time) every 300 a/cs (~60 s)
FAKE_CGYRO = r'''t=0
while true; do
    t=$((t+1)); echo "$t.0 0.0" >> "DIR/out.cgyro.time"
    (( t % 300 == 0 )) && printf "%d\n%d.0\n" $t $t > "DIR/out.cgyro.tag"
    sleep 0.2
done'''


def _watchdog(rho_dir):
    cg = types.SimpleNamespace(_load_balance=None, _WALL_BUDGET_WATCHDOG=CGYROtools.CGYRO._WALL_BUDGET_WATCHDOG)
    wrap = types.MethodType(CGYROtools.CGYRO._wall_budget_wrap, cg)
    return wrap(FAKE_CGYRO.replace("DIR", str(rho_dir)), str(rho_dir))


def test_withdrawn_stop_is_not_honoured():
    d = Path(tempfile.mkdtemp())
    proc = subprocess.Popen(["bash", "-c", _watchdog(d)], start_new_session=True)
    try:
        time.sleep(2)
        (d / "mitim_stop").write_text("test\n")
        time.sleep(30)          # one ~20 s watchdog pass has seen it: it now waits for the restart write
        (d / "mitim_stop").unlink()
        time.sleep(40)          # the restart write (~60 s) has happened
        assert (d / "out.cgyro.tag").exists(), "the fake CGYRO should have written its restart by now"
        assert proc.poll() is None, "a withdrawn stop request must not end the radius"
        assert not (d / "mitim_budget.tag").exists(), (d / "mitim_budget.tag").read_text()
    finally:
        # the watchdog runs CGYRO in its own process group (set -m): kill both groups
        subprocess.run(["pkill", "-KILL", "-f", str(d)])
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        shutil.rmtree(d, ignore_errors=True)
    print("PASS test_withdrawn_stop_is_not_honoured")


if __name__ == "__main__":
    test_withdrawn_stop_is_not_honoured()
    print("\nALL TESTS PASSED")
