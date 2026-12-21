"""
test_launcher_exit_codes.py
===========================
mitim_run_portals and mitim_run_maestro must end with a NONZERO exit code when the run ends by an exception
or is killed by a termination signal (SLURM sends SIGTERM at the time limit or on preemption), so that a
batch wrapper can tell a finished run from a failed or killed one. The workflow itself is replaced by a
stub; each launcher runs in its own Python process.

Run as:

    python tests/dev_tests/test_launcher_exit_codes.py
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

PORTALS = '''
from mitim_modules.portals.scripts import run_portals as launcher
class Portals:
    def __init__(self, *a, **k): pass
    def prep(self, *a, **k): pass
class BO:
    def __init__(self, *a, **k): pass
    def run(self): workflow()
launcher.PORTALSmain.portals, launcher.STRATEGYtools.MITIM_BO = Portals, BO
sys.argv = ["mitim_run_portals", FOLDER, "--batch"]
'''

MAESTRO = '''
from mitim_modules.maestro.scripts import run_maestro as launcher
launcher.run_maestro_local = lambda *a, **k: workflow()
sys.argv = ["mitim_run_maestro", FOLDER]
'''


def _launch(stub, mode):
    '''A Python process running the launcher's main() with the workflow replaced by `mode` ("raise" or "hang").'''
    folder = tempfile.mkdtemp()
    script = Path(folder) / "launch.py"
    script.write_text(textwrap.dedent(f'''
        import sys, time
        FOLDER = {folder!r}
        def workflow():
            if {mode!r} == "raise":
                raise RuntimeError("workflow failed")
            print("ready", flush=True)
            time.sleep(120)
    ''') + textwrap.dedent(stub) + "launcher.main()\n")
    env = dict(os.environ, PYTHONPATH=f"{SRC}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    return subprocess.Popen([sys.executable, str(script)], cwd=folder, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _exit_on_exception(stub):
    proc = _launch(stub, "raise")
    out, _ = proc.communicate(timeout=300)
    assert proc.returncode != 0 and "workflow failed" in out, (proc.returncode, out[-2000:])


def _exit_on_sigterm(stub):
    proc = _launch(stub, "hang")
    for line in proc.stdout:
        if line.strip() == "ready":
            break
    proc.send_signal(signal.SIGTERM)
    proc.communicate(timeout=120)
    assert proc.returncode != 0, proc.returncode


def test_portals_launcher():
    _exit_on_exception(PORTALS)
    _exit_on_sigterm(PORTALS)
    print("PASS test_portals_launcher")


def test_maestro_launcher():
    _exit_on_exception(MAESTRO)
    _exit_on_sigterm(MAESTRO)
    print("PASS test_maestro_launcher")


if __name__ == "__main__":
    test_portals_launcher()
    test_maestro_launcher()
    print("\nALL TESTS PASSED")
