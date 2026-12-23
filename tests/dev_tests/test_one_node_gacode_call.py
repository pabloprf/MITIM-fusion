"""
Launch line of one-node gacode calls (TGLF, NEO): the Open MPI 5 variables that keep mpirun's daemons on the
call's own node, and the per-call timeout that ends a hung launch.

Fake `tglf`/`neo` executables on PATH stand in for gacode, so nothing here needs gacode, MPI or SLURM.
"""

import os
import shutil
import stat
import subprocess
import time

import pytest

from mitim_tools.simulation_tools import SIMtools
from mitim_tools.gacode_tools import NEOtools, TGLFtools

HAS_TIMEOUT = shutil.which("timeout") is not None


def _fake_code(bindir, name, body):
    exe = bindir / name
    exe.write_text("#!/usr/bin/env bash\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)


def _run(line, bindir, env_extra=None, timeout=30):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PRTE_MCA_")}
    env["PATH"] = f"{bindir}:{env['PATH']}"
    env.update(env_extra or {})
    return subprocess.run(["bash", "-c", line], capture_output=True, text=True, env=env, timeout=timeout)


@pytest.mark.parametrize("cls", [TGLFtools.TGLF, NEOtools.NEO])
def test_code_call_sets_one_node_variables_and_timeout(cls):
    spec = cls(rhos=[0.5]).run_specifications
    line = spec["code_call"](folder="rho_0.5", p="/scratch/x", n=4, timeout_seconds=spec["call_timeout_seconds"])
    assert SIMtools.ONE_NODE_MPI_ENV in line
    assert f"{spec['code']} -e rho_0.5 -n 4 -p /scratch/x" in line
    assert "timeout --kill-after=30 1800" in line
    # no timeout asked, no timeout in the line
    assert "timeout" not in spec["code_call"](folder="f", p="p", n=1).split(SIMtools.ONE_NODE_MPI_ENV)[1]


def test_variables_reach_the_code_and_user_values_win(tmp_path):
    _fake_code(tmp_path, "neo", 'echo "ras=$PRTE_MCA_ras plm=$PRTE_MCA_plm n=$4"\n')
    line = SIMtools.one_node_gacode_call("neo", "f", 4, "p")
    assert _run(line, tmp_path).stdout.strip() == "ras=^slurm plm=^slurm n=4"
    # a value the user exported (e.g. in the machine's modules string) is kept
    out = _run(line, tmp_path, {"PRTE_MCA_ras": "slurm"}).stdout.strip()
    assert out == "ras=slurm plm=^slurm n=4"


def test_variables_stay_out_of_the_parent_shell(tmp_path):
    # a prefix assignment, never an export: the next command of the job script (e.g. a CGYRO launch) is unaffected
    _fake_code(tmp_path, "tglf", "true\n")
    line = SIMtools.one_node_gacode_call("tglf", "f", 1, "p") + '; echo "after=${PRTE_MCA_ras:-unset}"'
    assert _run(line, tmp_path).stdout.strip() == "after=unset"


def test_no_timeout_command_still_runs(tmp_path):
    # machines without GNU timeout (macOS): the call runs unbounded instead of failing; `command -v timeout`
    # is made to fail so the test means the same on Linux
    _fake_code(tmp_path, "tglf", "echo ran\n")
    env_path = f"{tmp_path}:/usr/bin:/bin"
    line = SIMtools.one_node_gacode_call("tglf", "f", 1, "p", timeout_seconds=5)
    r = subprocess.run(["/bin/bash", "-c", f"command() {{ [ \"$2\" = timeout ] && return 1; builtin command \"$@\"; }}; {line}"],
                       capture_output=True, text=True, env={"PATH": env_path}, timeout=30)
    assert r.stdout.strip() == "ran"


@pytest.mark.skipif(not HAS_TIMEOUT, reason="GNU timeout not installed (e.g. macOS)")
def test_hung_launch_times_out_with_its_children(tmp_path):
    # a hung mpirun: the code script starts a child that never returns, and waits on it
    pidfile = tmp_path / "child.pid"
    _fake_code(tmp_path, "neo", f"sleep 300 & echo $! > {pidfile}; wait\n")
    t0 = time.time()
    r = _run(SIMtools.one_node_gacode_call("neo", "f", 1, "p", timeout_seconds=2), tmp_path)
    assert time.time() - t0 < 20
    assert r.returncode == 124
    child = int(pidfile.read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def _recording_call(folder, p, n=1, additional_command="", timeout_seconds=None, **kwargs):
    return f"run {folder} t={timeout_seconds}"


def _cgyro_like_call(folder, p, n=1, additional_command="", watchdog=None, resolved=None):
    return f"cgyro {folder}"


@pytest.mark.parametrize("builder", ["bash", "standard", "array"])
def test_job_scripts_pass_the_timeout_to_every_call(builder):
    kwargs = {"call_kwargs": {"timeout_seconds": 60}}
    folders = ["a", "b"]
    script = {"bash": lambda: SIMtools.BashScript(folders, _recording_call, 1, "/x", max_parallel=2, **kwargs),
              "standard": lambda: SIMtools.StandardSlurmScript(folders, _recording_call, 1, "/x", **kwargs),
              "array": lambda: SIMtools.ArraySlurmScript(folders, _recording_call, 1, "/x", **kwargs)}[builder]()
    assert "t=60" in script.command
    if builder == "array":
        assert all("t=60" in c for c in script.per_folder_commands.values())


def test_codes_without_a_timeout_get_no_extra_kwarg():
    # CGYRO's code_call takes no timeout_seconds: with no call_kwargs it must build as before
    script = SIMtools.StandardSlurmScript(["a"], _cgyro_like_call, 1, "/x")
    assert "cgyro a" in script.command
