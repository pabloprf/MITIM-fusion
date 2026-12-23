"""
test_repeat_only_missing.py
===========================
When one radius of a dispatch comes back without its outputs, the repeat re-runs ONLY that radius and keeps
what the failed one left (its log) before the repeat overwrites it.

- mitim_job.run() on a local job with a scratch folder: a fake code fails once on one of three radii; the
  repeat runs that radius alone (the other two ran exactly once), every radius ends with its output, and the
  failed attempt's log sits in <parent>/failed_attempts/attempt_1/<radius>/.
- All radii missing: the whole dispatch is repeated, as before.
- No command_for_folders (array scripts): the whole dispatch is repeated, the failed log is still kept.
- SIMtools: JobScript.for_folders keeps the builder and drops the other folders; the outer "repeat once" of
  _dispatch_blocking re-prepares the job with only the radii without outputs.

Run as:

    python tests/dev_tests/test_repeat_only_missing.py
"""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

mitim_root = Path(__file__).resolve().parents[2] / "src"
if str(mitim_root) not in sys.path:
    sys.path.insert(0, str(mitim_root))

from mitim_tools.misc_tools import CONFIGread, FARMINGtools
from mitim_tools.simulation_tools import SIMtools

OUTPUT = "out.fake"
FOLDERS = ["rho_a", "rho_b", "rho_c"]


@contextlib.contextmanager
def _harness():
    """Batch session (no tty), verbose 3, no sleeping."""
    saved = (FARMINGtools.time.sleep, CONFIGread.read_verbose_level, sys.stdin)
    FARMINGtools.time.sleep = lambda seconds: None
    CONFIGread.read_verbose_level = lambda: 3
    sys.stdin = io.StringIO()
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            yield log
    finally:
        FARMINGtools.time.sleep, CONFIGread.read_verbose_level, sys.stdin = saved


def _fake_code(folder, failing):
    '''Counts its runs per radius in the radius folder, logs each one, and fails the first run of `failing`.'''
    exe = folder / "fake_code"
    exe.write_text(
        "#!/usr/bin/env bash\n"
        'd="$1"; n=$(( $(cat "$d/count" 2>/dev/null || echo 0) + 1 )); echo $n > "$d/count"\n'
        f'case " {" ".join(failing)} " in *" $(basename "$d") "*) [ $n -eq 1 ] && {{ echo "run $n failed: traceback here" > "$d/code.log"; exit 1; }};; esac\n'
        f'echo "run $n ok" > "$d/code.log"; echo fluxes > "$d/{OUTPUT}"\n')
    exe.chmod(0o755)
    return exe


def _local_job(failing, narrow=True):
    '''Local job with a scratch folder (staged, executed, retrieved), its command built by SIMtools.BashScript.'''
    base = Path(tempfile.mkdtemp())
    local, scratch = base / "sim" / "tmp_fake", base / "scratch"
    for f in FOLDERS:
        (local / f).mkdir(parents=True)
        (local / f / "input.fake").write_text("x\n")
    scratch.mkdir()
    exe = _fake_code(base, failing)
    script = SIMtools.BashScript(FOLDERS, lambda folder, n, p, **kw: f"{exe} {p}/{folder}", 1, str(scratch), max_parallel=3)

    job = FARMINGtools.mitim_job(local)
    job.machineSettings = {"machine": "local", "modules": "", "slurm": {}}
    job.folderExecution = str(scratch)
    job.run_in_place = False
    job.launchSlurm = False
    job.slurm_settings = {}
    job.prep(script.command, input_folders=[local / f for f in FOLDERS], output_folders=FOLDERS,
             check_files_in_folder={f: [OUTPUT] for f in FOLDERS})
    job.command_for_folders = (lambda subset: [script.for_folders(subset).command]) if narrow else None
    return job, base, local


def _runs(local, folder):
    return int((local / folder / "count").read_text())


def test_repeat_runs_only_the_missing_radius():
    job, base, local = _local_job(failing=["rho_b"])
    with _harness() as log:
        job.run(waitYN=True, attempts_execution=2)
    out = log.getvalue()
    assert all((local / f / OUTPUT).exists() for f in FOLDERS)
    assert [_runs(local, f) for f in FOLDERS] == [1, 2, 1], [_runs(local, f) for f in FOLDERS]
    kept = base / "sim" / "failed_attempts" / "attempt_1" / "rho_b" / "code.log"
    assert kept.read_text() == "run 1 failed: traceback here\n", kept
    assert not (base / "sim" / "failed_attempts" / "attempt_1" / "rho_a").exists()
    assert "the repeat runs only 1: rho_b" in out, out
    shutil.rmtree(base)
    print("PASS test_repeat_runs_only_the_missing_radius")


def test_all_missing_repeats_everything():
    job, base, local = _local_job(failing=FOLDERS)
    with _harness() as log:
        job.run(waitYN=True, attempts_execution=2)
    assert [_runs(local, f) for f in FOLDERS] == [2, 2, 2]
    assert all((base / "sim" / "failed_attempts" / "attempt_1" / f / "code.log").exists() for f in FOLDERS)
    assert "the repeat runs only" not in log.getvalue()
    shutil.rmtree(base)
    print("PASS test_all_missing_repeats_everything")


def test_without_command_for_folders_repeats_everything_and_keeps_the_log():
    job, base, local = _local_job(failing=["rho_c"], narrow=False)
    with _harness():
        job.run(waitYN=True, attempts_execution=2)
    assert [_runs(local, f) for f in FOLDERS] == [2, 2, 2]
    assert (base / "sim" / "failed_attempts" / "attempt_1" / "rho_c" / "code.log").read_text().startswith("run 1 failed")
    shutil.rmtree(base)
    print("PASS test_without_command_for_folders_repeats_everything_and_keeps_the_log")


def test_script_for_folders():
    call = lambda folder, n, p, **kw: f"code {folder}"
    for script in (SIMtools.BashScript(FOLDERS, call, 1, "/x", max_parallel=2), SIMtools.StandardSlurmScript(FOLDERS, call, 1, "/x")):
        sub = script.for_folders(["rho_c", "rho_a"])
        assert type(sub) is type(script) and sub.folders == ["rho_a", "rho_c"]
        assert "rho_b" not in sub.command and "rho_a" in sub.command and "rho_c" in sub.command
        assert "rho_b" in script.command  # the original is untouched
    print("PASS test_script_for_folders")


def test_outer_retry_prepares_only_the_missing_radii():
    prepared, kept = [], []
    job = SimpleNamespace(check_files_in_folder={}, scheduler=None, command_for_folders=lambda s: s,
                          missing_folders=lambda check: ["rho_b"],
                          _keep_failed_folders=lambda folders, attempt: kept.append((folders, attempt)))
    sim = SimpleNamespace(simulation_job=job, _prepare_job=lambda *a: prepared.append(a))
    script = SIMtools.BashScript(FOLDERS, lambda folder, n, p, **kw: f"code {folder}", 1, "/x")
    settings = SimpleNamespace(code="fake", attempts_execution=2)
    folders = [Path("/tmp/x") / f for f in FOLDERS]
    with _harness():
        rerun = SIMtools.mitim_simulation._narrow_blocking_retry(sim, folders, FOLDERS, script, "resolved", settings)
    assert rerun == [Path("/tmp/x/rho_b")]
    assert kept == [(["rho_b"], 2)]
    (f_abs, f_rel, sub, resolved, _), = prepared
    assert f_rel == ["rho_b"] and sub.folders == ["rho_b"] and resolved == "resolved"
    # nothing complete: everything is repeated, the job is not re-prepared
    job.missing_folders = lambda check: FOLDERS
    prepared.clear()
    with _harness():
        assert SIMtools.mitim_simulation._narrow_blocking_retry(sim, folders, FOLDERS, script, "resolved", settings) == folders
    assert prepared == []
    print("PASS test_outer_retry_prepares_only_the_missing_radii")


if __name__ == "__main__":
    test_repeat_runs_only_the_missing_radius()
    test_all_missing_repeats_everything()
    test_without_command_for_folders_repeats_everything_and_keeps_the_log()
    test_script_for_folders()
    test_outer_retry_prepares_only_the_missing_radii()
    print("\nALL PASS")
