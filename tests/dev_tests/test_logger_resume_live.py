"""
test_logger_resume_live.py
==========================
LOGtools.Logger is the stdout tee behind Outputs/optimization_log.txt (every MITIM_BO run, PORTALS included) and
MAESTRO's Outputs/maestro.log.

- A resumed run (append=True, which MITIM_BO passes when not cold-starting) keeps the earlier content of the log and
  writes a separator; a run that asks to append to an absent or empty log starts it as a new run; a cold start
  (append=False) starts the file anew.
- The file grows while the run goes: every line reaches the disk at once, so the log can be followed (before, it was
  fully buffered and stayed empty for hours when a run printed little, e.g. while waiting on transport evaluations).

Run as:

    python tests/dev_tests/test_logger_resume_live.py
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

mitim_root = Path(__file__).resolve().parents[2] / "src"
if str(mitim_root) not in sys.path:
    sys.path.insert(0, str(mitim_root))

from mitim_tools.misc_tools import LOGtools


def _log(path, append):
    return LOGtools.Logger(logFile=path, append=append, writeAlsoTerminal=False)


def test_resume_keeps_the_log_and_cold_start_restarts_it():
    folder = Path(tempfile.mkdtemp())
    path = folder / "optimization_log.txt"

    first = _log(path, append=True)          # first launch without --cold: nothing to resume yet
    first.write("evaluation 0 done\n")
    first.close()
    text = path.read_text()
    assert text.startswith("* New run") and "Run resumed" not in text, text

    resumed = _log(path, append=True)
    resumed.write("evaluation 1 done\n")
    resumed.close()
    text = path.read_text()
    assert text.startswith("* New run") and "evaluation 0 done" in text, text
    assert text.index("Run resumed") < text.index("evaluation 1 done"), text

    cold = _log(path, append=False)
    cold.close()
    text = path.read_text()
    assert text.startswith("* New run") and "evaluation 0 done" not in text, text
    shutil.rmtree(folder)
    print("PASS test_resume_keeps_the_log_and_cold_start_restarts_it")


def test_log_grows_while_the_run_goes():
    folder = Path(tempfile.mkdtemp())
    path = folder / "optimization_log.txt"
    log = _log(path, append=False)
    size_start = path.stat().st_size
    assert size_start > 0, "the header must be on disk before the run prints anything"
    log.write("\x1b[1mwaiting on transport\x1b[0m\n")   # one short line, then a long quiet wait
    assert path.read_text().endswith("waiting on transport\n"), path.read_text()
    log.close()
    shutil.rmtree(folder)
    print("PASS test_log_grows_while_the_run_goes")


if __name__ == "__main__":
    test_resume_keeps_the_log_and_cold_start_restarts_it()
    test_log_grows_while_the_run_goes()
    print("\nALL TESTS PASSED")
