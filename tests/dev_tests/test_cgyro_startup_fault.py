"""
test_cgyro_startup_fault.py
===========================
A CGYRO array element that dies at start-up from a node fault (sacct FAILED or NODE_FAIL before
out.cgyro.timing was ever written) is resubmitted once on another node (within max_resubmits_per_rho),
with that node excluded; the node stays excluded from every later resubmit of the evaluation. The slurm
exclude list of config_user.json is read again at every submission, so an edit reaches a running driver.

Mocks the mitim_job and a config file, no cluster. Run as:

    python tests/dev_tests/test_cgyro_startup_fault.py
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cgyro_inlink_continuation import FOLDER, FakeSim, poll, row   # the same fakes

from mitim_tools.misc_tools import CONFIGread, FARMINGtools


def startup_row(since):
    return dict(row("STALLED_INIT", since, tag="-"), raw_state="INITIALIZED")


def test_startup_failure_is_retried_once_elsewhere():
    sim = FakeSim(rescue_interrupted=False)
    job = sim.simulation_job
    job.sacct["12345_2"] = "FAILED"
    job.nodes["12345_2"] = "gpu-node-a"
    job.next_jobid = "70001"
    poll(sim, startup_row(2000))
    assert len(job.resubmits) == 1, job.resubmits
    _, label, exclude = job.resubmits[0]
    assert label == "_resubmit_rho_0.6712_a1" and exclude == "gpu-node-a"
    assert not job.commands("scancel"), "the element is already dead"
    entry = sim._resubmit_ledger[FOLDER]
    assert entry["n_attempts"] == 1 and entry["bad_nodes"] == ["gpu-node-a"] and entry["status"] == "active"

    # the retry fails at start-up too: the stall budget (1) is spent, nothing more
    job.sacct["70001"] = "NODE_FAIL"
    job.nodes["70001"] = "gpu-node-b"
    poll(sim, startup_row(2000))
    assert len(job.resubmits) == 1 and sim._resubmit_ledger[FOLDER]["status"] == "EXHAUSTED"
    print("PASS test_startup_failure_is_retried_once_elsewhere")


def test_a_failure_after_start_is_not_retried():
    # CGYRO ran (out.cgyro.timing exists) and then failed: an error of the run, not of the node
    sim = FakeSim(rescue_interrupted=False)
    job = sim.simulation_job
    job.sacct["12345_2"] = "FAILED"
    poll(sim, row("STALLED", 2000))
    assert not job.resubmits and sim._resubmit_ledger[FOLDER]["status"] == "TERMINAL_NO_RESCUE:FAILED"
    print("PASS test_a_failure_after_start_is_not_retried")


def test_bad_nodes_are_excluded_from_every_later_resubmit():
    # another radius of the evaluation already failed on gpu-node-a: this radius's stall resubmit avoids it
    other = {"n_attempts": 1, "child_jobids": ["70001"], "last_action_at": None, "status": "active", "bad_nodes": ["gpu-node-a"]}
    sim = FakeSim(ledger={"base_cgyro/rho_0.9000": other})
    job = sim.simulation_job
    job.sacct["12345_2"] = "RUNNING"
    poll(sim, row("STALLED", 2000))
    assert job.resubmits and job.resubmits[-1][2] == "node05,gpu-node-a", job.resubmits
    print("PASS test_bad_nodes_are_excluded_from_every_later_resubmit")


def test_exclude_is_read_again_at_every_submission():
    tmp = Path(tempfile.mkdtemp())
    config = tmp / "config_user.json"
    block = {"machine": "cluster.example", "slurm": {"partition": "gpu", "exclude": "node1"}}
    config.write_text(json.dumps({"preferences": {"cgyro": "clusterA"}, "clusterA": block}))
    previous = CONFIGread.config_manager._config_file_path
    CONFIGread.config_manager._config_file_path = config
    try:
        job = FARMINGtools.mitim_job.__new__(FARMINGtools.mitim_job)
        job.machineSettings = {"config_block": "clusterA", "machine": "local", "slurm": {"partition": "gpu", "exclude": "node1"}}
        assert job.current_slurm_allocation("bad7")["exclude"] == "node1,bad7"
        # the config is edited while the driver runs
        edited = copy.deepcopy(block)
        edited["slurm"]["exclude"] = "node1,node[20,22-24]"
        config.write_text(json.dumps({"preferences": {"cgyro": "clusterA"}, "clusterA": edited}))
        allocation = job.current_slurm_allocation("node1,bad7")
        assert allocation["exclude"] == "node1,node[20,22-24],bad7" and allocation["partition"] == "gpu"
        assert job.machineSettings["slurm"]["exclude"] == "node1", "the loaded settings are not modified"
        # a record written before config_block existed finds its block by host name
        job.machineSettings = {"machine": "cluster.example", "slurm": {"partition": "gpu"}}
        assert job.current_slurm_allocation()["exclude"] == "node1,node[20,22-24]"
    finally:
        CONFIGread.config_manager._config_file_path = previous
    print("PASS test_exclude_is_read_again_at_every_submission")


if __name__ == "__main__":
    test_startup_failure_is_retried_once_elsewhere()
    test_a_failure_after_start_is_not_retried()
    test_bad_nodes_are_excluded_from_every_later_resubmit()
    test_exclude_is_read_again_at_every_submission()
    print("\nALL TESTS PASSED")
