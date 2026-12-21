import os
import json
import re
import socket
import getpass
from pathlib import Path
from mitim_tools.misc_tools import IOtools, LOGtools
from mitim_tools.misc_tools.LOGtools import printMsg
from IPython import embed


class MachineConfig(dict):
    """
    Typed view of a machine configuration.

    Backed by a plain ``dict`` so all existing ``d[key]``, ``d.get(...)``,
    and mutation call-sites keep working unchanged. In addition, a small set
    of well-known fields is exposed as attributes for readable access and
    static-analysis friendliness:

        machine, user, folderWork, cores_per_node, gpus_per_node,
        slurm, modules, tunnel, port, identity, isTunnelSameMachine

    Keeping it a ``dict`` subclass is deliberate — it lets the typed shape
    slide in without a repo-wide refactor of every access pattern. Tools that
    want the types can read attributes; tools that don't still see a dict.
    """

    _TYPED_FIELDS = (
        "machine", "user", "folderWork", "cores_per_node", "gpus_per_node",
        "slurm", "modules", "tunnel", "port", "identity",
        "isTunnelSameMachine",
    )

    def __getattr__(self, name):
        if name in self._TYPED_FIELDS:
            return self.get(name)
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in self._TYPED_FIELDS:
            self[name] = value
        else:
            super().__setattr__(name, value)

    # Helpful accessors for the resolver
    @property
    def has_slurm(self) -> bool:
        return bool((self.get("slurm") or {}).get("partition"))

    @property
    def gpus(self) -> int:
        return int(self.get("gpus_per_node") or 0)

    @property
    def cores(self) -> int:
        return int(self.get("cores_per_node") or 0)

# ---------------------------------------------------------------------------------------------------------------------
# Configuration file
# ---------------------------------------------------------------------------------------------------------------------
'''
Heavily based on results from chatGPT 4o (08/12/2024)
'''

class ConfigManager:
    _instance = None
    _config_file_path = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
        return cls._instance

    def set(self, path: str):
        if self._config_file_path is not None:
            printMsg(f"MITIM > Setting configuration file to: {path}")
        else:
            print(f"MITIM > Setting configuration file to: {path}")
        self._config_file_path = path

    def get(self):
        if self._config_file_path is None:
            if "MITIM_CONFIG" in os.environ:
                self._config_file_path = Path(os.environ["MITIM_CONFIG"]).expanduser()
            
            if self._config_file_path is not None and self._config_file_path.exists():
                printMsg(f"MITIM Configuration file path taken from $MITIM_CONFIG = {self._config_file_path}", typeMsg='i')
            else:
                from mitim_tools import __mitimroot__
                self._config_file_path = __mitimroot__ / "templates" / "config_user.json"
                printMsg(f"[MITIM Configuration file path not set, assuming {self._config_file_path}]")
        return self._config_file_path

config_manager = ConfigManager()

# ---------------------------------------------------------------------------------------------------------------------

_settings_cache = None

def load_settings():
    global _settings_cache
    if _settings_cache is not None:
        return _settings_cache

    _config_file_path = config_manager.get()

    # Load JSON
    with open(_config_file_path, "r") as f:
        settings = json.load(f)

    _settings_cache = settings
    return settings

_verbose_level_cache = None

def read_verbose_level():
    global _verbose_level_cache
    if _verbose_level_cache is not None:
        return _verbose_level_cache

    s = load_settings()
    if "verbose_level" in s["preferences"]:
        verbose = int(s["preferences"]["verbose_level"])
    else:
        verbose = 5

    # Ignore warnings automatically if low level of verbose
    if verbose in [1, 2]:
        LOGtools.ignoreWarnings()

    _verbose_level_cache = verbose
    return verbose

def current_slurm_exclude(machine_settings):
    '''
    slurm "exclude" of the machine block `machine_settings` came from, read from config_user.json NOW
    and not from the process cache, so that a driver running for days picks up a node excluded after it
    started. Settings without "config_block" (submission records written before it existed) find their
    block by host name. Falls back to the exclude the settings carry when the block cannot be found.
    '''
    carried = (machine_settings.get("slurm") or {}).get("exclude")
    try:
        with open(config_manager.get(), "r") as f:
            s = json.load(f)
    except Exception:
        return carried
    block = machine_settings.get("config_block")
    if block not in s:
        hosts = [k for k, v in s.items() if isinstance(v, dict) and v.get("machine") == machine_settings.get("machine")]
        block = hosts[0] if len(hosts) == 1 else None
    if block is None:
        return carried
    return (s[block].get("slurm") or {}).get("exclude")


def merge_exclude(*parts):
    '''One comma-separated slurm exclude list from strings and lists of nodes, each node once, or None.'''
    nodes = []
    for part in parts:
        # commas inside a bracketed range (node[1,4-6]) do not separate nodes
        for node in (re.split(r",(?![^\[]*\])", part) if isinstance(part, str) else (part or [])):
            node = str(node).strip()
            if node and node not in nodes:
                nodes.append(node)
    return ",".join(nodes) or None


def reset_config_cache():
    """Force re-read of config file and verbose level on next access."""
    global _settings_cache, _verbose_level_cache
    _settings_cache = None
    _verbose_level_cache = None

def read_harvest_file():
    '''preferences.harvest_file (central harvest netCDF); None when not configured'''
    s = load_settings()
    return s["preferences"].get("harvest_file", None)

def read_mdsplus_access(machine):
    '''top-level "mdsplus": {<machine>: {"tunnel_host", "mds_server"}} block (experiment_tools.MDStools);
    {} when not configured or when there is no config file (MDSplus access does not need one)'''
    try:
        s = load_settings()
    except FileNotFoundError:
        return {}
    return (s.get("mdsplus") or {}).get(machine) or {}

def read_dpi():
    s = load_settings()
    if "dpi_notebook" in s["preferences"]:
        dpi = int(s["preferences"]["dpi_notebook"])
    else:
        dpi = 100

    return dpi

def machineSettings(
    code="tgyro",
    nameScratch="mitim_tmp",
    forceUsername=None,
    forceMachine=None,
    append_folder_local=None,
):
    """
    This script uses the config json file and completes the information required to run each code

    forceUsername is used to override the json file (for TRANSP PRF), adding also an identity and scratch
    """

    # Determine where to run this code, depending on config file
    s = load_settings()
    machine = s["preferences"][code] if forceMachine is None else forceMachine

    # Paths in scratch should have a one-to-one (and only one) correspondence with local, to avoid overlapping
    nameScratch_full = IOtools.path_overlapping(nameScratch, append_folder_local) if append_folder_local is not None else nameScratch

    """
    Set-up per code and machine
    -------------------------------------------------
    """

    # Detect in-place local execution: machine is local AND scratch is null/missing/empty.
    # In that case the job runs directly in folder_local with no copy-in/copy-out roundtrip.
    is_local_machine = s[machine].get("machine") == "local"
    scratch_cfg = s[machine].get("scratch", None)
    run_in_place = (
        is_local_machine
        and forceUsername is None
        and (scratch_cfg is None or str(scratch_cfg).strip() == "")
    )

    if run_in_place:
        username = s[machine].get("username", "dummy")
        # When called without a local folder (e.g. grab_machine_settings peeks for cpu_count),
        # leave folderWork empty; real job dispatch always provides append_folder_local.
        if append_folder_local is None:
            scratch = ""
        else:
            scratch = str(IOtools.expandPath(append_folder_local))
    elif forceUsername is not None:
        username = forceUsername
        scratch = f"/home/{username}/scratch/{nameScratch_full}"
        scratch = scratch[:255]
    else:
        username = s[machine]["username"] if ("username" in s[machine]) else "dummy"
        scratch = f"{s[machine]['scratch']}/{nameScratch_full}"
        scratch = scratch[:255]
    # ----

    machineSettings = MachineConfig({
        "machine": s[machine]["machine"],
        # the config_user.json block these settings came from (current_slurm_exclude re-reads it)
        "config_block": machine,
        "user": username,
        "tunnel": None,
        "port": None,
        "identity": None,
        "modules": "", #"source ~/.bashrc",
        "folderWork": scratch,
        "run_in_place": run_in_place,
        "slurm": {},
        "cores_per_node": s[machine].get("cores_per_node", None),
        "gpus_per_node": s[machine].get("gpus_per_node", 0),
        "isTunnelSameMachine": (
            bool(s[machine]["isTunnelSameMachine"])
            if "isTunnelSameMachine" in s[machine]
            else False
        ),
    })

    # I can give extra things to load in the config file
    if (
        "modules" in s[machine]
        and s[machine]["modules"] is not None
        and s[machine]["modules"] != ""
    ):
        machineSettings["modules"] = (
            f'{machineSettings["modules"]}\n{s[machine]["modules"]}'
        )

    checkers = ["slurm", "identity", "tunnel", "port", "srun_wrap_calls"]   # srun_wrap_calls: CGYRO bash-mode launcher option (see CGYROtools.code_call)
    for i in checkers:
        if i in s[machine]:
            machineSettings[i] = s[machine][i]

    if "scratch_tunnel" in s[machine]:
        machineSettings["folderWorkTunnel"] = (
            f"{s[machine]['scratch_tunnel']}/{nameScratch_full}"
        )

    # ************************************************************************************************************************
    # Specific case of being already in the machine where I need to run
    # ************************************************************************************************************************

    # Am I already in this machine?
    if machineSettings["machine"] in socket.gethostname():
        # Avoid tunneling and porting if I'm already there
        machineSettings["tunnel"] = machineSettings["port"] = None

        # Avoid sshing if I'm already there except if I'm running with another specific user
        if (forceUsername is None) or (forceUsername == getpass.getuser()):
            machineSettings["machine"] = "local"

    # ************************************************************************************************************************

    if machineSettings["machine"] == "local":
        machineSettings["folderWork"] = IOtools.expandPath(machineSettings["folderWork"])

    if forceUsername is not None:
        machineSettings["identity"] = f"~/.ssh/id_rsa_{forceUsername}"

    return machineSettings
