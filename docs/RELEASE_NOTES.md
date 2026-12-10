# vX.Y.Z — TITLE

DESCRIPTION

### New Features

*   💾 **Startup backup of `optimization_data.csv`.** Each optimization start copies the existing tabular to
    `Outputs/optimization_data_backup_<YYYYmmdd-HHMMSS>.csv` before it can be overwritten (cold start), cleaned
    (`_validate`) or rewritten, so a file truncated by a job killed mid-write can be restored.
    `evaluation_options.backup_tabular: false` turns it off.


### Bug Fixes

*   🐛 **NEW BUG FIX**, description

### Changes for developers (internal execution)

*   🔎 **NEW CHANGE**, description

### Back-compatibility considerations and defaults

*   🔮 **NEW CONSIDERATION**, description

---

*Thanks to everyone who contributed to this release: USER LIST. Portions of this release were developed with AI-assisted coding (Claude Code).*
