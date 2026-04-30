# Safety & Recovery System

This directory contains the Medical AI Assistant's safety infrastructure — backup, versioning, and recovery tools.

## Quick Reference

| Command | Action |
|---|---|
| `python backup_project.py` | Full backup of all critical assets |
| `python backup_project.py --quick` | Backup without large datasets |
| `python backup_project.py --list` | List all backups |
| `python version_project.py` | Create full version snapshot |
| `python version_project.py --quick` | Version without non-critical data |
| `python version_project.py --list` | List all versions |
| `python version_project.py --check integrity` | Verify all version checksums |
| `python restore_project.py` | Interactive restore menu |
| `python restore_project.py --auto` | Restore from latest version + backup |
| `python restore_project.py --check` | Verify current project integrity |
| `python restore_project.py --dry-run --from-version v1` | Preview restore without changes |

## Folder Structure

```
project/
├── BACKUPS/
│   └── YYYY-MM-DD_HH-MM/
│       ├── backup_manifest.json   # Backup metadata + file list
│       ├── exported_checkpoints/  # Model files
│       ├── backend/               # Code + config
│       └── ...
├── VERSIONS/
│   ├── v1/
│   │   ├── VERSION_SNAPSHOT       # Marker file
│   │   └── version_manifest.json  # Full manifest with SHA256 checksums
│   ├── v2/
│   └── ...
├── backup_project.py              # Backup creation script
├── version_project.py             # Version snapshot script
└── restore_project.py             # Restoration script
```

## Recovery Scenarios

### Full machine loss
1. `git clone <repo>` to get code
2. Git LFS pull to get model files
3. `python restore_project.py --auto` to restore versioned assets

### Corrupted working directory
1. `python restore_project.py --list-versions`
2. `python restore_project.py --from-version v3`

### Before a risky operation
1. `python backup_project.py --quick`

## Safety Guarantees

- **Never deletes** original working files — only copies
- **SHA256 checksums** stored in every version manifest
- **Integrity check** validates all versions against stored checksums
- **Dry-run mode** previews restore without touching files
- **Interactive confirmations** prevent accidental overwrites
- **Auto-restore** finds latest version + backup intelligently

## Git Integration

- BACKUPS/ and VERSIONS/ are listed in .gitignore (add if missing)
- Version snapshots store the git commit hash at creation time
- Git LFS tracked files (.pth, .pt, .safetensors) are NOT duplicated
- Recovery from Git + LFS pull + version restore = full project reconstruction
