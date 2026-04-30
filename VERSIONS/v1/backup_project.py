"""
backup_project.py — Auto-backup system for Medical AI Assistant
===============================================================
Creates timestamped snapshots of critical project assets.

Usage:
    python backup_project.py                    # full backup
    python backup_project.py --quick            # skip large datasets, only model + rag + config
    python backup_project.py --list             # list available backups
    python backup_project.py --only configs     # only backup config files
"""

import os
import sys
import json
import shutil
import hashlib
import tarfile
import datetime
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
BACKUP_ROOT = PROJECT_ROOT / "BACKUPS"
EXCLUDES = {".git", "__pycache__", "venv", ".gitattributes", "BACKUPS", "VERSIONS", "node_modules"}

CRITICAL_DIRS = [
    "exported_checkpoints",
    "backend/models/data/vector_db",
]

IMPORTANT_DIRS = [
    "backend/models",
    "backend/app.py",
    "backend/.env",
    "medical_audio_classifier/src",
    "medical_audio_classifier/config.py",
    "respiratory_classifier",
    "checkpoints",
    "data/vector_db",
]

LARGE_DATASETS = [
    "data/sound",
    "data/coswara",
    "data/skin_final",
    "data/skin_images",
    "data/new skin dataset",
    "data/skin last dataset",
    "data/Acne datasete",
    "data/ISIC2018",
    "data/ISIC2019",
    "data/ICBHI_final_database",
    "data/ICBHI_final_database.zip",
    "data/new dataset.zip",
    "data/skin last dataset.zip",
]


def get_timestamp():
    return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")


def get_size(path):
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for f in path.rglob("*"):
        if f.is_file() and not any(p in f.parts for p in EXCLUDES):
            total += f.stat().st_size
    return total


def safe_copy(src, dst, description=""):
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        return 0, f"SKIP (not found): {description or src.name}"
    try:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            size = src.stat().st_size
            return size, f"OK ({_fmt(size)}): {description or src.name}"
        else:
            dst.mkdir(parents=True, exist_ok=True)
            total = 0
            count = 0
            for f in src.rglob("*"):
                if f.is_file() and not any(p in f.parts for p in EXCLUDES):
                    rel = f.relative_to(src)
                    target = dst / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
                    total += f.stat().st_size
                    count += 1
            return total, f"OK ({_fmt(total)}, {count} files): {description or src.name}"
    except Exception as e:
        return 0, f"ERROR: {description or src.name} — {e}"


def _fmt(b):
    if b > 1e9:
        return f"{b/1e9:.2f} GB"
    if b > 1e6:
        return f"{b/1e6:.2f} MB"
    if b > 1e3:
        return f"{b/1e3:.1f} KB"
    return f"{b} B"


def list_backups():
    if not BACKUP_ROOT.is_dir():
        print("No backups found.")
        return
    backups = sorted(BACKUP_ROOT.iterdir(), reverse=True)
    if not backups:
        print("No backups found.")
        return
    print(f"\n{'Backup':<22} {'Size':>12}  {'Contents'}")
    print("-" * 70)
    for b in backups:
        if b.is_dir():
            manifest = b / "backup_manifest.json"
            total_size = 0
            entry_count = 0
            if manifest.exists():
                try:
                    data = json.loads(manifest.read_text())
                    total_size = data.get("total_size_bytes", 0)
                    entry_count = len(data.get("entries", []))
                except Exception:
                    pass
            label = b.name
            size_str = _fmt(total_size) if total_size else "?"
            print(f"{label:<22} {size_str:>12}  ({entry_count} entries)")


def create_backup(quick=False, only_configs=False):
    timestamp = get_timestamp()
    backup_dir = BACKUP_ROOT / timestamp
    backup_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  BACKUP: {timestamp}")
    print(f"{'='*60}")
    print(f"  Destination: {backup_dir}\n")

    entries = []
    total_size = 0

    if only_configs:
        sources = [
            ("backend/.env", "Backend env config"),
            ("backend/models", "Backend models code"),
            ("medical_audio_classifier/config.py", "Audio classifier config"),
            ("respiratory_classifier/config.py", "Respiratory config"),
            ("respiratory_classifier", "Respiratory classifier (config only)"),
            ("docker-compose.yml", "Docker compose"),
            ("start_server.py", "Server launcher"),
            ("run_server.py", "Server runner"),
            ("health_check.py", "Health check"),
            ("backend/app.py", "Flask app"),
        ]
    else:
        sources = []
        for d in CRITICAL_DIRS + IMPORTANT_DIRS:
            p = Path(d)
            sources.append((str(p), str(p)))
        if not quick:
            for d in LARGE_DATASETS:
                p = Path(d)
                if p.exists():
                    sources.append((str(p), f"Dataset: {p.name}"))

    for src_rel, desc in sources:
        src_path = PROJECT_ROOT / src_rel
        if not src_path.exists():
            print(f"  [SKIP] {desc} — not found")
            continue
        dst_path = backup_dir / src_rel
        size, msg = safe_copy(src_path, dst_path, desc)
        entries.append({"source": src_rel, "size_bytes": size, "status": msg})
        total_size += size
        print(f"  [{msg}]")

    config_files = [
        "docker-compose.yml", "start_server.py", "run_server.py",
        "health_check.py", "requirements.txt", ".gitattributes",
    ]
    for cf in config_files:
        src = PROJECT_ROOT / cf
        if src.exists():
            dst = backup_dir / cf
            size, msg = safe_copy(src, dst, cf)
            entries.append({"source": cf, "size_bytes": size, "status": msg})
            total_size += size

    manifest = {
        "backup_id": timestamp,
        "created_at": datetime.datetime.utcnow().isoformat(),
        "quick": quick,
        "only_configs": only_configs,
        "total_size_bytes": total_size,
        "total_size_human": _fmt(total_size),
        "entry_count": len(entries),
        "entries": entries,
    }
    (backup_dir / "backup_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n{'='*60}")
    print(f"  BACKUP COMPLETE")
    print(f"  Size: {_fmt(total_size)}")
    print(f"  Entries: {len(entries)}")
    print(f"  Location: {backup_dir}")
    print(f"{'='*60}\n")
    return backup_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Medical AI Assistant — Backup System")
    parser.add_argument("--quick", action="store_true", help="Skip large datasets")
    parser.add_argument("--list", action="store_true", help="List available backups")
    parser.add_argument("--only", choices=["configs"], help="Backup only config files")
    args = parser.parse_args()

    if args.list:
        list_backups()
    elif args.only == "configs":
        create_backup(only_configs=True)
    elif args.quick:
        create_backup(quick=True)
    else:
        create_backup()
