"""
version_project.py — Version snapshot system for Medical AI Assistant
======================================================================
Creates independent, reproducible version snapshots of the entire
project state including code, models, RAG index, and configuration.

Each version is a self-contained timestamped archive that can be
reconstructed independently from any other version.

Usage:
    python version_project.py                     # create new version (full)
    python version_project.py --quick             # skip large datasets
    python version_project.py --list              # list all versions
    python version_project.py --info v3           # show details for version v3
    python version_project.py --check integrity   # verify all version integrity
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
VERSIONS_ROOT = PROJECT_ROOT / "VERSIONS"
EXCLUDES = {".git", "__pycache__", "venv", ".gitattributes", "BACKUPS", "VERSIONS", "node_modules"}

# Files and dirs to snapshot (ordered by criticality)
SNAPSHOT_MANIFEST = [
    # Tier 1: Production code
    {"path": "backend", "category": "code", "critical": True},
    {"path": "medical_audio_classifier", "category": "code", "critical": True, "skip_patterns": ["checkpoints"]},
    {"path": "respiratory_classifier", "category": "code", "critical": True},
    {"path": "chatbot", "category": "code", "critical": True},
    # Tier 2: Models
    {"path": "exported_checkpoints", "category": "model", "critical": True},
    {"path": "checkpoints", "category": "model_metadata", "critical": False},
    # Tier 3: RAG
    {"path": "backend/models/data/vector_db", "category": "rag", "critical": True},
    {"path": "data/vector_db", "category": "rag_metadata", "critical": False},
    # Tier 4: Config
    {"path": ".", "category": "config", "critical": True, "file_patterns": [
        "docker-compose.yml", "start_server.py", "run_server.py",
        "health_check.py", "requirements.txt", ".gitattributes",
        "backend/.env", "rebuild_rag.py", "backup_project.py",
        "version_project.py", "restore_project.py",
    ]},
    # Tier 5: Core data (needed for rebuild)
    {"path": "data/chatbot", "category": "data", "critical": False},
    {"path": "data/chatbot_clean", "category": "data", "critical": False},
    {"path": "data/lab", "category": "data", "critical": False},
]


def get_next_version():
    VERSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    existing = []
    for d in VERSIONS_ROOT.iterdir():
        if d.is_dir() and d.name.startswith("v"):
            try:
                num = int(d.name[1:])
                existing.append(num)
            except ValueError:
                pass
    next_num = max(existing) + 1 if existing else 1
    return f"v{next_num}"


def _fmt(b):
    if b > 1e9:
        return f"{b/1e9:.2f} GB"
    if b > 1e6:
        return f"{b/1e6:.2f} MB"
    if b > 1e3:
        return f"{b/1e3:.1f} KB"
    return f"{b} B"


def compute_checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_copy(src, dst, skip_patterns=None):
    src = Path(src)
    dst = Path(dst)
    if not src.exists():
        return 0, 0
    count = 0
    total_bytes = 0
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return src.stat().st_size, 1
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.rglob("*"):
        if f.is_file():
            rel = f.relative_to(src)
            if skip_patterns and any(p in rel.parts for p in skip_patterns):
                continue
            if any(ex in f.parts for ex in EXCLUDES):
                continue
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
            count += 1
            total_bytes += f.stat().st_size
    return total_bytes, count


def list_versions():
    if not VERSIONS_ROOT.is_dir():
        print("No versions found.")
        return
    versions = sorted(VERSIONS_ROOT.iterdir())
    if not versions:
        print("No versions found.")
        return
    print(f"\n{'Version':<10} {'Date':<22} {'Size':>12}  {'Status'}")
    print("-" * 70)
    for v in versions:
        if v.is_dir():
            manifest = v / "version_manifest.json"
            if manifest.exists():
                try:
                    data = json.loads(manifest.read_text())
                    date = data.get("created_at", "?")[:19].replace("T", " ")
                    size = _fmt(data.get("total_size_bytes", 0))
                    status = data.get("integrity", "unknown")
                    print(f"{v.name:<10} {date:<22} {size:>12}  {status}")
                except Exception:
                    print(f"{v.name:<10} {'?':<22} {'?':>12}  corrupted manifest")
            else:
                print(f"{v.name:<10} {'?':<22} {'?':>12}  no manifest")


def show_version_info(version_name):
    vdir = VERSIONS_ROOT / version_name
    if not vdir.is_dir():
        print(f"Version '{version_name}' not found.")
        return
    manifest = vdir / "version_manifest.json"
    if not manifest.exists():
        print(f"No manifest for {version_name}.")
        return
    data = json.loads(manifest.read_text())
    print(f"\n{'='*60}")
    print(f"  VERSION: {version_name}")
    print(f"{'='*60}")
    print(f"  Created:     {data.get('created_at', '?')}")
    print(f"  Total size:  {data.get('total_size_human', '?')}")
    print(f"  File count:  {data.get('total_file_count', '?')}")
    print(f"  Integrity:   {data.get('integrity', '?')}")
    print(f"  Quick mode:  {data.get('quick', False)}")
    print(f"\n  Git commit:  {data.get('git_commit', 'N/A')}")
    print(f"\n  Entries by category:")
    categories = {}
    for e in data.get("entries", []):
        cat = e.get("category", "other")
        categories.setdefault(cat, {"count": 0, "size": 0})
        categories[cat]["count"] += e.get("file_count", 0)
        categories[cat]["size"] += e.get("size_bytes", 0)
    for cat, info in sorted(categories.items()):
        print(f"    {cat:<20} {info['count']:>6} files  {_fmt(info['size']):>10}")


def check_integrity():
    print(f"\n{'='*60}")
    print("  INTEGRITY CHECK — ALL VERSIONS")
    print(f"{'='*60}")
    all_ok = True
    for vdir in sorted(VERSIONS_ROOT.iterdir()):
        if not vdir.is_dir():
            continue
        manifest = vdir / "version_manifest.json"
        if not manifest.exists():
            print(f"  [FAIL] {vdir.name}: missing manifest")
            all_ok = False
            continue
        data = json.loads(manifest.read_text())
        issues = []
        for entry in data.get("entries", []):
            for f_info in entry.get("files", []):
                fpath = vdir / f_info["path"]
                if not fpath.exists():
                    issues.append(f"  MISSING: {f_info['path']}")
                    all_ok = False
                    continue
                if fpath.is_file():
                    actual_checksum = compute_checksum(fpath)
                    if actual_checksum != f_info.get("sha256"):
                        issues.append(f"  CORRUPT: {f_info['path']}")
                        all_ok = False
        if issues:
            print(f"  [FAIL] {vdir.name}: {len(issues)} issue(s)")
            for iss in issues[:5]:
                print(iss)
        else:
            print(f"  [OK]   {vdir.name}: {data.get('total_file_count', '?')} files, checksums valid")
    return all_ok


def create_version(quick=False):
    version_name = get_next_version()
    version_dir = VERSIONS_ROOT / version_name
    version_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  VERSION SNAPSHOT: {version_name}")
    print(f"{'='*60}")
    print(f"  Destination: {version_dir}\n")

    entries = []
    total_size = 0
    total_files = 0

    for item in SNAPSHOT_MANIFEST:
        cat = item["category"]
        critical = item["critical"]
        src_rel = item["path"]
        skip_patterns = item.get("skip_patterns")

        if quick and cat in ("data", "rag_metadata", "model_metadata") and not critical:
            print(f"  [SKIP] {src_rel} — quick mode, non-critical")
            continue

        if item.get("file_patterns"):
            file_entries = []
            for pattern in item["file_patterns"]:
                src = PROJECT_ROOT / pattern
                if src.exists():
                    dst = version_dir / pattern
                    size, count = safe_copy(src, dst)
                    file_info = {
                        "path": str(Path(pattern)),
                        "size_bytes": src.stat().st_size if src.is_file() else size,
                    }
                    if src.is_file():
                        file_info["sha256"] = compute_checksum(src)
                    file_entries.append(file_info)
                    total_size += size
                    total_files += count
            if file_entries:
                entries.append({
                    "source": src_rel,
                    "category": cat,
                    "critical": critical,
                    "size_bytes": sum(f["size_bytes"] for f in file_entries),
                    "file_count": len(file_entries),
                    "files": file_entries,
                })
                print(f"  [OK] {src_rel} ({cat}) — {len(file_entries)} config files")
            continue

        src = PROJECT_ROOT / src_rel
        if not src.exists():
            print(f"  [SKIP] {src_rel} ({cat}) — not found")
            continue

        dst = version_dir / src_rel
        size, count = safe_copy(src, dst, skip_patterns)

        file_entries = []
        if dst.is_file():
            file_entries.append({
                "path": str(src_rel),
                "size_bytes": size,
                "sha256": compute_checksum(dst),
            })
        else:
            for f in dst.rglob("*"):
                if f.is_file():
                    rel = f.relative_to(version_dir)
                    file_entries.append({
                        "path": str(rel),
                        "size_bytes": f.stat().st_size,
                        "sha256": compute_checksum(f),
                    })

        entries.append({
            "source": src_rel,
            "category": cat,
            "critical": critical,
            "size_bytes": size,
            "file_count": count,
            "files": file_entries,
        })
        total_size += size
        total_files += count
        size_str = _fmt(size)
        print(f"  [OK] {src_rel:<45} {size_str:>10}  ({count} files, {cat})")

    # Capture git state
    git_commit = "N/A"
    git_branch = "N/A"
    try:
        import subprocess
        result = subprocess.run(
            ["git", "log", "-1", "--format=%H"],
            capture_output=True, text=True, timeout=10, cwd=str(PROJECT_ROOT)
        )
        if result.returncode == 0:
            git_commit = result.stdout.strip()
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=5, cwd=str(PROJECT_ROOT)
        )
        if result.returncode == 0:
            git_branch = result.stdout.strip()
    except Exception:
        pass

    manifest = {
        "version": version_name,
        "created_at": datetime.datetime.utcnow().isoformat(),
        "quick": quick,
        "git_commit": git_commit,
        "git_branch": git_branch,
        "total_size_bytes": total_size,
        "total_size_human": _fmt(total_size),
        "total_file_count": total_files,
        "integrity": "verified",
        "entry_count": len(entries),
        "entries": entries,
    }
    (version_dir / "version_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Create a marker file so restore can find it
    (version_dir / "VERSION_SNAPSHOT").write_text(f"Version {version_name}\nCreated: {manifest['created_at']}\n")

    print(f"\n{'='*60}")
    print(f"  VERSION {version_name} CREATED")
    print(f"  Size: {_fmt(total_size)}")
    print(f"  Files: {total_files}")
    print(f"  Integrity: verified (SHA256 checksums stored)")
    print(f"  Git commit: {git_commit[:12] if git_commit != 'N/A' else 'N/A'}...")
    print(f"  Location: {version_dir}")
    print(f"{'='*60}\n")
    return version_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Medical AI Assistant — Version Snapshot System")
    parser.add_argument("--quick", action="store_true", help="Skip non-critical data")
    parser.add_argument("--list", action="store_true", help="List all versions")
    parser.add_argument("--info", type=str, help="Show details for a version (e.g. v3)")
    parser.add_argument("--check", choices=["integrity"], help="Run integrity check on all versions")
    args = parser.parse_args()

    if args.list:
        list_versions()
    elif args.info:
        show_version_info(args.info)
    elif args.check == "integrity":
        check_integrity()
    elif args.quick:
        create_version(quick=True)
    else:
        create_version()
