"""
restore_project.py — One-command recovery system for Medical AI Assistant
==========================================================================
Restores the entire project from:
  1. A version snapshot (VERSIONS/v*)
  2. A timestamped backup (BACKUPS/YYYY-MM-DD_HH-MM)
  3. Git + latest backup (automatic mode)

Usage:
    python restore_project.py                        # interactive mode
    python restore_project.py --list-versions        # show available versions
    python restore_project.py --list-backups         # show available backups
    python restore_project.py --from-version v3      # restore from version v3
    python restore_project.py --from-backup 2026-04-30_16-00  # restore from backup
    python restore_project.py --auto                 # auto: latest git + latest backup
    python restore_project.py --dry-run --from-version v3  # preview without copying
    python restore_project.py --check                # verify current project integrity
"""

import os
import sys
import json
import shutil
import hashlib
import datetime
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
BACKUP_ROOT = PROJECT_ROOT / "BACKUPS"
VERSIONS_ROOT = PROJECT_ROOT / "VERSIONS"
EXCLUDES = {".git", "__pycache__", "venv", "BACKUPS", "VERSIONS", "node_modules"}


def _fmt(b):
    if b > 1e9:
        return f"{b/1e9:.2f} GB"
    if b > 1e6:
        return f"{b/1e6:.2f} MB"
    return f"{b/1e3:.1f} KB" if b > 1e3 else f"{b} B"


def confirm(prompt):
    response = input(f"  {prompt} [y/N]: ").strip().lower()
    return response in ("y", "yes")


def get_size_human(path):
    path = Path(path)
    if not path.exists():
        return "0 B"
    if path.is_file():
        return _fmt(path.stat().st_size)
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return _fmt(total)


def compute_checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_restore_source(source_type, source_identifier):
    if source_type == "version":
        vdir = VERSIONS_ROOT / source_identifier
        if not vdir.is_dir():
            return False, f"Version '{source_identifier}' not found in VERSIONS/"
        manifest = vdir / "version_manifest.json"
        if not manifest.exists():
            return False, f"Version '{source_identifier}' missing manifest (corrupted)"
        data = json.loads(manifest.read_text())
        return True, data

    elif source_type == "backup":
        bdir = BACKUP_ROOT / source_identifier
        if not bdir.is_dir():
            return False, f"Backup '{source_identifier}' not found in BACKUPS/"
        manifest = bdir / "backup_manifest.json"
        if not manifest.exists():
            return False, f"Backup '{source_identifier}' missing manifest (corrupted)"
        data = json.loads(manifest.read_text())
        return True, data

    return False, "Unknown source type"


def restore_from_version(version_name, dry_run=False):
    vdir = VERSIONS_ROOT / version_name
    if not vdir.is_dir():
        print(f"\n  [ERROR] Version '{version_name}' not found.")
        return False

    manifest_file = vdir / "version_manifest.json"
    if not manifest_file.exists():
        print(f"\n  [ERROR] Version '{version_name}' manifest missing — version is corrupted.")
        return False

    manifest = json.loads(manifest_file.read_text())

    print(f"\n{'=''*60}")
    print(f"  RESTORE FROM VERSION: {version_name}")
    print(f"{'=''*60}")
    print(f"  Created:   {manifest.get('created_at', '?')[:19]}")
    print(f"  Size:      {manifest.get('total_size_human', '?')}")
    print(f"  Git:       {manifest.get('git_commit', '?')[:16]}")
    print(f"  Dry run:   {dry_run}")
    print()

    if not dry_run and not confirm("  This will OVERWRITE current project files. Continue?"):
        print("  Aborted.")
        return False

    restored_size = 0
    restored_count = 0
    skipped_existing = 0
    errors = []

    for entry in manifest.get("entries", []):
        cat = entry.get("category", "unknown")
        src_rel = entry.get("source", "")
        for f_info in entry.get("files", []):
            rel_path = f_info["path"]
            src_file = vdir / rel_path
            dst_file = PROJECT_ROOT / rel_path

            if not src_file.exists():
                errors.append(f"  [MISSING IN BACKUP] {rel_path}")
                continue

            if dst_file.exists() and not dry_run:
                if not confirm(f"  Overwrite {rel_path} ({get_size_human(dst_file)})?"):
                    skipped_existing += 1
                    continue

            if dry_run:
                print(f"  [WOULD RESTORE] {rel_path} ({_fmt(f_info.get('size_bytes', 0))})")
                restored_size += f_info.get("size_bytes", 0)
                restored_count += 1
                continue

            try:
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                restored_size += f_info.get("size_bytes", 0)
                restored_count += 1
                if restored_count <= 20:
                    print(f"  [OK] {rel_path}")
            except Exception as e:
                errors.append(f"  [FAIL] {rel_path}: {e}")

    print(f"\n{'=''*60}")
    if dry_run:
        print(f"  DRY RUN COMPLETE — {restored_count} files would be restored ({_fmt(restored_size)})")
    else:
        print(f"  RESTORE COMPLETE")
        print(f"  Restored: {restored_count} files ({_fmt(restored_size)})")
        print(f"  Skipped:  {skipped_existing} files")
    if errors:
        print(f"  Errors:   {len(errors)}")
        for e in errors[:10]:
            print(e)
    print(f"{'=''*60}\n")
    return len(errors) == 0


def restore_from_backup(backup_id, dry_run=False):
    bdir = BACKUP_ROOT / backup_id
    if not bdir.is_dir():
        print(f"\n  [ERROR] Backup '{backup_id}' not found.")
        return False

    manifest_file = bdir / "backup_manifest.json"
    if not manifest_file.exists():
        print(f"\n  [ERROR] Backup '{backup_id}' manifest missing.")
        return False

    manifest = json.loads(manifest_file.read_text())

    print(f"\n{'=''*60}")
    print(f"  RESTORE FROM BACKUP: {backup_id}")
    print(f"{'=''*60}")
    print(f"  Size:    {manifest.get('total_size_human', '?')}")
    print(f"  Entries: {manifest.get('entry_count', '?')}")
    print(f"  Dry run: {dry_run}")
    print()

    if not dry_run and not confirm("  This will OVERWRITE current project files. Continue?"):
        print("  Aborted.")
        return False

    restored_size = 0
    restored_count = 0
    errors = []

    for entry in manifest.get("entries", []):
        src_rel = entry.get("source", "")
        src_path = bdir / src_rel
        dst_path = PROJECT_ROOT / src_rel

        if not src_path.exists():
            errors.append(f"  [MISSING IN BACKUP] {src_rel}")
            continue

        if dry_run:
            size_str = _fmt(entry.get("size_bytes", 0))
            print(f"  [WOULD RESTORE] {src_rel} ({size_str})")
            restored_size += entry.get("size_bytes", 0)
            restored_count += 1
            continue

        try:
            if src_path.is_file():
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_path, dst_path)
            else:
                if dst_path.exists():
                    shutil.rmtree(dst_path)
                shutil.copytree(src_path, dst_path)
            restored_size += entry.get("size_bytes", 0)
            restored_count += 1
            print(f"  [OK] {src_rel}")
        except Exception as e:
            errors.append(f"  [FAIL] {src_rel}: {e}")

    print(f"\n{'=''*60}")
    if dry_run:
        print(f"  DRY RUN COMPLETE — {restored_count} entries ({_fmt(restored_size)})")
    else:
        print(f"  RESTORE COMPLETE: {restored_count} entries ({_fmt(restored_size)})")
    if errors:
        print(f"  Errors: {len(errors)}")
        for e in errors[:10]:
            print(e)
    print(f"{'=''*60}\n")
    return len(errors) == 0


def auto_restore(dry_run=False):
    print(f"\n{'=''*60}")
    print("  AUTO RESTORE MODE")
    print(f"{'=''*60}")
    print("  Strategy: Latest version snapshot + latest backup for missing pieces\n")

    # Find latest version
    versions = sorted(VERSIONS_ROOT.iterdir()) if VERSIONS_ROOT.is_dir() else []
    latest_version = versions[-1].name if versions else None

    # Find latest backup
    backups = sorted(BACKUP_ROOT.iterdir()) if BACKUP_ROOT.is_dir() else []
    latest_backup = backups[-1].name if backups else None

    print(f"  Latest version: {latest_version or 'NONE'}")
    print(f"  Latest backup:  {latest_backup or 'NONE'}")

    if not latest_version and not latest_backup:
        print("\n  [ERROR] No versions or backups found to restore from.")
        print("  Run: python version_project.py")
        return False

    if not dry_run and not confirm("\n  Proceed with auto-restore?"):
        print("  Aborted.")
        return False

    success = True
    if latest_version:
        ok = restore_from_version(latest_version, dry_run=dry_run)
        if not ok:
            success = False
    if latest_backup:
        ok = restore_from_backup(latest_backup, dry_run=dry_run)
        if not ok:
            success = False

    if success:
        print(f"\n  {'=''*60}")
        print("  AUTO RESTORE COMPLETE")
        print(f"  {'=''*60}")
    return success


def check_project_integrity():
    print(f"\n{'=''*60}")
    print("  PROJECT INTEGRITY CHECK")
    print(f"{'=''*60}\n")

    checks = [
        ("exported_checkpoints", "model", True),
        ("backend/models/data/vector_db/vectors.faiss", "rag_index", True),
        ("backend/models/data/vector_db/texts.pkl", "rag_texts", True),
        ("backend/models/rag_pipeline.py", "rag_code", True),
        ("backend/models/skin_analyzer.py", "skin_model_code", True),
        ("backend/models/lab_analyzer.py", "lab_model_code", True),
        ("backend/models/respiratory_analyzer.py", "respiratory_model_code", True),
        ("medical_audio_classifier/src/model.py", "audio_model_code", True),
        ("respiratory_classifier/model.py", "resp_classifier_code", True),
        ("backend/app.py", "flask_app", True),
        ("start_server.py", "server_launcher", True),
        ("run_server.py", "server_runner", True),
        ("requirements.txt", "dependencies", True),
    ]

    all_ok = True
    warning_items = []
    missing_items = []

    for rel_path, label, critical in checks:
        full_path = PROJECT_ROOT / rel_path
        if full_path.exists():
            size = get_size_human(full_path)
            print(f"  [OK]   {label:<30} {size:>10}")
        else:
            if critical:
                print(f"  [FAIL] {label:<30} MISSING")
                missing_items.append(label)
                all_ok = False
            else:
                print(f"  [WARN] {label:<30} not found")
                warning_items.append(label)

    # Check RAG vector count
    faiss_path = PROJECT_ROOT / "backend/models/data/vector_db/vectors.faiss"
    if faiss_path.exists():
        try:
            import faiss
            index = faiss.read_index(str(faiss_path))
            print(f"  [OK]   rag_vectors_count               {index.ntotal:>10}")
        except Exception:
            pass

    # Check model files
    model_dir = PROJECT_ROOT / "exported_checkpoints"
    if model_dir.is_dir():
        for f in sorted(model_dir.iterdir()):
            if f.suffix in (".pth", ".pt", ".safetensors"):
                print(f"  [OK]   model:{f.name:<28} {get_size_human(f):>10}")

    # Check webm permissions
    webm_count = len(list((PROJECT_ROOT / "uploads").glob("*.webm"))) if (PROJECT_ROOT / "uploads").is_dir() else 0

    print(f"\n  Summary:")
    print(f"    Integrity: {'PASS' if all_ok else 'FAIL'}")
    if warning_items:
        print(f"    Warnings:  {len(warning_items)}")
    if missing_items:
        print(f"    Missing:   {len(missing_items)} (critical)")
    print(f"    Uploaded webm files: {webm_count}")
    print(f"\n  {'=''*60}\n")
    return all_ok


def list_backups():
    if not BACKUP_ROOT.is_dir():
        print("No backups found in BACKUPS/")
        return
    backups = sorted(BACKUP_ROOT.iterdir(), reverse=True)
    if not backups:
        print("No backups found.")
        return
    print(f"\n{'Backup ID':<24} {'Size':>12}  {'Quick?'}")
    print("-" * 50)
    for b in backups:
        if not b.is_dir():
            continue
        manifest = b / "backup_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            size = data.get("total_size_human", "?")
            quick = "yes" if data.get("quick") else "no"
        else:
            size = get_size_human(b)
            quick = "?"
        print(f"{b.name:<24} {size:>12}  {quick}")


def list_versions():
    if not VERSIONS_ROOT.is_dir():
        print("No versions found in VERSIONS/")
        return
    versions = sorted(VERSIONS_ROOT.iterdir())
    if not versions:
        print("No versions found.")
        return
    print(f"\n{'Version':<10} {'Date':<22} {'Size':>12}  {'Git':<10}")
    print("-" * 60)
    for v in versions:
        if not v.is_dir():
            continue
        manifest = v / "version_manifest.json"
        if manifest.exists():
            data = json.loads(manifest.read_text())
            date = data.get("created_at", "?")[:19].replace("T", " ")
            size = data.get("total_size_human", "?")
            git = data.get("git_commit", "?")[:8]
        else:
            date = "?"
            size = get_size_human(v)
            git = "?"
        print(f"{v.name:<10} {date:<22} {size:>12}  {git:<10}")


def interactive_restore():
    print(f"\n{'=''*60}")
    print("  MEDICAL AI ASSISTANT — RESTORE SYSTEM")
    print(f"{'=''*60}\n")
    print("  Available restore sources:")
    print("    1) Version snapshot  (VERSIONS/v*) — full project state")
    print("    2) Timestamp backup  (BACKUPS/*) — quick asset backup")
    print("    3) Auto restore      — latest version + backup")
    print("    4) Integrity check   — verify current project")
    print()

    choice = input("  Select option [1/2/3/4]: ").strip()

    if choice == "1":
        list_versions()
        v = input("\n  Enter version name (e.g. v3): ").strip()
        if v:
            dry = input("  Dry run only? [y/N]: ").strip().lower() in ("y", "yes")
            restore_from_version(v, dry_run=dry)
    elif choice == "2":
        list_backups()
        b = input("\n  Enter backup ID (e.g. 2026-04-30_16-00): ").strip()
        if b:
            dry = input("  Dry run only? [y/N]: ").strip().lower() in ("y", "yes")
            restore_from_backup(b, dry_run=dry)
    elif choice == "3":
        dry = input("  Dry run only? [y/N]: ").strip().lower() in ("y", "yes")
        auto_restore(dry_run=dry)
    elif choice == "4":
        check_project_integrity()
    else:
        print("  Invalid choice.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Medical AI Assistant — Restore System")
    parser.add_argument("--list-versions", action="store_true", help="List available versions")
    parser.add_argument("--list-backups", action="store_true", help="List available backups")
    parser.add_argument("--from-version", type=str, help="Restore from a specific version")
    parser.add_argument("--from-backup", type=str, help="Restore from a specific backup")
    parser.add_argument("--auto", action="store_true", help="Auto-restore from latest available")
    parser.add_argument("--dry-run", action="store_true", help="Preview without making changes")
    parser.add_argument("--check", action="store_true", help="Check current project integrity")
    args = parser.parse_args()

    if args.list_versions:
        list_versions()
    elif args.list_backups:
        list_backups()
    elif args.from_version:
        restore_from_version(args.from_version, dry_run=args.dry_run)
    elif args.from_backup:
        restore_from_backup(args.from_backup, dry_run=args.dry_run)
    elif args.auto:
        auto_restore(dry_run=args.dry_run)
    elif args.check:
        check_project_integrity()
    else:
        interactive_restore()
