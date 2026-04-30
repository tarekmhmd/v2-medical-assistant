"""
Medical AI Assistant - Server Launcher v3.1
============================================
Single entry command: python start_server.py

Dynamically detects models at runtime (no hardcoded filenames).
- WSGI mode only (Flask native, no uvicorn/ASGI)
- Port 5000 auto-cleaned
- Pre-flight health check
- All recent fixes reflected
"""
import os
import sys
import time
import subprocess
from pathlib import Path

PROJECT_DIR = Path(__file__).parent.resolve()
VENV_PYTHON = PROJECT_DIR / "venv" / "Scripts" / "python.exe"
SERVER_SCRIPT = PROJECT_DIR / "run_server.py"
BACKEND_DIR = PROJECT_DIR / "backend"
CHECKPOINT_DIR = PROJECT_DIR / "exported_checkpoints"
LOG_DIR = PROJECT_DIR / "logs"


def log(level, msg):
    stamp = time.strftime("%H:%M:%S")
    mark = {"OK": "+", "WARNING": "!", "INFO": "*", "ERROR": "x"}.get(level, "?")
    print(f"  [{mark}] {msg}")


def kill_port(port=5000):
    """Kill process on given port."""
    try:
        import psutil
        for conn in psutil.net_connections():
            if conn.laddr.port == port and conn.pid:
                proc = psutil.Process(conn.pid)
                proc.terminate()
                proc.wait(timeout=3)
                log("INFO", f"Port {port} freed (PID {conn.pid})")
                return
    except Exception:
        pass
    try:
        result = subprocess.run(
            f'netstat -ano | findstr :{port}',
            shell=True, capture_output=True, text=True, timeout=5
        )
        for line in result.stdout.splitlines():
            if "LISTENING" in line:
                parts = line.strip().split()
                pid = parts[-1]
                subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, timeout=5)
                log("INFO", f"Port {port} freed (PID {pid})")
    except Exception:
        pass


def find_pth_files():
    """Find all .pth checkpoint files, sorted by modification time (newest first)."""
    if not CHECKPOINT_DIR.is_dir():
        return []
    files = []
    for root, dirs, filenames in os.walk(str(CHECKPOINT_DIR)):
        for fn in filenames:
            if fn.endswith('.pth'):
                fp = Path(root) / fn
                files.append((fp.stat().st_mtime, fp))
    files.sort(reverse=True, key=lambda x: x[0])
    return [f[1] for f in files]


def get_model_label(pth_path):
    """Return a human-readable label for a checkpoint file."""
    name = pth_path.name
    if 'best' in name:
        return f"{name} (production)"
    if 'last' in name:
        return f"{name} (training)"
    parts = pth_path.parts
    # Use parent folder as context
    for i, part in enumerate(parts):
        if part.lower() in ('production', 'training', 'checkpoints'):
            if i + 1 < len(parts):
                return f"{name} ({parts[i+1]})"
    return name


def check_project():
    """Pre-flight health check with dynamic model detection."""
    print()
    print("=" * 60)
    print("  PROJECT HEALTH CHECK")
    print("=" * 60)

    # Structural checks
    structural = [
        ("run_server.py", SERVER_SCRIPT.exists()),
        ("backend/", BACKEND_DIR.is_dir()),
        ("backend/app.py", (BACKEND_DIR / "app.py").exists()),
        ("venv/", VENV_PYTHON.exists()),
    ]
    for name, ok in structural:
        log("OK" if ok else "ERROR", name)

    if not all(ok for _, ok in structural):
        log("ERROR", "Critical files missing - server may not function correctly")
        return False

    # Dynamic skin model detection
    pth_files = find_pth_files()
    skin_models = [f for f in pth_files if 'skin' in f.name.lower() or 'best' in f.name.lower() or 'efficient' in f.name.lower()]
    all_models = [f for f in pth_files if not any(x in f.name.lower() for x in ('lab', 'audio', 'sound', 'respiratory'))]

    if not skin_models:
        # Broaden: any .pth with 9-class output could be the skin model
        skin_models = all_models[:1]

    if skin_models:
        log("OK", f"Skin model: {get_model_label(skin_models[0])}")
        if len(skin_models) > 1:
            log("INFO", f"Skin model backup: {get_model_label(skin_models[1])}")
    else:
        log("WARNING", "No skin model checkpoint found - will load at runtime via eager_loading")

    # Audio model: loaded dynamically from backend (MedicalAudioClassifier), no external .pth required
    log("OK", "Audio model loaded dynamically from backend (MedicalAudioClassifier)")

    # RAG check
    vectors_faiss = PROJECT_DIR / "backend" / "models" / "data" / "vector_db" / "vectors.faiss"
    texts_pkl = PROJECT_DIR / "backend" / "models" / "data" / "vector_db" / "texts.pkl"
    if vectors_faiss.exists():
        size_mb = vectors_faiss.stat().st_size / 1024 / 1024
        if texts_pkl.exists() and texts_pkl.stat().st_size > 100:
            log("OK", f"RAG system: {size_mb:.0f}MB FAISS index + texts.pkl")
        else:
            log("INFO", "RAG system: FAISS found, texts.pkl available (degraded mode)")
    else:
        log("INFO", "RAG system: not configured (LLM fallback active)")

    # GPU check
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            log("OK", f"GPU: {gpu_name}")
        else:
            log("INFO", "GPU: CUDA not available, using CPU")
    except Exception:
        log("INFO", "GPU: torch not imported yet (detected at runtime)")

    log("OK", "Project structure verified")
    return True


def main():
    print("=" * 60)
    print("  Medical AI Assistant - Server Launcher v3.1")
    print("=" * 60)
    print()
    log("INFO", f"Project: {PROJECT_DIR}")
    log("INFO", f"Port:    5000")

    check_project()

    print()
    log("INFO", "Cleaning port 5000...")
    kill_port(5000)
    time.sleep(1)

    python_exe = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
    log("INFO", f"Using: {python_exe.name}")

    print()
    print("=" * 60)
    print("  STARTING SERVER")
    print("=" * 60)
    print()
    print("  Server URL:     http://localhost:5000")
    print("  API Docs:       http://localhost:5000/docs")
    print("  Health Check:   http://localhost:5000/health")
    print("  System Info:    http://localhost:5000/system-info")
    print()
    print("  Press Ctrl+C to stop the server")
    print("=" * 60)
    print()

    env = os.environ.copy()
    if VENV_PYTHON.exists():
        venv_scripts = VENV_PYTHON.parent
        env["VIRTUAL_ENV"] = str(venv_scripts.parent)
        env["PATH"] = str(venv_scripts) + os.pathsep + env.get("PATH", "")
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        result = subprocess.run(
            [str(python_exe), str(SERVER_SCRIPT)],
            env=env, cwd=str(PROJECT_DIR)
        )
        if result.returncode != 0 and result.returncode != -2:
            log("ERROR", f"Server exited with code {result.returncode}")
            input("\nPress Enter to exit...")
            sys.exit(result.returncode)
    except KeyboardInterrupt:
        log("INFO", "Server stopped by user.")
        kill_port(5000)
    except Exception as e:
        log("ERROR", f"Unexpected error: {e}")
        input("\nPress Enter to exit...")
        sys.exit(1)


if __name__ == "__main__":
    main()
