"""
Unified entry point for Medical AI Assistant Platform.
Run from project root: python run_server.py

Starts with:
  - EfficientNet-B0 skin model
  - RAG retriever (degraded if texts.pkl missing)
  - Lab analyzer
  - Respiratory analyzer
  - Chatbot (lazy-loaded in background)
"""
import sys
import os
import logging

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# STARTUP VALIDATION
# ============================================================

results = []

def check(component, status, detail=""):
    ok = "\u2713" if "OK" in status or "ready" in status.lower() else "!"
    prefix = f"[{ok}]" if "FAIL" not in status else "[x]"
    
    if "DEGRADED" in status:
        results.append((component, "DEGRADED", detail))
        logger.warning(f"[WARN] {component}: {status} - {detail}")
    elif "OK" in status or "ready" in status.lower():
        results.append((component, "OK", detail))
        logger.info(f"[OK] {component}: {status} - {detail}")
    elif "FAIL" in status:
        results.append((component, "FAIL", detail))
        logger.error(f"[FAIL] {component}: {status} - {detail}")
    else:
        results.append((component, status, detail))
        logger.info(f"[{status}] {component}: {detail}")

print()
print("=" * 60)
print("  SYSTEM STARTUP - HEALTH CHECK")
print("=" * 60)

# 1. GPU status
import torch
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    check("GPU", "OK", f"{gpu_name} ({vram:.1f}GB VRAM)")
else:
    check("GPU", "CPU FALLBACK", "CUDA not available, using CPU")

# 2. Backend imports
try:
    from backend.app import app
    check("Backend", "OK", "Flask app imported")
except Exception as e:
    check("Backend", "FAIL", str(e))
    logger.error("Critical failure: cannot import app. Exiting.")
    sys.exit(1)

# 3. Skin model (EfficientNet-B0)
try:
    from backend.models.skin_model import get_model_info
    info = get_model_info()
    check("Skin Model", "OK", f"EfficientNet-B0 ({info['num_classes']} classes, {info['device']})")
except Exception as e:
    check("Skin Model", "DEGRADED", f"EfficientNet-B0 failed to load: {e}")

# 4. RAG retriever (check only - actual init happens in backend/app.py)
try:
    from backend.models.rag_pipeline import RagRetriever
    # Check that FAISS exists without loading the embedding model
    import os as _os
    faiss_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'backend', 'models', 'data', 'vector_db', 'vectors.faiss')
    texts_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'backend', 'models', 'data', 'vector_db', 'texts.pkl')
    if _os.path.isfile(faiss_path) and _os.path.isfile(texts_path):
        check("RAG System", "OK", "FAISS + texts.pkl found (loaded on first query)")
    elif _os.path.isfile(faiss_path):
        check("RAG System", "DEGRADED", "FAISS found but texts.pkl missing - LLM fallback")
    else:
        check("RAG System", "DEGRADED", "Vector DB not found - LLM fallback mode")
except Exception as e:
    check("RAG System", "DEGRADED", f"RAG unavailable: {e}")

# 5. Chatbot
try:
    from backend.models.chatbot import TinyLlamaChatbot
    check("Chatbot", "ready", "Lazy load mode enabled (LLM fallback active)")
except Exception as e:
    check("Chatbot", "DEGRADED", f"Chatbot unavailable: {e}")

# 6. Lab analyzer
try:
    from backend.models.lab_analyzer import LabAnalyzer
    check("Lab Analyzer", "OK", "MLPSegmenter (classification + feature importance)")
except Exception as e:
    check("Lab Analyzer", "DEGRADED", str(e))

# 7. Respiratory analyzer
try:
    from backend.models.respiratory_analyzer import RespiratoryAnalyzer
    check("Respiratory Model", "OK", "MedicalAudioClassifier (binary)")
except Exception as e:
    check("Respiratory Model", "DEGRADED", str(e))

# ============================================================
# STARTUP REPORT
# ============================================================
print()
print("=" * 60)
print("  SYSTEM STARTUP COMPLETE")
print("=" * 60)

has_fail = False
has_degraded = False
for component, status, detail in results:
    mark = "+" if status == "OK" else ("~" if status == "DEGRADED" else "x")
    if status == "FAIL": has_fail = True; mark = "x"
    if status == "DEGRADED": has_degraded = True; mark = "~"
    print(f"  [{mark}] {component}: {status}")
if has_fail:
    print("  [x] Some components FAILED - check logs above")
elif has_degraded:
    print("  [~] Some components in DEGRADED mode")
else:
    print("  [+] All systems operational")

print(f"  Server: RUNNING ON PORT 5000")
print("=" * 60)

# ============================================================
# START SERVER
# ============================================================
if __name__ == '__main__':
    from backend.app import app
    app.run(debug=False, host='0.0.0.0', port=5000)
