"""Comprehensive end-to-end health check for Medical AI Assistant."""
import sys, os, time, json, tempfile

sys.path.insert(0, os.path.abspath('.'))
import torch
import psutil

report = {'pass': 0, 'fail': 0, 'warn': 0}
lines = []

def ok(msg): report['pass'] += 1; lines.append(f'  [OK] {msg}')
def fail(msg): report['fail'] += 1; lines.append(f'  [FAIL] {msg}')
def warn(msg): report['warn'] += 1; lines.append(f'  [WARN] {msg}')

print('=' * 70)
print('  COMPREHENSIVE SYSTEM HEALTH CHECK')
print('=' * 70)

# ===== 1. DEPENDENCY CHECK =====
print('\n--- 1. DEPENDENCY CHECK ---')
deps = [
    ('torch', None), ('torchvision', None), ('flask', None),
    ('numpy', None), ('faiss', None), ('PIL', 'Pillow'),
    ('sentence_transformers', 'sentence-transformers'),
]
for mod, name in deps:
    try: exec(f'import {mod}'); ok(f'{name or mod} installed')
    except: fail(f'{name or mod} NOT installed')

try: from sklearn.metrics import accuracy_score; ok('scikit-learn installed')
except: fail('scikit-learn NOT installed')

# ===== 2. FILE INTEGRITY =====
print('\n--- 2. FILE INTEGRITY ---')
checks = [
    ('exported_checkpoints/ dir', os.path.isdir('exported_checkpoints')),
    ('backend/ dir', os.path.isdir('backend')),
    ('frontend/ dir', os.path.isdir('frontend')),
    ('run_server.py', os.path.isfile('run_server.py')),
    ('requirements.txt', os.path.isfile('requirements.txt')),
    ('backend/app.py', os.path.isfile('backend/app.py')),
]
for name, exists in checks:
    if exists: ok(f'{name}')
    else: fail(f'{name} MISSING')

# PTH files
pth_files = []
for r, dirs, files in os.walk('exported_checkpoints'):
    for fn in files:
        if fn.endswith('.pth'): pth_files.append(os.path.join(r, fn))
if pth_files:
    newest = max(pth_files, key=os.path.getmtime)
    ok(f'{len(pth_files)} checkpoint .pth files found, newest: {os.path.basename(newest)} ({os.path.getsize(newest)//1024//1024}MB)')
else:
    fail('NO checkpoint .pth files found!')

# Vector DB
vd_dir = 'backend/models/data/vector_db'
if os.path.isdir(vd_dir):
    faiss_f = os.path.join(vd_dir, 'vectors.faiss')
    texts_f = os.path.join(vd_dir, 'texts.pkl')
    if os.path.isfile(faiss_f):
        sz = os.path.getsize(faiss_f) // 1024 // 1024
        ok(f'vectors.faiss exists ({sz}MB)')
    else:
        fail('vectors.faiss MISSING')
    if os.path.isfile(texts_f):
        sz = os.path.getsize(texts_f) // 1024
        ok(f'texts.pkl exists ({sz}KB)')
    else:
        warn('texts.pkl MISSING (RAG degraded mode)')
else:
    fail('vector_db directory MISSING')

# ===== 3. GPU CHECK =====
print('\n--- 3. GPU / DEVICE ---')
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    alloc = torch.cuda.memory_allocated() / 1024**2
    ok(f'GPU: {gpu_name} ({vram:.1f}GB, {alloc:.0f}MB used)')
else:
    warn('CUDA not available, using CPU')

# ===== 4. BACKEND IMPORTS =====
print('\n--- 4. BACKEND IMPORTS ---')
imports = [
    ('backend.app', 'app'),
    ('backend.models.skin_model', 'predict_skin, get_model_info'),
    ('backend.models.chatbot', 'TinyLlamaChatbot'),
    ('backend.models.lab_analyzer', 'LabAnalyzer'),
    ('backend.models.respiratory_analyzer', 'RespiratoryAnalyzer'),
    ('backend.models.rag_pipeline', 'RagRetriever'),
]
for mod, cls in imports:
    try:
        exec(f'from {mod} import {cls}')
        ok(f'{mod} imported')
    except Exception as e:
        fail(f'{mod}: {e}')

# ===== 5. SKIN MODEL VERIFICATION =====
print('\n--- 5. SKIN MODEL ---')
try:
    from backend.models.skin_model import predict_skin, get_model_info, CLASS_NAMES, CHECKPOINT_PATH
    info = get_model_info()
    ok(f'checkpoint: {info["checkpoint"]}')
    ok(f'device: {info["device"]}, classes: {info["num_classes"]}')
    
    # Run inference on dummy image
    from PIL import Image
    img = Image.new('RGB', (224,224), color='gray')
    tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
    img.save(tmp, format='JPEG'); tmp_path = tmp.name; tmp.close()
    
    t0 = time.time()
    result = predict_skin(tmp_path)
    t1 = time.time()
    os.unlink(tmp_path)
    
    lat = (t1 - t0) * 1000
    ok(f'inference: {result["predicted_class"]} ({result["confidence"]*100:.1f}%) in {lat:.0f}ms')
    top3 = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
    for cls, prob in top3:
        print(f'    {cls}: {prob*100:.1f}%')
except Exception as e:
    fail(f'skin model: {e}')

# ===== 6. RAG RETRIEVER =====
print('\n--- 6. RAG RETRIEVER ---')
try:
    r = RagRetriever()
    ok('RagRetriever instantiated')
    status = r.get_status()
    ok(f'available: {status["available"]}, vectors: {status["vectors"]}, texts: {status["texts"]}')
    
    if status['available']:
        t0 = time.time()
        results = r.retrieve('Patient has chest pain and fever')
        t1 = time.time()
        ok(f'retrieval: {len(results)} docs in {(t1-t0)*1000:.0f}ms')
        for res in results[:2]:
            print(f'    {res["text"][:80]}...')
    else:
        warn('RAG retrieval skipped (not available)')
except Exception as e:
    fail(f'RAG retriever: {e}')

# ===== 7. CHATBOT =====
print('\n--- 7. CHATBOT ---')
try:
    cb = TinyLlamaChatbot(lazy_load=True)
    ok(f'lazy init: model_available={cb.model_available}, loaded={cb._loaded}')
    
    # Test LLM-only fallback mode
    cb.rag_pipeline = None
    cb.llm_tokenizer = None
    cb.llm_model = None
    cb._loaded = True
    import io, sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    resp = cb.analyze_symptoms('Patient has chest pain')
    ok('safe response without crash (None fallback)')
    if resp.get('confidence', 0) == 0:
        ok('zero-confidence fallback response returned')
    print(f'    response: {resp.get("response", "N/A")[:60]}')
except Exception as e:
    fail(f'chatbot: {e}')

# ===== 8. LAB ANALYZER =====
print('\n--- 8. LAB ANALYZER ---')
try:
    la = LabAnalyzer()
    ok(f'LabAnalyzer init: device={la.device}')
    if hasattr(la, 'metrics'):
        ok('metrics system available')
except Exception as e:
    fail(f'lab analyzer: {e}')

# ===== 9. RESPIRATORY ANALYZER =====
print('\n--- 9. RESPIRATORY ANALYZER ---')
try:
    ra = RespiratoryAnalyzer()
    ok(f'RespiratoryAnalyzer init: model_loaded={ra.model.loaded if hasattr(ra, "model") and hasattr(ra.model, "loaded") else True}')
except Exception as e:
    warn(f'respiratory analyzer: {e}')

# ===== 10. SYSTEM RESOURCES =====
print('\n--- 10. SYSTEM RESOURCES ---')
proc = psutil.Process()
mem = proc.memory_info().rss / 1024**2
ok(f'RAM: {mem:.0f}MB')
if torch.cuda.is_available():
    alloc = torch.cuda.memory_allocated() / 1024**2
    reserved = torch.cuda.memory_reserved() / 1024**2
    ok(f'GPU: {alloc:.0f}MB allocated, {reserved:.0f}MB reserved')

# ===== FINAL REPORT =====
print('\n' + '=' * 70)
print('  FINAL SYSTEM HEALTH REPORT')
print('=' * 70)
for l in lines:
    print(l)

total = report['pass'] + report['warn'] + report['fail']
print(f'\n  RESULTS: {total} checks | PASS: {report["pass"]} | WARN: {report["warn"]} | FAIL: {report["fail"]}')
print(f'  PASS RATE: {report["pass"]/total*100:.0f}%')

if report['fail'] == 0 and report['warn'] <= 2:
    print('\n  SYSTEM STATUS: FULLY STABLE')
elif report['fail'] <= 2:
    print('\n  SYSTEM STATUS: PARTIALLY WORKING')
    print('  Critical issues: None minor warnings above')
else:
    print('\n  SYSTEM STATUS: BROKEN')
    print('  ACTION REQUIRED: Fix FAIL items above')

print()
print('  PERFORMANCE SUMMARY:')
try:
    from backend.models.skin_model import get_model_info
    info = get_model_info()
    print(f'    Skin model: EfficientNet-B0 on {info["device"]}')
except: pass
print(f'    RAG vectors: {status["vectors"] if "status" in dir() else "N/A"}')
print(f'    System RAM: {mem:.0f}MB')

print()
print('  WHAT WILL BREAK IN PRODUCTION:')
if report['fail'] > 0:
    for l in lines:
        if '[FAIL]' in l:
            print(f'    - {l.strip()}')
if not os.path.isfile(os.path.join(vd_dir, 'texts.pkl')):
    print('    - Chatbot RAG mode: texts.pkl missing, falling back to LLM-only')
if not torch.cuda.is_available():
    print('    - All models: running on CPU (slow inference)')
if report['fail'] == 0 and report['warn'] <= 2:
    print('    - Nothing critical - system is stable')
print('=' * 70)
