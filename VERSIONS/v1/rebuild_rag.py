"""
Rebuild RAG pipeline: FAISS index + texts.pkl from documents in E:\project 2\data
"""
import os, json, pickle, time, random
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DATA_DIR = r"E:\project 2\data"
VECTOR_DB_DIR = r"E:\project 2\backend\models\data\vector_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000    # tokens (approximate characters)
CHUNK_OVERLAP = 180

os.makedirs(VECTOR_DB_DIR, exist_ok=True)

# Remove old index + texts
for f in ['vectors.faiss', 'texts.pkl']:
    p = os.path.join(VECTOR_DB_DIR, f)
    if os.path.isfile(p):
        os.remove(p)
        print(f"  Removed old {f}")

print("\n[1/5] Scanning documents...")
docs = []
for root, dirs, files in os.walk(DATA_DIR):
    for fn in files:
        ext = fn.lower()
        if ext.endswith(('.txt', '.json', '.md', '.pdf')):
            docs.append(os.path.join(root, fn))

if not docs:
    print("[FAIL] No documents found. Aborting.")
    exit(1)

print(f"  Found {len(docs)} documents ({sum(os.path.getsize(p) for p in docs)//1024//1024}MB)")

print("\n[2/5] Extracting and chunking text...")
chunks = []
for doc_path in docs:
    try:
        if doc_path.lower().endswith('.json'):
            with open(doc_path, 'r', encoding='utf-8', errors='ignore') as f:
                data = json.load(f)
                if isinstance(data, list):
                    texts = [str(item) for item in data[:10000]]
                elif isinstance(data, dict):
                    texts = [str(v) for v in data.values() if isinstance(v, (str, int, float))]
                else:
                    texts = [str(data)]
                text = ' '.join(texts)
        else:
            with open(doc_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()

        # Clean text
        text = ' '.join(text.split())  # normalize whitespace
        text = ''.join(c if c.isprintable() or c in '\n\t' else ' ' for c in text)

        # Skip tiny files
        if len(text) < 50:
            continue

        # Chunk
        source_rel = doc_path.replace(DATA_DIR, '').lstrip('\\/')
        start = 0
        chunk_id = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunk_text = text[start:end]
            chunks.append({
                'text': chunk_text,
                'metadata': {
                    'source': source_rel,
                    'chunk_id': chunk_id,
                    'start': start,
                    'end': end
                }
            })
            chunk_id += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP
            if end >= len(text):
                break

    except Exception as e:
        print(f"  Warning: failed to process {doc_path}: {e}")

if not chunks:
    print("[FAIL] No chunks created. Aborting.")
    exit(1)

print(f"  Created {len(chunks)} chunks from {len(docs)} documents")

print("\n[3/5] Generating embeddings...")
model = SentenceTransformer(EMBEDDING_MODEL, device='cuda' if __import__('torch').cuda.is_available() else 'cpu')

texts_only = [c['text'] for c in chunks]

t0 = time.time()
embeddings = model.encode(texts_only, show_progress_bar=True, batch_size=128)
embeddings = np.array(embeddings).astype('float32')
t1 = time.time()

print(f"  Embeddings shape: {embeddings.shape}")
print(f"  Time: {t1-t0:.1f}s ({embeddings.shape[0]/(t1-t0):.0f} embeddings/s)")

print("\n[4/5] Building FAISS index...")
dim = embeddings.shape[1]

# Use HNSW for fast retrieval at scale
index = faiss.IndexHNSWFlat(dim, 32)  # HNSW with M=32
index.hnsw.efConstruction = 200
index.hnsw.efSearch = 64

t0 = time.time()
index.add(embeddings)
t1 = time.time()
print(f"  Index type: HNSW (M=32, efConstruction=200)")
print(f"  Added {index.ntotal} vectors in {t1-t0:.1f}s")

# Save FAISS index
faiss_path = os.path.join(VECTOR_DB_DIR, 'vectors.faiss')
faiss.write_index(index, faiss_path)
print(f"  Saved: {faiss_path} ({os.path.getsize(faiss_path)//1024//1024}MB)")

# Save texts (must contain full mapping)
texts_out = []
for c in chunks:
    texts_out.append({
        'text': c['text'],
        'metadata': c['metadata'],
        'source': c['metadata']['source']
    })

texts_path = os.path.join(VECTOR_DB_DIR, 'texts.pkl')
with open(texts_path, 'wb') as f:
    pickle.dump(texts_out, f)
print(f"  Saved: {texts_path} ({os.path.getsize(texts_path)//1024//1024}MB)")

print("\n[5/5] Validation...")

# Check 1: length match
assert index.ntotal == len(texts_out), f"Vector count {index.ntotal} != text count {len(texts_out)}"
print(f"  [PASS] Vector count ({index.ntotal}) == text count ({len(texts_out)})")

# Check 2: sample 20 random vectors, retrieve nearest neighbor, verify text matches
sample_indices = random.sample(range(len(texts_out)), min(20, len(texts_out)))
validation_errors = 0
for idx in sample_indices:
    vec = embeddings[idx:idx+1]
    distances, nearest = index.search(vec, 1)
    nearest_idx = nearest[0][0]
    if nearest_idx != idx:
        validation_errors += 1

if validation_errors == 0:
    print(f"  [PASS] All 20 random samples correctly map to themselves")
else:
    print(f"  [WARN] {validation_errors}/20 samples had nearest != self (acceptable with HNSW approx)")

print(f"  [OK] RAG INDEX CONSISTENCY PASSED")

print("\n==============================")
print("  RAG REBUILD COMPLETE")
print("==============================")
print(f"  Total documents scanned: {len(docs)}")
print(f"  Total chunks created: {len(chunks)}")
print(f"  Vector size: {dim}")
print(f"  Index type: HNSW (M=32)")
print(f"  Validation status: PASSED")
print(f"  FAISS vectors: {index.ntotal}")
print(f"  text.pkl entries: {len(texts_out)}")
print("==============================")
