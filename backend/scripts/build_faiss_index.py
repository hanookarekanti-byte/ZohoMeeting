import json
import sys
import time
import numpy as np
import faiss

from pathlib import Path
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import RECORDING_DIR

# --------------------------------------------------
# PATHS
# --------------------------------------------------

SOURCE_JSON = RECORDING_DIR / "structured_dialogue.json"

OUTPUT_DIR = RECORDING_DIR / "embeddings"
MODEL_CACHE = OUTPUT_DIR / "model_cache"

INDEX_FILE = OUTPUT_DIR / "faiss.index"
METADATA_FILE = OUTPUT_DIR / "metadata.json"
VECTORS_FILE = OUTPUT_DIR / "embedding_vectors.npy"
CONFIG_FILE = OUTPUT_DIR / "embedding_config.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16

# --------------------------------------------------
# LOAD SOURCE
# --------------------------------------------------

print("=" * 70)
print("FAISS EMBEDDING PIPELINE")
print("=" * 70)

if not SOURCE_JSON.exists():
    raise FileNotFoundError(SOURCE_JSON)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE.mkdir(parents=True, exist_ok=True)

data = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
chunks = data.get("chunks", [])

if not chunks:
    raise ValueError("No chunks found in structured_dialogue.json")

records = []

for chunk in chunks:
    dialogue = chunk.get("dialogue", "").strip()

    if not dialogue:
        continue

    records.append({
        "chunk_id": chunk.get("chunk_id"),
        "start_seconds": chunk.get("start_seconds"),
        "end_seconds": chunk.get("end_seconds"),
        "start_time": chunk.get("start_time"),
        "end_time": chunk.get("end_time"),
        "speaker_ids": chunk.get("speaker_ids", []),
        "turn_count": chunk.get("turn_count", 0),
        "dialogue": dialogue
    })

if not records:
    raise ValueError("No non-empty dialogue chunks found")

texts = [record["dialogue"] for record in records]

print("Source:", SOURCE_JSON)
print("Recording duration:", data.get("duration_seconds"), "seconds")
print("Total source chunks:", len(chunks))
print("Chunks selected:", len(records))
print("Total dialogue characters:", sum(map(len, texts)))

# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

print("\nLoading embedding model:", MODEL_NAME)

start_time = time.time()

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu",
    cache_folder=str(MODEL_CACHE)
)

print("Model loaded in:", round(time.time() - start_time, 2), "seconds")

# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

print("\nGenerating embeddings...")

start_time = time.time()

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embeddings = np.asarray(embeddings, dtype=np.float32)

if embeddings.ndim != 2:
    raise ValueError("Unexpected embedding dimensions")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values")

print("Embedding shape:", embeddings.shape)
print("Embedding time:", round(time.time() - start_time, 2), "seconds")

# --------------------------------------------------
# BUILD FAISS INDEX
# --------------------------------------------------

print("\nBuilding FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# --------------------------------------------------
# SAVE OUTPUTS
# --------------------------------------------------

faiss.write_index(index, str(INDEX_FILE))
np.save(VECTORS_FILE, embeddings)

metadata = {
    "recording_id": data.get("recording_id", "recording_001"),
    "source_file": str(SOURCE_JSON),
    "model": MODEL_NAME,
    "vector_dimension": dimension,
    "total_vectors": len(records),
    "similarity_metric": "cosine_similarity",
    "records": [
        {"vector_id": i, **record}
        for i, record in enumerate(records)
    ]
}

METADATA_FILE.write_text(
    json.dumps(metadata, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

config = {
    "model": MODEL_NAME,
    "device": "cpu",
    "vector_dimension": dimension,
    "batch_size": BATCH_SIZE,
    "normalization": "L2",
    "similarity_metric": "cosine_similarity",
    "index_type": "FAISS IndexFlatIP",
    "total_vectors": len(records),
    "source": str(SOURCE_JSON),
    "output_directory": str(OUTPUT_DIR)
}

CONFIG_FILE.write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

loaded_index = faiss.read_index(str(INDEX_FILE))

if loaded_index.ntotal != len(records):
    raise RuntimeError("FAISS index validation failed")

if loaded_index.d != dimension:
    raise RuntimeError("FAISS dimension validation failed")

print("\n" + "=" * 70)
print("EMBEDDING PIPELINE COMPLETED")
print("=" * 70)

print("FAISS vectors:", loaded_index.ntotal)
print("Vector dimension:", loaded_index.d)
print("Index size:", INDEX_FILE.stat().st_size, "bytes")

print("\nGENERATED FILES:")
for path in [INDEX_FILE, METADATA_FILE, VECTORS_FILE, CONFIG_FILE]:
    print(path, "|", path.stat().st_size, "bytes")

print("\nFIRST CHUNK:", records[0]["start_time"], "-", records[0]["end_time"])
print("LAST CHUNK:", records[-1]["start_time"], "-", records[-1]["end_time"])

print("\nValidation: PASSED")
