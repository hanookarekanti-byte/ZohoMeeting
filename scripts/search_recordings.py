import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import RECORDING_DIR
EMBEDDINGS_DIR = RECORDING_DIR / "embeddings"

INDEX_FILE = EMBEDDINGS_DIR / "faiss.index"
METADATA_FILE = EMBEDDINGS_DIR / "metadata.json"
CONFIG_FILE = EMBEDDINGS_DIR / "embedding_config.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE = EMBEDDINGS_DIR / "model_cache"

DEFAULT_TOP_K = 5


# ---------------------------------------------------------
# LOAD AND VALIDATE INDEX
# ---------------------------------------------------------

def load_search_components():

    required_files = [INDEX_FILE, METADATA_FILE, CONFIG_FILE]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("=" * 75)
    print("SEMANTIC SEARCH - ZOHO MEETING RECORDINGS")
    print("=" * 75)

    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    if config["model"] != MODEL_NAME:
        raise ValueError("Embedding model does not match the index configuration.")

    if metadata["model"] != MODEL_NAME:
        raise ValueError("Metadata model does not match the expected model.")

    index = faiss.read_index(str(INDEX_FILE))

    records = metadata.get("records", [])

    if index.ntotal != len(records):
        raise ValueError(
            f"Index/metadata mismatch: {index.ntotal} vectors "
            f"but {len(records)} metadata records."
        )

    if index.d != config["vector_dimension"]:
        raise ValueError(
            f"Dimension mismatch: FAISS={index.d}, "
            f"config={config['vector_dimension']}."
        )

    records_by_id = {
        int(record["vector_id"]): record
        for record in records
    }

    if len(records_by_id) != index.ntotal:
        raise ValueError("Duplicate or missing vector IDs in metadata.")

    expected_ids = set(range(index.ntotal))

    if set(records_by_id.keys()) != expected_ids:
        raise ValueError("Metadata vector IDs do not match FAISS positions.")

    print(f"Recording: {metadata['recording_id']}")
    print(f"FAISS vectors: {index.ntotal}")
    print(f"Vector dimension: {index.d}")
    print(f"Embedding model: {MODEL_NAME}")
    print("Index and metadata validation: PASSED")

    print("\nLoading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        cache_folder=str(MODEL_CACHE)
    )

    print("Embedding model loaded successfully.")

    return model, index, records_by_id


# ---------------------------------------------------------
# SEMANTIC SEARCH
# ---------------------------------------------------------

def search_recordings(query, model, index, records_by_id, top_k=5):

    if not query.strip():
        print("Please enter a search question.")
        return

    top_k = max(1, min(top_k, index.ntotal))

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    query_vector = np.asarray(query_vector, dtype=np.float32)

    scores, vector_ids = index.search(query_vector, top_k)

    print("\n" + "=" * 75)
    print("SEARCH QUESTION")
    print("=" * 75)
    print(query)

    print("\n" + "=" * 75)
    print(f"TOP {top_k} MATCHING RESULTS")
    print("=" * 75)

    found_results = 0

    for rank, (score, vector_id) in enumerate(
        zip(scores[0], vector_ids[0]), start=1
    ):

        vector_id = int(vector_id)

        if vector_id < 0:
            continue

        record = records_by_id.get(vector_id)

        if record is None:
            continue

        found_results += 1

        speakers = record.get("speaker_ids", [])
        speaker_text = ", ".join(speakers) if speakers else "Unknown"

        print(f"\nRESULT #{rank}")
        print("-" * 75)
        print(f"Similarity score : {float(score):.4f}")
        print(f"Chunk ID         : {record.get('chunk_id', 'N/A')}")
        print(
            f"Timestamp        : "
            f"{record.get('start_time', 'N/A')} - "
            f"{record.get('end_time', 'N/A')}"
        )
        print(f"Speakers         : {speaker_text}")
        print(f"Number of turns  : {record.get('turn_count', 'N/A')}")

        print("\nDIALOGUE:")
        print(record.get("dialogue", "No dialogue available."))

    if found_results == 0:
        print("No matching results found.")

    print("\n" + "=" * 75)
    print("SEARCH COMPLETED")
    print("=" * 75)

    print(
        "\nNote: Similarity scores indicate relative semantic similarity. "
        "They are not confidence percentages or proof that a result answers "
        "the question."
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Search timestamped Zoho meeting dialogue using FAISS."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of matching chunks to return (default: 5)."
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    model, index, records_by_id = load_search_components()

    print("\nEnter a question about the meeting.")
    print("Type 'exit' to stop.")

    while True:

        print("\n" + "-" * 75)
        query = input("Your question: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Search session ended.")
            break

        if not query:
            continue

        search_recordings(
            query=query,
            model=model,
            index=index,
            records_by_id=records_by_id,
            top_k=args.top_k
        )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("\nSearch interrupted by user.")

    except Exception as error:
        print("\nERROR:", str(error))
        raise
