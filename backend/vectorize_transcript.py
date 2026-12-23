import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

INPUT = Path(
    r"D:\Hanook\ZohoMeeting\processed_output\recording_001\transcripts\searchable_passages.json"
)

OUTPUT_DIR = Path(
    r"D:\Hanook\ZohoMeeting\processed_output\recording_001\embeddings"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 16


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Input not found: {INPUT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with INPUT.open("r", encoding="utf-8") as f:
        data = json.load(f)

    passages = data["passages"]

    if not passages:
        raise ValueError("No passages available.")

    texts = [p["text"].strip() for p in passages]

    if any(not text for text in texts):
        raise ValueError("Empty passage text detected.")

    print("===== VECTOR MODEL =====")
    print("Model:", MODEL_NAME)
    print("Device: CPU")
    print("Passages:", len(texts))

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    # Check token lengths before embedding to avoid silent truncation.
    token_lengths = []

    for text in texts:
        tokens = model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]

        token_lengths.append(len(tokens))

    max_tokens = model.max_seq_length

    print("Model maximum sequence length:", max_tokens)
    print("Longest passage tokens:", max(token_lengths))

    oversized = [
        (passages[i]["passage_id"], token_lengths[i])
        for i in range(len(passages))
        if token_lengths[i] > max_tokens
    ]

    if oversized:
        print("\nERROR: Some passages exceed the model token limit.")
        for passage_id, count in oversized:
            print(passage_id, "tokens:", count)

        raise ValueError(
            "Resolve oversized passages before generating embeddings."
        )

    print("\nGenerating normalized embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.shape != (len(passages), 384):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid numeric values in embeddings.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-4):
        raise ValueError("Embedding normalization check failed.")

    embedding_path = OUTPUT_DIR / "embeddings.npy"
    metadata_path = OUTPUT_DIR / "embedding_metadata.json"

    np.save(embedding_path, embeddings)

    metadata = {
        "recording_id": data.get("recording_id"),
        "model": MODEL_NAME,
        "dimensions": int(embeddings.shape[1]),
        "total_embeddings": int(embeddings.shape[0]),
        "normalized": True,
        "similarity_metric": "cosine",
        "max_sequence_length": max_tokens,
        "max_passage_tokens": max(token_lengths),
        "source_file": str(INPUT),
        "passages": passages,
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print("\n===== VECTORIZATION COMPLETED =====")
    print("Embedding shape:", embeddings.shape)
    print("Dimensions:", embeddings.shape[1])
    print("Normalized:", True)
    print("Embedding file:", embedding_path)
    print("Metadata file:", metadata_path)
    print("Embedding size (MB):", round(
        embedding_path.stat().st_size / (1024 * 1024), 3
    ))


if __name__ == "__main__":
    main()
