import os

# Keep Hugging Face model downloads and cache on D:
os.environ["HF_HOME"] = r"D:\BlockTxm\hf_cache"

import argparse
import json
import sys
import urllib.request
import urllib.error
from datetime import timedelta
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(
    r"D:\Hanook\ZohoMeeting\processed_output\recording_001"
)

EMBEDDINGS_DIR = BASE_DIR / "embeddings"
METADATA_PATH = EMBEDDINGS_DIR / "embedding_metadata.json"
EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.npy"

OUTPUT_DIR = BASE_DIR / "search_results"
OUTPUT_PATH = OUTPUT_DIR / "latest_qa.json"

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "qwen2.5:3b"

DEFAULT_TOP_K = 5
OLLAMA_TIMEOUT = 600


# ============================================================
# TIMESTAMP FORMATTER
# ============================================================

def format_timestamp(seconds):
    seconds = max(0, float(seconds))
    return str(timedelta(seconds=seconds))[:-3]


# ============================================================
# LOAD EXISTING DATA
# ============================================================

def load_data():
    print("\nLoading transcript metadata...")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(METADATA_PATH)

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(EMBEDDINGS_PATH)

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    passages = metadata["passages"]
    embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)

    if len(passages) != embeddings.shape[0]:
        raise ValueError("Passage count and embedding count do not match.")

    if embeddings.shape[1] != metadata["dimensions"]:
        raise ValueError("Embedding dimensions do not match metadata.")

    model_name = metadata["model"]

    print("Passages:", len(passages))
    print("Embedding shape:", embeddings.shape)
    print("Embedding model:", model_name)

    return metadata, passages, embeddings, model_name


# ============================================================
# LOAD QUERY EMBEDDING MODEL
# ============================================================

def load_embedding_model(model_name):
    print("\nLoading embedding model:", model_name)

    model = SentenceTransformer(
        model_name,
        device="cpu"
    )

    print("Embedding model loaded.")
    return model


# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def retrieve_passages(question, model, passages, embeddings, top_k):
    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )[0].astype(np.float32)

    # Existing passage embeddings are normalized.
    similarities = embeddings @ query_embedding

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        passage = passages[int(index)]

        results.append({
            "passage_id": passage["passage_id"],
            "similarity": float(similarities[index]),
            "start": passage["start"],
            "end": passage["end"],
            "start_timestamp": format_timestamp(passage["start"]),
            "end_timestamp": format_timestamp(passage["end"]),
            "speaker_ids": passage.get("speaker_ids", []),
            "text": passage["text"],
            "turns": passage.get("turns", [])
        })

    return results


# ============================================================
# BUILD GROUNDED LLM CONTEXT
# ============================================================

def build_context(results):
    context_parts = []

    for item in results:
        passage_text = (
            f"\nPASSAGE: {item['passage_id']}\n"
            f"TIME: {item['start_timestamp']} - "
            f"{item['end_timestamp']}\n"
            f"SPEAKERS: {', '.join(item['speaker_ids'])}\n"
            f"TRANSCRIPT:\n{item['text']}\n"
        )

        context_parts.append(passage_text)

        # Include word-aligned turn information when available.
        for turn in item["turns"]:
            if not isinstance(turn, dict):
                continue

            speaker = turn.get("speaker_id", "UNKNOWN")
            start = turn.get("start")
            end = turn.get("end")
            text = turn.get("text", "")

            if text:
                context_parts.append(
                    f"  [{format_timestamp(start)} - "
                    f"{format_timestamp(end)}] "
                    f"{speaker}: {text}"
                )

    return "\n".join(context_parts)


# ============================================================
# QWEN ANSWER GENERATION
# ============================================================

def generate_answer(question, results):
    context = build_context(results)

    system_prompt = """
You are a meeting transcript question-answering assistant.

Answer questions using ONLY the supplied meeting transcript evidence.

Rules:
1. Do not invent facts or add unsupported information.
2. If the evidence does not contain the answer, clearly say so.
3. Include relevant timestamps in HH:MM:SS format.
4. Identify speakers only using IDs such as SPEAKER_04.
5. Never output personal names, email addresses, phone numbers,
   account identifiers, or user IDs.
6. Summarize the discussion clearly and naturally.
7. For questions about topics, organize the answer into topics.
8. For decisions or action items, distinguish explicit decisions
   from suggestions or discussions.
9. Do not claim that something was decided unless the transcript
   explicitly supports it.
10. Keep the answer focused on the question.
"""

    user_prompt = f"""
MEETING TRANSCRIPT EVIDENCE:

{context}

QUESTION:
{question}

Provide a grounded answer with timestamps and speaker IDs.
"""

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 500
        },
        "keep_alive": "10m"
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    print("\nGenerating answer using Qwen...")

    try:
        with urllib.request.urlopen(
            request,
            timeout=OLLAMA_TIMEOUT
        ) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

        return response_data["message"]["content"].strip()

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Ensure Ollama is running."
        ) from error


# ============================================================
# SAVE QUESTION, ANSWER AND EVIDENCE
# ============================================================

def save_results(question, answer, results):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "question": question,
        "answer": answer,
        "model": LLM_MODEL,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "retrieved_passages": [
            {
                "passage_id": item["passage_id"],
                "similarity": item["similarity"],
                "start_timestamp": item["start_timestamp"],
                "end_timestamp": item["end_timestamp"],
                "speaker_ids": item["speaker_ids"],
                "text": item["text"]
            }
            for item in results
        ]
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\nSaved results:", OUTPUT_PATH)


# ============================================================
# QUESTION ANSWERING
# ============================================================

def answer_question(question, model, passages, embeddings, top_k):
    if not question.strip():
        print("Please enter a valid question.")
        return

    print("\n" + "=" * 65)
    print("QUESTION:", question)
    print("=" * 65)

    results = retrieve_passages(
        question,
        model,
        passages,
        embeddings,
        top_k
    )

    print("\n===== RETRIEVED PASSAGES =====")

    for index, item in enumerate(results, start=1):
        print(
            f"\n{index}. {item['passage_id']} "
            f"(similarity: {item['similarity']:.4f})"
        )
        print(
            f"   Time: {item['start_timestamp']} - "
            f"{item['end_timestamp']}"
        )
        print("   Speakers:", ", ".join(item["speaker_ids"]))

    answer = generate_answer(question, results)

    print("\n" + "=" * 65)
    print("GENERATED ANSWER")
    print("=" * 65)
    print(answer)
    print("=" * 65)

    save_results(question, answer, results)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Meeting Transcript RAG Question Answering"
    )

    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Question to ask about the meeting"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of transcript passages to retrieve"
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    try:
        metadata, passages, embeddings, model_name = load_data()

        model = load_embedding_model(model_name)

        if args.query:
            answer_question(
                args.query,
                model,
                passages,
                embeddings,
                args.top_k
            )
        else:
            print("\nMeeting Transcript RAG System")
            print("Type 'exit' to quit.")

            while True:
                question = input("\nEnter your meeting question: ").strip()

                if question.lower() in ("exit", "quit"):
                    print("Exiting RAG system.")
                    break

                answer_question(
                    question,
                    model,
                    passages,
                    embeddings,
                    args.top_k
                )

    except Exception as error:
        print("\nERROR:", str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()
