
"""One-shot entry point for indexing Zoho meeting recordings."""

from auto_main import process_pending_recordings


# Set this to a positive number or "all" to process every unindexed recording.
PROCESS_LIMIT: int | str = 8


def main() -> int:
    try:
        results = process_pending_recordings(PROCESS_LIMIT)
        succeeded = sum(result["status"] == "processed" for result in results)
        failed = sum(result["status"] == "failed" for result in results)
        print(f"[DONE] Processed {succeeded} recording(s); {failed} failed.")
        return 1 if failed else 0
    except KeyboardInterrupt:
        print("\n[STOPPED] Processing was interrupted.")
        return 130
    except Exception as error:
        print(f"[ERROR] {type(error).__name__}: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
