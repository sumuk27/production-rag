
from rag.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()

    print("\nStarting document indexing...\n")

    result = pipeline.index()

    print("\n========== INDEXING RESULTS ==========")
    print(f"Files found:   {result.files_found}")
    print(f"Files indexed: {result.files_indexed}")
    print(f"Files skipped: {result.files_skipped}")
    print(f"Chunks stored: {result.chunks_stored}")

    if result.errors:
        print("\nErrors:")
        for error in result.errors:
            print(f"- {error}")

    print("\n========== DATABASE STATUS ==========")
    print(pipeline.status())


if __name__ == "__main__":
    main()
