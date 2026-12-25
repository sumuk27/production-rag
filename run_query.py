
from rag.pipeline import RAGPipeline


def main():
    pipeline = RAGPipeline()

    print("\nRAG QUESTION-ANSWERING TEST")
    print("=" * 50)

    question = input("\nEnter your question: ")

    print("\nSearching documents and generating answer...\n")

    response = pipeline.query(question, top_k=10)

    print("\n========== ANSWER ==========")
    print(response.answer)

    print("\n========== SOURCES ==========")
    for source in response.sources:
        print(source)

    print("\n========== CHUNKS USED ==========")
    for chunk in response.chunks_used:
        print(f"\nSimilarity: {chunk['similarity']:.4f}")
        print(f"Source: {chunk['metadata'].get('source')}")
        print(chunk["text"])


if __name__ == "__main__":
    main()
