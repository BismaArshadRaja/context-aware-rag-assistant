def search_chunks(question, chunks, sources, k=3):
    question_words = set(question.lower().split())

    scores = []
    for i, chunk in enumerate(chunks):
        chunk_words = set(chunk.lower().split())
        score = len(question_words & chunk_words)
        scores.append((score, i))

    scores.sort(reverse=True)
    top_k = scores[:k]

    results = []
    for score, idx in top_k:
        results.append({"text": chunks[idx], "source": sources[idx]})
    return results

def test_retrieval(chunks, sources):
    print("  Testing 3 sample queries:")
    test_questions = [
        "fee for BS Computer Science",
        "scholarship marks",
        "last date to apply"
    ]
    for q in test_questions:
        results = search_chunks(q, chunks, sources, k=3)
        print("\n  Q:", q)
        print("  ->", results[0]["text"][:150])


if __name__ == "__main__":
    from load_documents import load_documents
    from chunking import create_chunks
    print("Testing search...")
    docs = load_documents()
    chunks, sources = create_chunks(docs)
    test_retrieval(chunks, sources)
    print("\nDone!")
