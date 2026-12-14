CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def create_chunks(documents):
    all_chunks = []
    all_sources = []
    for doc in documents:
        chunks = split_text(doc["text"])
        for chunk in chunks:
            all_chunks.append(chunk)
            all_sources.append(doc["source"])

    print("  Chunk size:", CHUNK_SIZE)
    print("  Chunk overlap:", CHUNK_OVERLAP)
    print("  Total chunks created:", len(all_chunks))
    print("\n  Sample chunk:")
    print("  " + all_chunks[0][:200])
    return all_chunks, all_sources


if __name__ == "__main__":
    from load_documents import load_documents
    print("Creating chunks...")
    docs = load_documents()
    chunks, sources = create_chunks(docs)
    print("Done!")
