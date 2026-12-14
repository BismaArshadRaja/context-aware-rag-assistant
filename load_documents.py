doc_files = [
    "documents/admission_guide.txt",
    "documents/scholarship_policy.txt",
    "documents/program_details.txt"
]

def load_documents():
    documents = []
    for filepath in doc_files:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        # remove empty lines
        lines = [line.strip() for line in content.split("\n") if line.strip()]
        content = "\n".join(lines)
        documents.append({"text": content, "source": filepath})
        print("  Loaded:", filepath, "->", len(content), "characters")
    print("  Total documents:", len(documents))
    return documents


if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents()
    print("Done!")
