import os
from groq import Groq
from search import search_chunks
from langsmith import traceable

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

@traceable(name="get_answer", run_type="chain")
def get_answer(question, chunks, sources, k=3, improved=False):
    # Step 1: find relevant chunks
    results = search_chunks(question, chunks, sources, k=k)

    # Step 2: join chunks into one context
    context = "\n\n".join([r["text"] for r in results])

    # Step 3: build prompt
    if improved:
        prompt = (
            "You are a university admission assistant for Virtual University of Pakistan.\n"
            "Answer using ONLY the context below.\n"
            "Include exact numbers, fees, dates, and percentages when available.\n"
            "If not found say: This information is not available in the documents.\n\n"
            "Context:\n" + context + "\n\n"
            "Question: " + question + "\nAnswer:"
        )
    else:
        prompt = (
            "You are a helpful university admission assistant.\n"
            "Answer ONLY from the context below.\n"
            "If not found say: I cannot find this information in the documents.\n\n"
            "Context:\n" + context + "\n\n"
            "Question: " + question + "\nAnswer:"
        )

    # Step 4: call Groq LLM
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()
    return answer, context, results


@traceable(name="run_baseline", run_type="chain")
def run_baseline(chunks, sources):
    print("  Running 5 baseline questions:\n")
    questions = [
        "What is the semester fee for BS Computer Science?",
        "What are the eligibility criteria for undergraduate admission?",
        "What scholarship is available for students scoring 90% or above?",
        "What is the minimum CGPA required to graduate?",
        "What is the last date for admission application?"
    ]
    for q in questions:
        answer, _, _ = get_answer(q, chunks, sources)
        print("  Q:", q)
        print("  A:", answer[:200])
        print()


if __name__ == "__main__":
    from load_documents import load_documents
    from chunking import create_chunks
    print("Running RAG pipeline...")
    docs = load_documents()
    chunks, sources = create_chunks(docs)
    run_baseline(chunks, sources)
    print("Done!")
