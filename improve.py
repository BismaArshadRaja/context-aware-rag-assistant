from chunking import split_text
from search import search_chunks
from rag_pipeline import client
from evaluate import eval_questions, calculate_scores, metrics, build_eval_dataset
from langsmith import traceable
import pandas as pd

def create_improved_chunks(documents):
    chunks_v2 = []
    sources_v2 = []
    for doc in documents:
        chunks = split_text(doc["text"], chunk_size=500, overlap=100)
        for chunk in chunks:
            chunks_v2.append(chunk)
            sources_v2.append(doc["source"])
    print("  Improved chunks created:", len(chunks_v2))
    return chunks_v2, sources_v2

@traceable(name="get_answer_improved", run_type="chain")
def get_answer_improved(question, chunks, sources, k=5):
    results = search_chunks(question, chunks, sources, k=k)
    context = "\n\n".join([r["text"] for r in results])
    prompt = (
        "You are a university admission assistant for Virtual University of Pakistan.\n"
        "Answer using ONLY the context below.\n"
        "Include exact numbers, fees, dates, and percentages when available.\n"
        "If not found say: This information is not available in the documents.\n\n"
        "Context:\n" + context + "\n\n"
        "Question: " + question + "\nAnswer:"
    )
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    answer = response.choices[0].message.content.strip()
    return answer, context, results

def run_improvement(documents, baseline_avg):
    print("  Applying: k=5, overlap=100, better prompt")
    chunks_v2, sources_v2 = create_improved_chunks(documents)

    print("  Generating improved answers...")
    eval_data_v2 = []
    for item in eval_questions:
        answer, context, results = get_answer_improved(item["question"], chunks_v2, sources_v2)
        eval_data_v2.append({
            "question":     item["question"],
            "answer":       answer,
            "contexts":     [r["text"] for r in results],
            "ground_truth": item["ground_truth"]
        })
        print("  Done:", item["question"][:50])

    improved_df = calculate_scores(eval_data_v2)
    avg_i = {m: round(improved_df[m].mean(), 3) for m in metrics}

    print("\nIMPROVED RAGAS SCORES:")
    print("=" * 75)
    print(improved_df.to_string(index=False))
    print("\nAverage scores:")
    for m, v in avg_i.items():
        print("  " + m + ":", v)

    improved_df.to_csv("improved_scores.csv", index=False)
    print("\nSaved: improved_scores.csv")

    print("\nBEFORE vs AFTER COMPARISON")
    print("=" * 55)
    print("{:<25} {:>10} {:>10} {:>8}".format("Metric", "Baseline", "Improved", "Change"))
    print("-" * 55)
    for m in metrics:
        b = baseline_avg[m]
        a = avg_i[m]
        diff = round(a - b, 3)
        sign = "+" if diff > 0 else ""
        print("{:<25} {:>10} {:>10} {:>8}".format(m, b, a, sign + str(diff)))

    return chunks_v2, sources_v2


if __name__ == "__main__":
    from load_documents import load_documents
    from chunking import create_chunks
    from rag_pipeline import get_answer
    from evaluate import build_eval_dataset, calculate_scores
    docs = load_documents()
    chunks, sources = create_chunks(docs)
    eval_data = build_eval_dataset(chunks, sources, get_answer)
    df = calculate_scores(eval_data)
    avg_b = {m: round(df[m].mean(), 3) for m in metrics}
    run_improvement(docs, avg_b)
