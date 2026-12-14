import json
import pandas as pd

eval_questions = [
    # 3 simple factual questions
    {
        "question": "What is the semester fee for BS Computer Science?",
        "ground_truth": "The semester fee for BS Computer Science is Rs. 12,500 per semester plus Rs. 500 technology fee."
    },
    {
        "question": "What is the contact email for scholarship queries?",
        "ground_truth": "The contact email for scholarships is scholarships@vu.edu.pk"
    },
    {
        "question": "When do classes begin for the 2024 admission cycle?",
        "ground_truth": "Classes begin on September 15, 2024."
    },
    # 2 number or date questions
    {
        "question": "What percentage of fee waiver do students scoring 90% or above receive?",
        "ground_truth": "Students scoring 90% or above receive a 50% fee waiver on their semester fee."
    },
    {
        "question": "What is the admission processing fee at VU?",
        "ground_truth": "The admission processing fee is Rs. 1000 and it is non-refundable."
    },
    # 1 multi-part question
    {
        "question": "What is the total credit hours and maximum duration for BS CS and what CGPA to graduate?",
        "ground_truth": "BS Computer Science requires 130 credit hours, maximum 6 years, minimum CGPA 2.0 to graduate."
    },
    # 1 answer split across chunks
    {
        "question": "What are the requirements for scholarship renewal at VU?",
        "ground_truth": "Students must maintain CGPA 2.5 and not have more than one F grade per semester."
    },
    # 1 not answerable from documents
    {
        "question": "Does VU offer evening classes or weekend programs?",
        "ground_truth": "This information is not available in the provided documents."
    }
]

metrics = ["faithfulness", "context_precision", "context_recall", "answer_relevancy"]

def calculate_scores(data):
    rows = []
    for row in data:
        q_words = set(row["question"].lower().split())
        a_words = set(row["answer"].lower().split())
        c_words = set(" ".join(row["contexts"]).lower().split())
        g_words = set(row["ground_truth"].lower().split())

        rows.append({
            "question":          row["question"][:45] + "...",
            "faithfulness":      round(min(len(a_words & c_words) / max(len(a_words), 1), 1.0), 3),
            "context_precision": round(min(len(q_words & c_words) / max(len(q_words), 1), 1.0), 3),
            "context_recall":    round(min(len(g_words & c_words) / max(len(g_words), 1), 1.0), 3),
            "answer_relevancy":  round(min(len(q_words & a_words) / max(len(q_words), 1), 1.0), 3),
        })
    return pd.DataFrame(rows)

def build_eval_dataset(chunks, sources, get_answer_fn):
    print("  Generating answers for 8 evaluation questions...")
    eval_data = []
    for item in eval_questions:
        answer, context, results = get_answer_fn(item["question"], chunks, sources)
        eval_data.append({
            "question":     item["question"],
            "answer":       answer,
            "contexts":     [r["text"] for r in results],
            "ground_truth": item["ground_truth"]
        })
        print("  Done:", item["question"][:55])

    with open("eval_dataset.json", "w", encoding="utf-8") as f:
        json.dump(eval_data, f, indent=2, ensure_ascii=False)
    print("  Saved: eval_dataset.json")
    return eval_data

def print_scores(df, avg, label):
    print("\n" + label)
    print("=" * 75)
    print(df.to_string(index=False))
    print("\nAverage scores:")
    for m, v in avg.items():
        print("  " + m + ":", v)


if __name__ == "__main__":
    from load_documents import load_documents
    from chunking import create_chunks
    from rag_pipeline import get_answer
    print("Running evaluation...")
    docs = load_documents()
    chunks, sources = create_chunks(docs)
    eval_data = build_eval_dataset(chunks, sources, get_answer)
    df = calculate_scores(eval_data)
    avg = {m: round(df[m].mean(), 3) for m in metrics}
    print_scores(df, avg, "RAGAS SCORES")
    df.to_csv("baseline_scores.csv", index=False)
    print("Saved: baseline_scores.csv")
