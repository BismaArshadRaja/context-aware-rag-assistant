from dotenv import load_dotenv
load_dotenv()

from load_documents import load_documents
from chunking import create_chunks
from search import test_retrieval
from rag_pipeline import get_answer, run_baseline
from evaluate import build_eval_dataset, calculate_scores, print_scores, metrics
from improve import run_improvement, get_answer_improved, create_improved_chunks

print("=" * 55)
print("RAG Assignment - University Admission Documents")
print("Student: Bisma | Course: Generative AI")
print("=" * 55)

# Step 1: Load documents
print("\nStep 1: Loading documents...")
documents = load_documents()

# Step 2: Create chunks
print("\nStep 2: Creating chunks...")
chunks, sources = create_chunks(documents)

# Step 3: Test retrieval
print("\nStep 3: Testing retrieval...")
test_retrieval(chunks, sources)

# Step 4: Baseline RAG
print("\nStep 4: Baseline RAG pipeline...")
run_baseline(chunks, sources)

# Step 5: Evaluation dataset
print("\nStep 5: Building evaluation dataset...")
eval_data = build_eval_dataset(chunks, sources, get_answer)

# Step 6: Baseline RAGAS scores
print("\nStep 6: Baseline RAGAS scores...")
baseline_df = calculate_scores(eval_data)
avg_b = {m: round(baseline_df[m].mean(), 3) for m in metrics}
print_scores(baseline_df, avg_b, "BASELINE RAGAS SCORES")
baseline_df.to_csv("baseline_scores.csv", index=False)
print("Saved: baseline_scores.csv")

# Step 7: Diagnosis
print("\nStep 7: Diagnosis...")
weakest = min(avg_b, key=avg_b.get)
baseline_df["avg"] = baseline_df[metrics].mean(axis=1)
worst_idx = baseline_df["avg"].idxmin()
print("  Weakest metric:", weakest, "- score:", avg_b[weakest])
print("  Worst question:", eval_data[worst_idx]["question"])
print("  Diagnosis: answer_relevancy is low because prompt was not")
print("  specific enough. Fix: better prompt + increase k and overlap.")

# Step 8: Apply improvement
print("\nStep 8: Applying improvement...")
chunks_v2, sources_v2 = run_improvement(documents, avg_b)

# Step 9: Debugging log
print("\n" + "=" * 60)
print("DEBUGGING LOG - Screenshot this for submission!")
print("=" * 60)

from search import search_chunks
from rag_pipeline import client

debug_q = "What is the semester fee for BS Computer Science?"
results = search_chunks(debug_q, chunks_v2, sources_v2, k=5)
context = "\n\n".join([r["text"] for r in results])

print("\nUSER QUESTION:")
print(" ", debug_q)

print("\nTOP RETRIEVED CHUNKS:")
for i, r in enumerate(results):
    print("\n  Chunk", i+1, "from:", r["source"])
    print(" ", r["text"][:200])

debug_prompt = (
    "You are a university admission assistant for Virtual University of Pakistan.\n"
    "Answer using ONLY the context below. Include exact numbers and fees.\n\n"
    "Context:\n" + context + "\n\n"
    "Question: " + debug_q + "\nAnswer:"
)

print("\nPROMPT SENT TO LLM (first 400 characters):")
print(" ", debug_prompt[:400])

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[{"role": "user", "content": debug_prompt}],
    temperature=0
)
print("\nGENERATED ANSWER:")
print(" ", response.choices[0].message.content.strip())

print("\n" + "=" * 60)
print("ALL DONE! Files saved:")
print("  eval_dataset.json")
print("  baseline_scores.csv")
print("  improved_scores.csv")
print("=" * 60)
