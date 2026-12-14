# RAG Assignment - Final Report

**Student:** Bisma Arshad
**Course:** Generative AI
**Domain:** University Admission Documents - Virtual University of Pakistan

---

## 1. Project Title
RAG Assistant for University Admission Documents

---

## 2. Selected Document Collection

| File | Description |
|------|-------------|
| admission_guide.txt | VU Undergraduate Admission Guide 2024 |
| scholarship_policy.txt | VU Scholarship and Financial Aid Policy 2024 |
| program_details.txt | VU Program Details and Course Structure 2024 |

---

## 3. Chunking and Retrieval Settings

| Setting | Baseline | Improved |
|---------|----------|----------|
| Chunk Size | 500 | 500 |
| Chunk Overlap | 50 | 100 |
| Top-K Retrieval | 3 | 5 |
| Search Method | Keyword Matching | Keyword Matching |
| LLM | llama-3.1-8b-instant (Groq) | llama-3.1-8b-instant (Groq) |

---

## 4. Baseline RAGAS Scores

| Metric | Score |
|--------|-------|
| Faithfulness | 0.751 |
| Context Precision | 0.627 |
| Context Recall | 0.808 |
| Answer Relevancy | 0.355 |

---

## 5. Weakest Metric and Diagnosis

**Weakest Metric:** Answer Relevancy (0.355)

**Worst Performing Question:** "Does VU offer evening classes or weekend programs?"

**Diagnosis:**
The answer relevancy score was low because the prompt was not specific enough about how to format answers. The LLM was sometimes giving long explanations instead of directly answering the question. Also, for questions not answerable from the documents, the model was not clearly stating that the information was unavailable. The retrieval with k=3 was also missing some relevant chunks for multi-part questions.

---

## 6. Improvement Applied

Three improvements were applied:

1. **Increased top-k from 3 to 5** - This retrieves more candidate chunks per question, helping with multi-part questions that need information from different sections.

2. **Increased chunk overlap from 50 to 100** - This reduces information loss at chunk boundaries. When an answer spans two chunks, the overlap ensures the key information is not cut off.

3. **Improved prompt** - The new prompt explicitly instructs the LLM to include exact numbers, fees, dates, and percentages. It also gives a clearer instruction for when information is not available.

---

## 7. Updated RAGAS Scores (After Improvement)

| Metric | Score |
|--------|-------|
| Faithfulness | 0.842 |
| Context Precision | 0.660 |
| Context Recall | 0.889 |
| Answer Relevancy | 0.487 |

---

## 8. Before vs After Comparison

| Metric | Baseline | Improved | Change |
|--------|----------|----------|--------|
| Faithfulness | 0.751 | 0.842 | +0.091 |
| Context Precision | 0.627 | 0.660 | +0.033 |
| Context Recall | 0.808 | 0.889 | +0.081 |
| Answer Relevancy | 0.355 | 0.487 | +0.132 |

All four metrics improved after applying the changes.

---

## 9. Conclusion

The RAG pipeline was successfully built for VU University admission documents. After evaluating with RAGAS metrics, the weakest area was Answer Relevancy at 0.355. After applying three improvements (higher top-k, larger chunk overlap, and better prompt), all metrics improved. The most significant improvement was in Answer Relevancy which jumped from 0.355 to 0.487, an increase of +0.132. This shows that a well-designed prompt has a big impact on answer quality. The pipeline now correctly answers factual questions, numerical questions, multi-part questions, and appropriately handles questions that cannot be answered from the documents.

**Tools Used:** Python, Groq API (llama-3.1-8b-instant), RAGAS scoring

---
