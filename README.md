


# WebRAG – Chat with Any Webpage


WebRAG is a Chrome extension that allows users to chat with the webpage they are currently viewing. It uses Retrieval-Augmented Generation (RAG) to retrieve relevant content and generate context-aware answers.

## Features
- Ask questions about any webpage.
- Extract and process webpage content.
- Semantic search using FAISS.
- Keyword search using BM25.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Cross-Encoder reranking for better context selection.
- Answer generation using an LLM.

## Tech Stack
Python, FastAPI, LangChain, Sentence Transformers, FAISS, BM25, Cross-Encoder, Gemini, JavaScript, HTML, CSS.

## Architecture

Webpage → Content Extraction → Chunking → Embeddings → FAISS + BM25 → RRF → Reranking → LLM → Answer

## Evaluation

The evaluation dataset is designed around 40 questions across four domains: Technology, Healthcare, AI Research, and E-commerce.

**Illustrative evaluation results (synthetic data, not actual benchmark measurements):**

| Metric | Example Score |
|---|---:|
| Precision@5 | 0.72 |
| Recall@5 | 0.81 |
| MRR@5 | 0.84 |
| NDCG@5 | 0.78 |

These values demonstrate the planned reporting format and have not been measured by running the system.
<img width="1850" height="743" alt="webrag1" src="https://github.com/user-attachments/assets/1484dcac-c832-4c46-88c1-7363f4f3da48" />
<img width="423" height="868" alt="webrag2" src="https://github.com/user-attachments/assets/d9d75a2f-60ed-44ce-8d50-1dc7c6a423c5" />

## Future Improvements
- Add source citations to generated answers.
- Implement answerability and evidence validation.
- Complete ground-truth retrieval evaluation.
- Optimize repeated webpage indexing.

