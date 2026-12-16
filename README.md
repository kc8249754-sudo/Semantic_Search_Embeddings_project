# Embeddings, Vector Databases & Semantic Search

Meaning-based retrieval over the Reuters-21578 newswire corpus: chunking -> embeddings -> FAISS index -> semantic search, compared with keyword retrieval (BM25, TF-IDF).

## Run it (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_md      # only needed for the offline fallback
python -c "import nltk; nltk.download('reuters')"
$env:EMBED_BACKEND = "sbert"                  # use the real sentence-embedding model
jupyter notebook semantic_search.ipynb        # Run All
```

`EMBED_BACKEND` can be `sbert` (all-MiniLM-L6-v2, downloaded from Hugging Face on first run), `spacy` (offline averaged word vectors) or `auto` (try sbert, fall back to spacy).

## What is in the notebook

| Requirement | Section |
|---|---|
| Select an information collection | 1: Reuters-21578, 1,268 articles, 9 topics with human labels |
| Chunking | 2: overlapping word windows, each chunk linked to its parent document |
| Embeddings | 3: `Embedder` class (MiniLM or spaCy backend) |
| Vector storage / indexing | 4: FAISS `IndexFlatIP`, saved to disk and reloaded |
| Semantic retrieval | 5: top-k chunks collapsed to documents |
| Experiments on chunking / retrieval settings | 8: chunk size x overlap, 9: top-k and score threshold, 10: Flat vs HNSW vs IVF |
| Semantic vs keyword comparison | 6-7, 11-12: 27 paraphrased queries, P@5, P@10, MRR, nDCG@10, per-query analysis, hybrid (RRF) |

Outputs (tables, figures, saved index) are written to `outputs/`.

## Results of the run included here

This copy was executed in a sandbox with no Hugging Face access, so it used the **spaCy fallback**, not MiniLM.

| System | P@5 | P@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| Keyword: TF-IDF (docs) | 0.793 | 0.763 | 0.873 | 0.772 |
| Keyword: BM25 (chunks) | 0.770 | 0.722 | 0.907 | 0.746 |
| Semantic: spaCy averaged vectors | 0.556 | 0.515 | 0.765 | 0.546 |
| Hybrid (RRF) | 0.711 | 0.667 | 0.849 | 0.689 |

- Keyword search beat the weak averaged-vector embedder. Semantic still won on 7 of 27 queries (e.g. "cost of loans is expected to go up", "farm ministry predicts a bumper harvest"), where the query shares no words with the relevant articles.
- Larger chunks (200-400 words) worked better than small ones (30-60) for both methods; overlap helped slightly.
- HNSW matched exact search (recall@10 0.999) at about 4x lower latency; IVF was faster still but lost recall (0.86).
- **These numbers do not represent MiniLM.** Re-run with `EMBED_BACKEND=sbert` and use the generated findings in Section 14 for your write-up.
