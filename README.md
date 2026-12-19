# Embeddings, Vector Databases & Semantic Search

A meaning-based search engine over news articles. It splits documents into chunks, turns them into embeddings, stores them in a FAISS vector index, and retrieves by similarity of meaning. The project then measures it against ordinary keyword search (BM25 and TF-IDF) and tests how chunking and retrieval settings change the results.

**Headline result:** semantic search (MiniLM + FAISS) scored **0.865 nDCG@10** against **0.746** for BM25 and **0.772** for TF-IDF. Fusing semantic and keyword rankings scored highest at **0.885**.

## How it works

```
Reuters articles -> chunking -> embeddings (MiniLM, 384-d) -> FAISS index -> semantic search
                                                          \-> BM25 / TF-IDF keyword baselines -> comparison
```

| Stage | What it does |
|---|---|
| Collection | Reuters-21578 newswire (via NLTK): 1,268 articles on 9 topics (trade, grain, crude, money-fx, interest, ship, coffee, gold, acq), each with a human-assigned label used as ground truth |
| Chunking | Overlapping word windows (size and overlap are parameters); every chunk keeps a link to its parent article |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, L2-normalised so inner product equals cosine similarity |
| Vector storage and index | FAISS `IndexFlatIP` (exact), saved to disk and reloaded; `HNSW` and `IVF` compared as approximate alternatives |
| Retrieval | Top chunks are fetched, then collapsed to articles (an article scores as its best chunk) |
| Keyword baselines | BM25 over the same chunks; TF-IDF with cosine similarity over whole articles |
| Hybrid | Reciprocal Rank Fusion of the semantic and BM25 rankings |

An offline fallback (spaCy averaged word vectors) is included for machines that cannot reach Hugging Face. It is much weaker and is not used for the results below.

## Evaluation

27 queries (3 per topic), written as paraphrases that avoid the topic's label words, for example "cost of loans is expected to go up". An article is relevant if its Reuters topic matches the query's topic. Scores are averaged over the 27 queries on the top 10 articles.

| System | nDCG@10 |
|---|---|
| Keyword: BM25 (chunks) | 0.746 |
| Keyword: TF-IDF (whole articles) | 0.772 |
| Semantic: MiniLM + FAISS | 0.865 |
| Hybrid: semantic + BM25 | **0.885** |

Query by query, semantic search was better on 16 of 27, BM25 on 6, and they were similar on 5. Semantic search won most where the query shares few words with the relevant articles (for example the coffee-frost and trade-deficit queries). Keyword search won on queries with rare exact terms (for example "ounces" and "bullion" in the gold queries).

## Experiments

**Chunk size and overlap** (semantic nDCG@10). Chunk sizes 30, 60, 100, 200 and 400 words, each with no overlap and with 20% overlap.

| Setting | Result |
|---|---|
| Best configuration | 400 words, 80-word overlap: 0.909 |
| Smallest chunks (30 words), averaged | 0.816 |
| Largest chunks (400 words), averaged | 0.906 |
| No overlap, averaged over sizes | 0.876 |
| 20% overlap, averaged over sizes | 0.862 |

Larger chunks scored better and overlap did not help. Most articles are 150 to 250 words, so large chunks are mostly whole articles, which makes this collection a weak test of chunking on long documents.

**Top-k** (averaged over 27 queries):

| k | Precision@k | Recall@k |
|---|---|---|
| 1 | 0.926 | 0.007 |
| 3 | 0.877 | 0.019 |
| 5 | 0.874 | 0.031 |
| 10 | 0.852 | 0.061 |
| 20 | 0.844 | 0.121 |

Recall is low because each topic has 107 to 150 relevant articles.

**Similarity threshold** (results kept out of 10; off-topic queries are a cake recipe, a football match and puppy training):

| Threshold | Kept, on-topic | Precision of kept | Kept, off-topic |
|---|---|---|---|
| 0.0 | 10.000 | 0.852 | 10.000 |
| 0.3 | 10.000 | 0.852 | 0.333 |
| 0.4 | 9.481 | 0.852 | 0.000 |
| 0.5 | 5.185 | 0.898 | 0.000 |
| 0.6 | 0.741 | 0.889 | 0.000 |
| 0.7 | 0.000 | no results | 0.000 |

A threshold of 0.4 removes every off-topic result while keeping about 9.5 of 10 on-topic ones.

**Index type** (300 query vectors, recall of the exact top 10):

| Index | Recall@10 | Latency per query |
|---|---|---|
| Flat (exact) | 1.000 | 0.0987 ms |
| HNSW (graph) | 0.997 | 0.0063 ms |
| IVF (clusters) | 0.908 | 0.0075 ms |

HNSW was about 16 times faster than exact search with 99.7% of the same results.

## Run it

Requires Python 3.10 or newer and an internet connection on the first run (the Reuters corpus and the MiniLM model are downloaded).

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -c "import nltk; nltk.download('reuters')"
$env:EMBED_BACKEND = "sbert"
jupyter notebook semantic_search.ipynb
```

Then choose Kernel, Restart Kernel and Run All Cells. On Linux or macOS, activate with `source venv/bin/activate` and set the variable with `export EMBED_BACKEND=sbert`.

`EMBED_BACKEND` can be `sbert` (MiniLM, recommended), `spacy` (offline fallback, also needs `python -m spacy download en_core_web_md`) or `auto` (try sbert, fall back to spacy). Check that Section 3 prints `Embedding model: all-MiniLM-L6-v2 (384-d)`.

## Project structure

```
semantic_search.ipynb   the full pipeline, experiments and findings
requirements.txt        Python dependencies
outputs/                figures, result tables (CSV) and the saved FAISS index, created by running the notebook
```

## Limitations

- Relevance is judged at topic level, which is coarse: an article labelled crude could reasonably answer a shipping query.
- 27 queries is a small test set, and all of them and the whole collection come from one domain (news).
- The queries are my own paraphrases and may favour semantic matching.
- The chunking results reflect short news articles and may not hold for long documents.
