# Vector database benchmark: 41 questions for an agent's retrieval

The questions, corpus manifest, fetch script and harness behind [Which vector database should you use?](https://hyperdrift.io/articles/pinecone-weaviate-chroma-agent-retrieval?utm_source=github&utm_medium=repo), run on 30 November 2026.

An agent asks the same questions every cycle while the answers change underneath it. Yesterday's pool snapshot reads almost exactly like today's, a closed vote reads like an open one, and an exploit described by its technique shares few words with the report that names it. We built a corpus with those failures in it and ran the same 41 labelled questions through pgvector, Pinecone, Weaviate and Chroma, dense and hybrid, with and without metadata filters.

On this test the filters did more than the choice of store. With the filters the agent sends, dense search scores MRR 0.947 on all four stores. With filters, hybrid search lifted three of the four stores (Pinecone and Chroma to 1.000, Weaviate to 0.988) and lowered pgvector, from 0.947 to 0.915. Without filters, every hybrid run scored below where we started.

## What was measured

**Corpus** ([`data/manifest.jsonl`](data/manifest.jsonl)): 365 chunks fetched on 30 November 2026, mimicking a store an agent has fed for three months. The repo ships the 17 Uniswap chunks, which are MIT. The manifest lists every chunk with its source URL and the SHA-256 of the text we used, and `python -m vecbench.fetch` rebuilds the rest from the public sources. See [NOTICE](NOTICE).

| Kind | Chunks | Source |
|---|---|---|
| pool | 45 | DefiLlama yields: 9 pools today and the same pools 1, 7, 30 and 90 days ago |
| docs | 110 | Uniswap v3, Aave v3, Compound v3 and Curve documentation, read through Jina Reader |
| governance | 44 | Snapshot proposals for those protocols, open and closed |
| incident | 166 | DefiLlama's hacks feed |

**Questions** ([`data/queries.json`](data/queries.json), 41, labelled by hand and by rule in [`data/make_queries.py`](data/make_queries.py)):

| Group | n | What it tests |
|---|---|---|
| hydra | 4 | The four questions the agent asked before this work, verbatim |
| pool | 10 | Today's pool state; older snapshots of the same pool count as stale |
| docs | 10 | Protocol mechanics |
| governance | 5 | Open votes for a protocol |
| incident | 6 | Exploits described by technique, not by name |
| exact | 6 | Identifiers such as `isLiquidatable`, `syrupUSDC`, `[ARFC] Aave V3.8` |

The `hydra` group and the config name "Hydra today" refer to Hydra, the multi-agent DeFi research prototype whose retrieval step this benchmark was built for. Its code is not part of this repository.

**Embeddings:** Jina Embeddings v4, 2048-d, embedded once. Every store except the baseline gets the same vectors truncated to 1024-d (Matryoshka).

**Filters** are the ones the agent sends: kind, protocol, a freshness window per kind (pool 1 day, governance 30, incident 14, the six technique questions 120) and `status = open` for pending votes. Documentation is exempt from freshness.

**Hybrid** means dense plus lexical, fused:

| Store | Hybrid implementation |
|---|---|
| pgvector | HNSW over `halfvec`, Postgres full-text (`ts_rank_cd`, not BM25), reciprocal rank fusion in one SQL statement |
| Pinecone | Separate dense and sparse indexes (`pinecone-sparse-english-v0`, hosted inference), fused client-side |
| Weaviate | Native `hybrid` query: BM25F and vector fused server-side (relative score, alpha 0.5) |
| Chroma | Dense from Chroma, BM25 computed in our process (`rank-bm25`), fused client-side. Chroma's native hybrid `Search()` needs Chroma Cloud |

**Metrics:** hit@1, recall@5, MRR, nDCG@10, `stale_first` (a superseded pool snapshot ranked above every current answer) and query latency, three repeats per question.

## Results

From [`data/results.json`](data/results.json), the run behind the article.

| Config | hit@1 | MRR | stale first | p50 |
|---|---|---|---|---|
| Baseline: pgvector 2048-d exact, dense, no filters | 0.73 | 0.811 | 0.15 | 2.9 ms |
| pgvector 1024-d halfvec HNSW, dense, no filters | 0.68 | 0.785 | 0.15 | 0.9 ms |
| pgvector dense + filters | 0.90 | 0.947 | 0 | 0.7 ms |
| Pinecone dense + filters | 0.90 | 0.947 | 0 | 110 ms |
| Weaviate dense + filters | 0.90 | 0.947 | 0 | 0.6 ms |
| Chroma dense + filters | 0.90 | 0.947 | 0 | 0.8 ms |
| pgvector hybrid + filters | 0.83 | 0.915 | 0 | 0.9 ms |
| Pinecone hybrid + filters | 1.00 | 1.000 | 0 | 367 ms |
| Weaviate hybrid + filters | 0.98 | 0.988 | 0 | 0.5 ms |
| Chroma hybrid (our BM25) + filters | 1.00 | 1.000 | 0 | 0.9 ms |
| pgvector hybrid, no filters | 0.46 | 0.581 | 0.05 | 2.4 ms |
| Pinecone hybrid, no filters | 0.68 | 0.789 | 0.22 | 371 ms |
| Weaviate hybrid, no filters | 0.68 | 0.753 | 0.22 | 0.9 ms |
| Chroma hybrid, no filters | 0.66 | 0.743 | 0.17 | 1.2 ms |

In `results.json` the baseline is named "Hydra today". The like-for-like comparison for the filters is the 1024-d row, 0.785 to 0.947.

## Versions

| Part | Version |
|---|---|
| Python | 3.12 |
| Chroma | 1.5.9, local persistent client |
| Weaviate | server 1.40.2 embedded (experimental) |
| Pinecone | free Starter plan, AWS us-east-1, queried from London |
| PostgreSQL | 18.7 with pgvector 0.8.7, local, port 5433 |

`requirements.txt` holds the client library floors from that run (weaviate-client 4.25.1, pinecone 10.3.0, numpy 2.5.5, rank-bm25 0.2.2). The exact resolved client versions weren't recorded.

## Run it

Most of the corpus text isn't ours to redistribute, so you fetch it first. Fetching needs no key and takes a few minutes: documentation goes through Jina Reader at its keyless rate.

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
cp .env.example .env            # fill in what you have; names only in the example
set -a; source .env; set +a

python -m pytest                              # offline: manifest, scoring, Chroma smoke test, no keys, no corpus
python -m vecbench.fetch                      # rebuild data/corpus.jsonl and check every hash against the manifest
python -m vecbench.bench embed                # needs JINA_API_KEY; caches vectors in .bench/
python -m vecbench.bench run --only chroma weaviate     # no account beyond Jina
python -m vecbench.bench run                  # all four: adds BENCH_DATABASE_URL and PINECONE_API_KEY
```

`fetch` prints how many hashes match and lists each one that doesn't. Sources change: docs get edited, proposals close, DefiLlama revises a day. A differing hash means that chunk is not the text we scored, so a run on it is a new run and the questions' labels may need checking. `data/make_queries.py` shows how they were made. The fetched `data/corpus.jsonl` is git-ignored; its terms are in [NOTICE](NOTICE).

## How far a rebuild matches

The repo holds the manifest and a script that refetches the corpus. It doesn't hold the corpus, apart from the Uniswap chunks. A fetch on 16 December matched 317 of 365 hashes:

| Source | Matched |
|---|---|
| Uniswap docs | 17 / 17 |
| Compound docs | 19 / 19 |
| Curve docs | 10 / 14 |
| Aave docs | 30 / 60 |
| Snapshot proposals | 42 / 44 |
| DefiLlama pools | 36 / 45 |
| DefiLlama hacks | 163 / 166 |
| Total | 317 / 365 |

The nine pool chunks that can never match are the snapshots for 30 November, which used fields only DefiLlama's live feed carries. They are the labelled answers to 12 of the 41 questions (`hydra-1`, `hydra-2`, `pool-1` to `pool-10`), so the pool and hydra scores can't be reproduced exactly. One of the hacks is gone from the feed. The other mismatches are docs, proposals and incidents that changed since 30 November.

`--only` skips stores you have no credentials for. A run writes to `.bench/results.json` and never touches the published `data/results.json`. The Pinecone run creates two serverless indexes prefixed `vecbench`; delete them afterwards. Embedded Weaviate downloads its server binary, or uses `WEAVIATE_BINARY_PATH`.

## Limits

- **Our labels.** Pool and docs answers were picked by hand, incident and governance answers by rule (every incident in the window, every open vote). Nobody else has checked them. `make_queries.py` asserts every labelled id exists in the fetched corpus.
- **Small corpus.** 365 chunks and 41 questions separate retrieval strategies clearly. They say little about behaviour at millions of vectors.
- **One embedding model.** Everything uses Jina v4. Another model may reorder the close results.
- **Chroma's perfect score is our BM25, not Chroma's.** We rebuild a BM25 index in Python over the filtered set. That works at 365 chunks and not at scale.
- **Pinecone's latency includes the network.** Read 110 and 367 ms as "managed service from Europe", not engine speed.
- **Governance questions score the first open vote.** MRR says how fast one relevant vote appeared, not how many of the open votes came back.
- **Single run.** Scores are deterministic given the vectors; latencies are one machine on one day.
- **Not tested here:** the offline tests use stand-in vectors and stand-in text for the fetched chunks, so they prove the plumbing, not the scores. Reproducing the scores needs the fetched corpus and a Jina key; the Pinecone and pgvector rows also need those accounts.
- **Rebuilds drift.** A rebuild matched 317 of 365 chunks, and the nine pool chunks can never match. See [How far a rebuild matches](#how-far-a-rebuild-matches).

## Licence

ISC, see [LICENSE](LICENSE). It covers our code, questions and results only. The Uniswap documentation chunks are MIT, and every other source is fetched under its owner's terms: see [NOTICE](NOTICE).

Written by [Hyperdrift](https://hyperdrift.io/?utm_source=github&utm_medium=repo).
