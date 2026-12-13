# AI-Powered Inventory Management Assistant

## Backend setup

1. Create a Python 3.11 environment and install `requirements.txt`.
2. Copy `.env.example` to `.env` and configure `GOOGLE_API_KEY` and `JWT_SECRET_KEY`. Generate the session secret as a long random value, for example with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
3. Set `COOKIE_SECURE=true` behind HTTPS. For a cross-site frontend/API deployment, use `COOKIE_SAMESITE=none`, `COOKIE_SECURE=true`, and list the exact browser origins in `CORS_ORIGINS`.
4. Configure a Google OAuth web client ID and an Apple Sign In Services ID in their provider consoles. Set `GOOGLE_CLIENT_ID` and `APPLE_CLIENT_ID`; register the frontend origin and Apple return URL with the providers.
5. Keep SQLite. `DATABASE_URL` defaults to the existing `sqlite:///inventory.db`; run `python -m database.init_db` for a fresh database and `python -m alembic upgrade head` to add authentication and usage tables. The migration is additive and does not recreate the inventory tables.
6. Start FastAPI with `uvicorn main:app --reload` from the project root.

The inventory endpoints now require an authenticated session. All signed-in accounts currently share the same inventory workspace, matching the project’s existing single-workspace data model.

## Frontend setup

1. In `frontend`, run `npm install`.
2. Copy `frontend/.env.example` to `frontend/.env.local`; configure the API base URL and provider client IDs.
3. Start the Vite client with `npm run dev`.

The app supports email and password sign-in, Google ID token verification, Apple ID token verification, and cookie-based sessions. OAuth buttons require provider IDs and provider-side origin/return URL configuration.

## Documents and retrieval

Place PDFs you have permission to use under `documents/` or upload them in the UI, then choose **Rebuild index** to embed the clean corpus. No source PDFs or generated vector database are included in this repository. The first Chroma collection is preserved as `inventory_documents`; the clean collection is `inventory_documents_clean`. Gemini embedding quotas may delay indexing; retrieval remains available through the local BM25 fallback while the clean dense index is empty. Reindexing uses stable chunk IDs to avoid repeated-ingestion duplicates.

Retrieval searches child text chunks, then returns the full matching PDF page as parent context and deduplicates multiple hits from the same page. The assistant's document search can optionally filter by `source_name` (PDF filename) or `page_label` (printed PDF page number); the same filters are applied to dense and BM25 retrieval.

Dense retrieval (including query embedding) and BM25 run concurrently in a bounded thread pool, then retain the existing RRF merge. Query embeddings use a 512-entry in-memory LRU cache keyed by normalized query and embedding configuration; simultaneous identical cache misses share one provider request.

## Evaluation and tests

- `python -m unittest discover -s tests -v` runs offline inventory, database, cleaning, and retrieval metric tests.
- `python -m evaluation.run_retrieval_benchmark` evaluates the four-question dataset, saves per-question Recall@K, Precision@K, MRR, NDCG, latency, token availability, and cost availability to `evaluation/results.json`.
- `python -m evaluation.run_retrieval_latency_benchmark` records cold/hit/different-query and concurrent-request timings, component timings, cache hit/miss statistics, and page-ranking consistency against `evaluation/before_latency_optimization.json`.
- DeepEval uses its native Gemini model integration with `gemini-3.5-flash-lite` by default. It accepts `GEMINI_API_KEY`, falling back to the existing `GOOGLE_API_KEY`; it does not require `OPENAI_API_KEY`. Configure optional `DEEPEVAL_MODEL` and per-metric `DEEPEVAL_THRESHOLD_*` variables in `.env`. Run `python -m evaluation.run_deepeval` to evaluate the representative inventory-knowledge cases. The run writes per-case details and aggregate scores to `evaluation/deepeval_results.json` and a readable findings report to `evaluation/accuracy_report.md`. `python -m evaluation.run_deepeval --limit 1` produces separate smoke outputs.
- The six answer/context measures are faithfulness, answer relevancy, contextual recall, contextual precision, contextual relevancy, and answer correctness. Answer correctness uses DeepEval `GEval` with explicit comparison criteria because the installed DeepEval 4.x version does not expose a dedicated `AnswerCorrectnessMetric`. These judge scores are separate from retrieval metrics (Recall@K, Precision@K, MRR, and NDCG) saved by `run_retrieval_benchmark.py`. `requirements-evaluation.txt` installs the project dependencies in an isolated environment if desired. Do not commit provider credentials.

Token counts are recorded when Gemini returns usage metadata. Estimated cost stays unavailable unless model input/output rates are explicitly configured. No cost is fabricated.
