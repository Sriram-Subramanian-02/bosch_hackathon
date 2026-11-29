# LLM RAG Chat-Q&A Application
This repository contains code for a question-and-answer (Q&A) application powered by a Large Language Model (LLM) with Retrieval-Augmented Generation (RAG) techniques.

## Local Qdrant and Embed 5 rebuild

The maintained rebuild entry point is `rebuild_index.py`. The notebooks below
remain historical experiments; they use old credentials, paths and models.

Prerequisites: Docker with Compose, `uv`, and a Cohere API key. From the repo root:

```bash
# On first setup, copy .env.example to .env and fill in COHERE_API_KEY.
# Do not overwrite an existing .env containing your keys.
docker compose up -d
uv venv --python 3.12 .venv-ingest
uv pip sync --python .venv-ingest/bin/python requirements-ingest.lock
.venv-ingest/bin/python rebuild_index.py --dry-run
.venv-ingest/bin/python rebuild_index.py --apply
```

The rebuild uses the four CSVs in `output_data` and their original PDFs in
`input_data`. It indexes page text, table content and image summaries into
`owners_manual_chunks`, and the referenced PDF images into
`owners_manual_images`. Both collections use Cohere `embed-v5.0-pro`, 2,048
dimensions and cosine distance. Queries use `embed-v5.0-fast`, which shares
Pro's embedding space. Document inputs use `search_document`; queries use
`search_query`. Images are normalized to RGB PNGs bounded to 1,024 pixels on
each side, for both indexing and querying. Roboflow is not used by this path.

The current CSV inventory yields 4,491 document records and 2,953 image records.
Text is split into at most 3,500-character chunks with 300-character overlap;
car names, zero-based PDF pages, table types and image IDs are preserved.
Image indexing includes only images with summaries so every result can be
resolved by the application. Rebuilding summaries is a separate operation.

API calls consume Cohere quota. Requests are paced across local processes at
one every 1.7 seconds by default, below the supplied trial key's 40 calls/minute
limit. Set `COHERE_REQUEST_INTERVAL` only if your account's limits allow it.
The trial key also has a 100,000-token/minute limit. Rate-limited requests retry
with backoff. Completed vectors are cached in
`.data/embeddings.sqlite`; stable point IDs make interrupted runs resumable.
The same command skips points already uploaded and can reuse cached vectors
if the database is lost. It refuses collections with incompatible dimensions
or model metadata and never deletes a collection. After changing source data
or models, use fresh collection names in `.env`.

The dashboard is at http://127.0.0.1:6333/dashboard. Ports 6333 and 6334 bind
only to this machine. Storage lives in the `bosch-hackathon_qdrant_storage`
Docker volume and survives container restarts and `docker compose down`.
Do not remove that volume when preserving data.

After verifying every expected point ID, the script creates collection snapshots
under `backups/<collection>/`, and exports checksum-verified, user-readable copies
to `backups/exports/` for localhost deployments. Reports are in `.data/index-report-*.json`.
Copy the snapshots and embedding cache off this machine for protection against
disk loss. The backups directory is mounted separately from the storage volume.
Snapshots can be restored to a compatible Qdrant server without re-embedding:
https://qdrant.tech/documentation/snapshots/

Run ingestion checks with:

```bash
.venv-ingest/bin/python -m unittest discover -s tests -v
```

The application retrieval and image-query paths use the same Embed 5 configuration.
Its chat generation uses `command-a-plus-05-2026`. The full Streamlit app also
requires a working MongoDB database for chat history and stored display images;
rebuilding Qdrant does not restore MongoDB. Existing similarity thresholds should
be evaluated against representative questions after migrating models.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

### Copy the existing index to Qdrant Cloud

Set `QDRANT_CLOUD_URL` and `QDRANT_CLOUD_API_KEY` in `.env`. The cloud migration
uses the exports recorded in `.data/index-report-<collection>.json`, validates
their checksums against local Qdrant, and requires empty destination collection
names. It does not call Cohere or generate
new embeddings, and does not change the application's `QDRANT_URL` setting.

```bash
.venv-ingest/bin/python -B migrate_qdrant_cloud.py --apply
# Compare an existing cloud copy without uploading or overwriting anything:
.venv-ingest/bin/python -B migrate_qdrant_cloud.py --verify-only
```

Verification compares all point IDs, payloads and vectors against local Qdrant,
checks vector configuration and runs exact-search comparisons. The report is
saved in `.data/cloud-migration-report.json`. Local data and backups remain
available. Cloud strict mode requires keyword indexes on `metadata.chunk_type`
and `metadata.image_ids`; the migration creates these for the app's image-context
filters. To use the cloud copy in the app, set `QDRANT_URL` and
`QDRANT_API_KEY` to the cloud values and restart Streamlit.

### Restore MongoDB images and run the app

Set `MONGO_DB_URL` in the ignored `.env` file to your MongoDB connection string.
For Atlas, allow this machine's public IP and grant the database user `readWrite`
access to `bosch`. For Qdrant Cloud, use its HTTPS endpoint with explicit `:443`
in `QDRANT_URL`, plus the cluster key in `QDRANT_API_KEY`.

Restore the display images referenced by the rebuilt vector index:

```bash
.venv-ingest/bin/python -B restore_manual_images.py --export
.venv/bin/python -B restore_manual_images.py --apply
.venv/bin/python -B -m streamlit run app.py --server.address 127.0.0.1
```

The export uses the same normalized PDF images as the embeddings and makes no
model API calls. The restore upserts by filename into `bosch.images_v1`, retains
unrelated images, and verifies every stored image's checksum. Repeating it is
safe. Its report is `.data/mongo-image-restore-report.json`. Chat history is
stored separately in `bosch.chat_history_v1`.

## Technical concepts and active pipeline

This repository is the **Streamlit application and ingestion toolkit**. The separate [Next.js + FastAPI app](https://github.com/Sriram-Subramanian-02/bosch-manual-assistant) shares the rebuilt Qdrant collections and MongoDB display images, but has its own retrieval path and conversation collections. Runtime behavior differs between the apps.

### Retrieval-augmented generation (RAG)

RAG retrieves relevant manual passages before asking a language model to answer. It supplies evidence at request time; it does not train the answer model on the manuals.

The active Streamlit path in [services.py](services.py) is:

1. Add previous probing questions to the current query, when available.
2. Check the **semantic answer cache**: a FAISS `IndexFlatL2` index plus a local JSON file can reuse a previous answer for a sufficiently similar embedded question. The configured threshold is 0.15 on FAISS's squared L2 distance. This is separate from the ingestion SQLite embedding cache.
3. On a cache miss, `normal_retriever` embeds the query and retrieves the top 10 passages from the shared Qdrant document collection. Vehicle metadata travels with the passages, but this path does not apply the Next.js app's per-vehicle filters or reserved retrieval capacity.
4. In parallel, select a candidate image, assess whether the passages support an answer, and reconstruct relevant tables. These paths use model calls and embedding-similarity thresholds: 0.3 for image selection, 0.35 for probing, and 0.5 for reconstructed tables. They are heuristic checks, not calibrated confidence scores or a dedicated reranking model.
5. Generate an answer or ask probing questions when supporting context is insufficient. Successful non-probing answers enter the semantic cache. PDF references retain the original manual and page.

The active prompt currently resets full chat history to `None`; accumulated probing history affects the retrieval query. The new FastAPI app instead passes bounded recent conversation messages into answer generation.

### Query rewriting, RRF, HyDE and reranking

[retrieval_augmented_generation/retriever.py](retrieval_augmented_generation/retriever.py) includes an **optional `rrf_retriever` helper**. It generates three related search questions, keeps the original question, retrieves for each, then applies Reciprocal Rank Fusion. However, **Streamlit's `services.py` currently calls `normal_retriever`**, so the helper is not part of its active chat path.

RRF combines ranked result lists: a document gets a contribution of `1 / (k + rank)` from each list containing it, with `k=60`. Documents appearing high in several lists rise in the combined order. The legacy helper uses zero-based ranks and identifies documents by content plus metadata. The new FastAPI implementation uses one-based ranks, Qdrant point IDs and separate fusion per vehicle; see that repository's README for its active behavior.

For example, “What pressure should my Nexon's tyres have?” can be rewritten as “Tata Nexon recommended cold tyre inflation pressure.” This is **multi-query expansion**. It is not [HyDE](https://arxiv.org/abs/2212.10496), which generates a hypothetical answer/document and embeds it as the search representation. No HyDE implementation is active here.

RRF changes candidate order through rank aggregation. A dedicated [reranking model](https://docs.cohere.com/docs/rerank) instead scores the relevance of each question–passage pair after retrieval. Neither app currently calls a dedicated Cohere Rerank/cross-encoder model. The active retrieval uses dense embedding similarity, without a BM25/lexical retrieval branch.

### Chunking and embeddings

The maintained [rebuild_index.py](rebuild_index.py) uses **character-bounded splitting with overlap**, not semantic chunking: text chunks are at most 3,500 characters with 300 characters of overlap. Metadata retains vehicle names, zero-based PDF pages, chunk type and associated image IDs. Tables and existing image summaries from the CSV extraction are also indexed.

**Semantic chunking** uses changes in embedding similarity to choose boundaries between topics. It appears in the historical notebooks, including [SemanticChunking_and_RAGFusion.ipynb](notebooks/SemanticChunking_and_RAGFusion.ipynb) and [chunking_extracted_data.ipynb](notebooks/chunking_extracted_data.ipynb), which experiment with LangChain's `SemanticChunker` and percentile thresholds. Their presence does not mean the current rebuilt index uses semantic boundaries.

The maintained index uses Cohere `embed-v5.0-pro` document/image embeddings and `embed-v5.0-fast` query embeddings in the same 2,048-dimensional space, with cosine similarity. `search_document` and `search_query` distinguish the input roles. The source inventory produces 1,332 text, 206 table and 2,953 image-description points in `owners_manual_chunks`, plus 2,953 visual embeddings in `owners_manual_images`. Existing CSV image summaries are reused; the rebuild does not regenerate their descriptions.

### How images are stored and retrieved

There are two distinct representations of an illustration:

- **Search representation:** Qdrant stores its visual embedding in `owners_manual_images`, and its text description in `owners_manual_chunks`. Payloads include the vehicle, original PDF page and image ID.
- **Display representation:** MongoDB `bosch.images_v1` stores the actual normalized RGB PNG as a base64 string in `encoded_val`. The `file_name` field matches the image IDs in Qdrant metadata. A vector itself cannot reconstruct the original image.

For a **text question**, retrieved passages supply candidate image IDs. Streamlit fetches their descriptions, asks the model to select a suitable illustration, and applies an embedding-similarity check before fetching its display bytes from MongoDB.

For an **uploaded image**, the active Cohere path normalizes and embeds the image, finds the nearest visual embedding in Qdrant, and uses the matching manual image's description for the question-answering flow. This retrieves a similar manual illustration; it is not direct visual diagnosis. Roboflow/CLIP helpers and notebooks remain historical paths rather than the maintained Embed 5 route.

Original PDF pages are another source: the UI renders the actual handbook pages for checking citations and extraction errors. Those pages come from the PDFs, not from decoding vector embeddings. The Streamlit deployment uses the root `packages.txt` to install Poppler; the new FastAPI app renders pages with PyMuPDF.

### Notebook map

| Notebook | Purpose |
| --- | --- |
| [unstructured_pdf.ipynb](notebooks/unstructured_pdf.ipynb) | PDF extraction experiments |
| [chunking_extracted_data.ipynb](notebooks/chunking_extracted_data.ipynb) | Semantic chunking experiments |
| [SemanticChunking_and_RAGFusion.ipynb](notebooks/SemanticChunking_and_RAGFusion.ipynb) | Semantic chunking and query-fusion experiments |
| [fusion_and_probing.ipynb](notebooks/fusion_and_probing.ipynb) | Multi-query RRF and clarification experiments |
| [image_embeddings.ipynb](notebooks/image_embeddings.ipynb) | Historical image embedding experiments |

Use the maintained scripts above for rebuilding and restoring data. Notebook models, paths and credentials need review before reuse. Neither notebook experiments nor a successful retrieval guarantee correct specifications; check original pages when tables, units, variants or load conditions are ambiguous.
