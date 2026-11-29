# Vehicle Owner Manual Assistant

A Streamlit question-answering application and ingestion toolkit for Hyundai Exter, Hyundai Verna, Tata Nexon and Tata Punch owner manuals.

The repository contains the original application, extracted manual data, embedding rebuild and migration scripts, and notebooks exploring semantic chunking, multi-query retrieval, Reciprocal Rank Fusion and image search.

The separate [Next.js + FastAPI application](https://github.com/Sriram-Subramanian-02/bosch-manual-assistant) uses the rebuilt collections with its own retrieval pipeline and conversation storage.

## What this repository provides

- A Streamlit chat interface.
- Retrieval-Augmented Generation over owner-manual text and tables.
- Related manual illustrations and PDF references.
- Image similarity search using Cohere embeddings.
- Clarifying questions when retrieved context is insufficient.
- A semantic cache for previously answered questions.
- Resumable Qdrant embedding rebuilds.
- Local-to-cloud Qdrant migration and verification.
- MongoDB display-image restoration.
- Notebooks documenting semantic chunking, multiple queries and RRF experiments.

## Architecture

```mermaid
flowchart TD
    PDFs[Original PDFs] --> Rebuild[Embedding rebuild]
    CSVs[Extracted CSV text, tables and image descriptions] --> Rebuild
    Rebuild --> Qdrant[Qdrant document and image collections]
    PDFs --> Restore[Display-image export and restore]
    Restore --> Mongo[MongoDB display images]
    User[Streamlit user] --> Cache[Semantic answer cache]
    Cache -->|Cache hit| User
    Cache -->|Cache miss| Retrieve[Dense manual retrieval]
    Qdrant --> Retrieve
    Retrieve --> Process[Image selection, probing and table processing]
    Process --> Answer[Cohere answer generation]
    Answer --> User
    Mongo --> User
```

## Technique status

The project contains both active application code and experimental notebooks. Their capabilities should not be confused.

| Technique | Status in this repository |
| --- | --- |
| Retrieval-Augmented Generation — RAG | Active Streamlit answer pipeline |
| Dense semantic search | Active |
| Semantic answer caching | Active, using FAISS and a local JSON file |
| Image selection and table reconstruction | Active |
| Multi-query generation | Implemented in an optional retriever and notebooks |
| Reciprocal Rank Fusion — RRF | Implemented in an optional retriever and notebooks |
| Semantic chunking | Implemented in historical notebooks |
| Character-based splitting with overlap | Used by the maintained rebuild |

The new Next.js/FastAPI application actively uses multi-query RRF. Streamlit currently imports and calls `normal_retriever`; the optional RRF helper is separate from its active answer path.

## Retrieval-Augmented Generation

RAG retrieves evidence before generating an answer. It supplies relevant manual content to the language model at request time rather than fine-tuning the model on the manuals.

The active Streamlit pipeline in [services.py](services.py) performs these steps:

1. Add previous probing questions to the current query when available.
2. Check the semantic answer cache.
3. On a cache miss, embed the query and retrieve the top 10 document passages.
4. In parallel, evaluate candidate illustrations, supporting context and tables.
5. Generate an answer or request clarification.
6. Cache successful non-probing answers.

Retrieved metadata identifies the vehicle and original PDF page. The active Streamlit retriever searches the shared document collection without reserving a separate evidence budget for each vehicle.

The service currently resets full chat history to `None` before answer generation. Accumulated probing history affects the retrieval query.

## Multiple queries and Reciprocal Rank Fusion

The optional `rrf_retriever` in [retrieval_augmented_generation/retriever.py](retrieval_augmented_generation/retriever.py) implements:

```text
Original question
    → Original question plus three generated alternatives
    → Independent retrieval for each query
    → Reciprocal Rank Fusion
    → Combined evidence
```

Different formulations can match different wording in the manuals:

```text
Original:
What pressure should my Nexon's tyres have?

Alternative:
Tata Nexon recommended cold tyre inflation pressure
```

RRF assigns a contribution to a document according to its position in each result list:

```text
score(document) = sum(1 / (k + rank))
```

The legacy helper uses `k=60`, zero-based ranks and document identity based on content plus metadata. It retains the configured maximum number of context documents.

A document retrieved near the top of several lists can outrank a document retrieved by only one query. RRF aggregates rank positions rather than adding raw vector similarity scores.

The new FastAPI implementation uses one-based ranks, Qdrant point IDs, query-generation fallback and separate fusion for each vehicle. See that repository's README for its active retrieval behavior.

## Chunking strategies

Chunking divides long source material into pieces that can be embedded and retrieved independently.

### Semantic chunking experiments

The following notebooks explore semantic chunking:

- [SemanticChunking_and_RAGFusion.ipynb](notebooks/SemanticChunking_and_RAGFusion.ipynb)
- [chunking_extracted_data.ipynb](notebooks/chunking_extracted_data.ipynb)

They use LangChain's `SemanticChunker` with percentile-based thresholds. Conceptually, this approach:

1. Groups nearby sentences.
2. Computes embeddings for those groups.
3. Measures changes in similarity between adjacent groups.
4. Inserts boundaries where the change exceeds a threshold.

The purpose is to keep chunks focused on coherent topics rather than splitting solely at a fixed length. Semantic chunking chooses document boundaries; semantic search finds related chunks after indexing. They are distinct stages.

### Maintained rebuild strategy

[rebuild_index.py](rebuild_index.py) currently uses character-based splitting:

- Maximum text chunk length: 3,500 characters.
- Overlap: 300 characters.
- Prefer a word boundary where possible.

Tables and image descriptions are indexed separately. The overlap preserves some surrounding context across chunk boundaries.

The rebuilt collections use character-bounded chunks. Semantic chunking remains part of the project's notebook experiments, rather than the maintained rebuild procedure.

## Embeddings and collections

Embeddings represent content as numerical vectors. Similar content can be retrieved by comparing vectors in a compatible embedding space.

| Setting | Maintained default |
| --- | --- |
| Document and visual image model | `embed-v5.0-pro` |
| Query model | `embed-v5.0-fast` |
| Chat model | `command-a-plus-05-2026` |
| Dimensions | 2,048 |
| Similarity | Cosine |
| Document input role | `search_document` |
| Query input role | `search_query` |

The configured document and query models share an embedding space. Verify compatibility before changing models or dimensions; changing configuration alone does not migrate existing vectors.

### Document collection

`owners_manual_chunks` contains:

| Record type | Current source-inventory count |
| --- | --- |
| Text | 1,332 |
| Tables | 206 |
| Image descriptions | 2,953 |
| Total | 4,491 |

Payload metadata includes the vehicle, zero-based PDF page, chunk type, source PDF and associated image IDs.

### Visual image collection

`owners_manual_images` contains 2,953 image embeddings from the current source inventory. Only images with corresponding descriptions are indexed, allowing the application to resolve a visual match into usable text and display content.

These counts describe the supplied source inventory, not a live collection health check.

## Image storage and retrieval

### Where images live

| Content | Storage |
| --- | --- |
| Visual embedding | Qdrant `owners_manual_images` |
| Text description | Qdrant `owners_manual_chunks` |
| Actual image bytes | MongoDB `bosch.images_v1` |
| Original handbook page | PDF in `input_data` |

Display images are normalized RGB PNGs bounded to 1,024 pixels per side. MongoDB stores their bytes as base64 in `encoded_val`. The MongoDB `file_name` matches image IDs carried in Qdrant metadata.

An embedding is a search representation. It cannot be decoded into the original illustration.

### Image retrieval for text questions

Retrieved passages provide candidate image IDs. The image-selection service fetches their descriptions, asks the language model to select a suitable illustration, and checks embedding similarity before returning it. The default image-selection threshold is 0.3.

The selected image's bytes are loaded from MongoDB for display.

### Image retrieval for uploads

The maintained Cohere path normalizes and embeds the uploaded image, searches the visual collection, and uses the nearest manual illustration's description in the response flow.

This finds similar manual illustrations; it does not directly diagnose a dashboard fault or identify a vehicle with certainty. Roboflow/CLIP code and notebooks represent historical paths; the maintained Embed 5 route uses Cohere.

### Original PDF references

The interface can show original handbook pages to verify extracted content. These pages come from source PDFs, not from vector embeddings. Streamlit's PDF rendering requires Poppler; [packages.txt](packages.txt) includes `poppler-utils`.

## Semantic caching, probing and tables

### Semantic answer cache

[caching.py](caching.py) uses a FAISS `IndexFlatL2` index and a local JSON file. A sufficiently similar question can reuse a previous answer and associated references. The default threshold is 0.15 on FAISS's squared L2 distance.

For example, an answered question about locating the tyre-pressure label may be reused for a sufficiently similar wording of that question. Whether it qualifies depends on the actual embedding distance, not exact text equality.

This is different from the SQLite embedding cache used during ingestion:

| Cache | Purpose |
| --- | --- |
| Semantic answer cache | Avoid repeating retrieval and generation for similar questions |
| Ingestion embedding cache | Avoid recomputing document/image embeddings during rebuilds |

The semantic answer cache belongs to the Streamlit pipeline. The new Next.js/FastAPI application stores conversation history and runs retrieval and generation for new questions.

### Probing questions

The probing service checks similarity between the query and retrieved context using a default threshold of 0.35. If too few passages are judged supportive, the application asks clarifying questions instead of generating a normal answer.

These thresholds are heuristics, not calibrated confidence probabilities. They should be evaluated against representative questions after changing embedding models.

### Table reconstruction

The table service attempts to reconstruct relevant table content and checks its similarity to the question using a default threshold of 0.5. Extracted table structure can be incomplete; verify column headings, units, variants and load conditions against the original PDF.

## Repository map

| Path | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit interface |
| [services.py](services.py) | Active answer orchestration |
| [retrieval_augmented_generation](retrieval_augmented_generation) | Normal retrieval and optional multi-query RRF |
| [image_processing](image_processing) | Image search and selection |
| [table_processing](table_processing) | Table reconstruction |
| [text_processing](text_processing) | Context and probing checks |
| [caching.py](caching.py) | Semantic answer cache |
| [rebuild_index.py](rebuild_index.py) | Maintained embedding rebuild |
| [migrate_qdrant_cloud.py](migrate_qdrant_cloud.py) | Local-to-cloud migration and verification |
| [restore_manual_images.py](restore_manual_images.py) | Image export and MongoDB restoration |
| [input_data](input_data) | Original PDFs |
| [output_data](output_data) | Extracted CSV data |
| [notebooks](notebooks) | Historical experiments |
| [tests](tests) | Automated ingestion and supporting checks |

## Environment configuration

On first setup, copy `.env.example` to `.env`. Do not overwrite an existing file containing working credentials. Keep secrets in ignored local files or hosting configuration.

| Variable | Purpose |
| --- | --- |
| `COHERE_API_KEY` | Embedding and generation access |
| `QDRANT_URL` | Active local or cloud endpoint |
| `QDRANT_API_KEY` | Active cluster authentication |
| `QDRANT_CLOUD_URL` | Separate migration destination |
| `QDRANT_CLOUD_API_KEY` | Migration destination authentication |
| `QDRANT_COLLECTION_NAME` | Document collection name |
| `QDRANT_IMAGE_COLLECTION_NAME` | Visual collection name |
| `EMBED_DOCUMENT_MODEL` | Document/image model |
| `EMBED_QUERY_MODEL` | Query model |
| `EMBED_DIMENSIONS` | Vector dimensions |
| `COHERE_CHAT_MODEL` | Generation model |
| `MONGO_DB_URL` | MongoDB connection string |

`ROBOFLOW_API_KEY` remains in the example configuration for historical code. The maintained Cohere path does not require it.

## Rebuild embeddings in local Qdrant

Requires Docker with Compose, Python 3.12, `uv` and a working Cohere key. From the repository root:

```bash
docker compose up -d
uv venv --python 3.12 .venv-ingest
uv pip sync --python .venv-ingest/bin/python requirements-ingest.lock
.venv-ingest/bin/python rebuild_index.py --dry-run
.venv-ingest/bin/python rebuild_index.py --apply
```

The script reads the supplied CSVs and original PDFs, generates embeddings, and uploads document and visual-image records. Existing CSV image descriptions are reused rather than regenerated.

### Resumability and backups

The rebuild uses stable point IDs, caches completed embeddings in `.data/embeddings.sqlite`, skips uploaded points and retries rate-limited requests with backoff. It rejects incompatible collection configurations and never deletes a collection.

After verifying expected point IDs, it creates collection snapshots under `backups/<collection>/` and checksum-verified exports under `backups/exports/` for localhost deployments. Reports are written to `.data/index-report-*.json`.

The default request pacing is one request every 1.7 seconds across local processes. Adjust `COHERE_REQUEST_INTERVAL` only to match the limits of the configured account. API calls consume provider quota.

For changed source data or embedding models, use fresh collection names rather than assuming an existing collection can be updated safely in place.

Local dashboard: [127.0.0.1:6333/dashboard](http://127.0.0.1:6333/dashboard).

Ports 6333 and 6334 bind to localhost. The `bosch-hackathon_qdrant_storage` Docker volume survives container restarts and `docker compose down`; removing that volume removes the local database. Backups are mounted separately from storage. Copy snapshots and the embedding cache off the machine for protection against disk loss.

See [Qdrant snapshot documentation](https://qdrant.tech/documentation/snapshots/) for compatible snapshot restoration.

## Restore display images in MongoDB

Qdrant restoration does not restore MongoDB image bytes. Configure `MONGO_DB_URL`, allow the application's network access, and grant the database user `readWrite` access to `bosch`.

Create the application environment:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Export and restore images:

```bash
.venv-ingest/bin/python -B restore_manual_images.py --export
.venv/bin/python -B restore_manual_images.py --apply
```

The restore upserts by filename, retains unrelated images and verifies stored checksums. It makes no model API calls. Its report is `.data/mongo-image-restore-report.json`.

## Run Streamlit

Install the system dependency listed in `packages.txt`, then run:

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

The app requires accessible Qdrant document and image collections, a working Cohere key, MongoDB access for history and display images, and original PDFs plus Poppler for page rendering.

Display images use `bosch.images_v1`. Legacy conversation history uses `bosch.chat_history_v1`.

For a hosted deployment, configure the same environment variables, install `requirements.txt` and the Poppler system dependency, and make the original PDFs available. The hosted process must be able to reach Qdrant and MongoDB; a localhost Qdrant endpoint points to the hosting machine, not your development laptop.

## Migrate local Qdrant data to Qdrant Cloud

Configure `QDRANT_CLOUD_URL` and `QDRANT_CLOUD_API_KEY`. The migration expects empty destination collection names and uses the exports recorded by the rebuild.

```bash
.venv-ingest/bin/python -B migrate_qdrant_cloud.py --apply
```

Verify an existing copy without uploading again:

```bash
.venv-ingest/bin/python -B migrate_qdrant_cloud.py --verify-only
```

Verification compares point IDs, payloads, vectors and collection configuration, and runs exact-search comparisons. The migration creates `metadata.chunk_type` and `metadata.image_ids` payload indexes needed by the app's image-context filters.

It does not regenerate embeddings or switch the app's active endpoint. After verification, set `QDRANT_URL` and `QDRANT_API_KEY` to the cloud values and restart the application. Use the cloud HTTPS endpoint with explicit port `443`.

Local data and backups remain available. The report is `.data/cloud-migration-report.json`.

## Notebook guide

| Notebook | Focus |
| --- | --- |
| [unstructured_pdf.ipynb](notebooks/unstructured_pdf.ipynb) | PDF extraction experiments |
| [chunking_extracted_data.ipynb](notebooks/chunking_extracted_data.ipynb) | Semantic chunking of extracted content |
| [SemanticChunking_and_RAGFusion.ipynb](notebooks/SemanticChunking_and_RAGFusion.ipynb) | Semantic chunking and query fusion |
| [fusion_and_probing.ipynb](notebooks/fusion_and_probing.ipynb) | Multi-query RRF and clarification |
| [image_embeddings.ipynb](notebooks/image_embeddings.ipynb) | Historical image embedding experiments |

Notebook models, paths and credentials require review before reuse. Use the maintained scripts for rebuilding and restoring the current index.

## Tests

```bash
.venv-ingest/bin/python -m unittest discover -s tests -v
```

Tests cover ingestion and supporting model/migration behavior. Passing them does not establish answer accuracy on arbitrary manual questions.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Collection missing | Active Qdrant endpoint and collection names |
| Dimension mismatch | Model compatibility and `EMBED_DIMENSIONS` |
| Image found but not displayed | MongoDB restoration and image filename join |
| MongoDB connection failure | URI, permissions and Atlas network access |
| PDF preview failure | Original PDF paths and Poppler installation |
| Rate-limited rebuild | Provider quota and request pacing |
| Unexpected cached answer | Semantic cache contents and similarity threshold |
| Wrong table interpretation | Original PDF headings, units and variant qualifiers |

## Relationship to the new application

Both applications can use the same rebuilt Qdrant collections and MongoDB display images.

The new application provides a Next.js frontend and FastAPI backend, active multi-query RRF, explicit individual-vehicle and All vehicles retrieval, separate conversation collections with browser-session ownership, PyMuPDF page rendering, and deployment configuration for Vercel and a container backend.

The original Streamlit application retains its semantic answer cache, probing, image-selection and table-reconstruction paths.

## Data and limitations

The manuals retain their manufacturers' content and rights. Answers reflect the bundled handbooks, including Nexon 2022 and Punch BSVI, rather than every model year or variant.

Similarity search can retrieve incomplete or irrelevant evidence. Extracted tables and generated image descriptions may contain errors, and the answer model can misinterpret them. Check the original handbook when a specification depends on vehicle variant, tyre size, units or load conditions.
