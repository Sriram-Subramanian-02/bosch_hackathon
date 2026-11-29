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

## Project Description
This application utilizes an LLM to process user queries and provide informative answers. It leverages RAG techniques to:

Retrieve relevant textual content (including tables) from a Vector Database.
Generate responses that are both accurate and relevant to the user's intent.
Employ probing questions to gain further context and refine understanding of the user's prompt.
The application strives to deliver responses within a minute of receiving a user query.

## Features
Access and process textual data and tables.
Leverage LLM capabilities for response generation.
Utilize RAG techniques for enhanced retrieval and response accuracy.
Incorporate probing questions for improved user query clarity.
Aim for sub-minute response latency.
Includes a basic user interface for a chat-style Q&A experience.

## Dependencies
This project relies on specific libraries and frameworks for LLM access, Vector Database interaction, and UI development. Refer to the requirements.txt file for a detailed list.

## Installation: 
Clone this repository:
```
git clone https://github.com/Sriram-Subramanian-02/bosch_hackathon
```
## Install required dependencies:
```
pip install -r requirements.txt
```
## Run the application locally
```
streamlit run app.py
```

## License
This project is licensed under the [License Name] license. See the LICENSE file for details.

## Deployed URL
https://boschhackathon.streamlit.app/
