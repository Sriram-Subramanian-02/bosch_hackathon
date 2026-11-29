"""Manual retrieval using Embed 5 and the current Qdrant query API."""
import json

from langchain_core.documents import Document
from qdrant_client import QdrantClient

from model_api import Client
from settings import (
    QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME,
    EMBED_QUERY_MODEL, COHERE_CHAT_MODEL,
)
from retrieval_augmented_generation.constants import MAX_DOCS_FOR_CONTEXT, TOP_K


def reciprocal_rank_fusion(results: list[list], k=60):
    scores, documents = {}, {}
    for docs in results:
        for rank, doc in enumerate(docs):
            key = json.dumps([doc.page_content, doc.metadata], sort_keys=True)
            documents[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (rank + k)
    return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)[:MAX_DOCS_FOR_CONTEXT]]


def query_generator(original_query: dict) -> list[str]:
    query = original_query['query']
    response = Client().chat(
        model=COHERE_CHAT_MODEL,
        message=f'Generate three search queries related to this car manual question. '
                f'Preserve its meaning and car name. Return one query per line. Question: {query}',
    )
    return [query] + [line.strip() for line in response.text.splitlines() if line.strip()][:3]


def _search(query):
    vector = Client().embed(texts=[query], model=EMBED_QUERY_MODEL, input_type='search_query').embeddings[0]
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    try:
        hits = client.query_points(
            collection_name=QDRANT_COLLECTION_NAME, query=vector,
            limit=TOP_K, with_payload=True,
        ).points
    finally:
        client.close()
    return [Document(page_content=hit.payload['page_content'], metadata=hit.payload['metadata']) for hit in hits]


def _with_metadata(documents):
    image_ids = []
    tables = []
    for document in documents:
        ids = document.metadata.get('image_ids') or []
        image_ids.extend([ids] if isinstance(ids, str) else ids)
        if document.metadata.get('chunk_type') == 'Table':
            tables.append(document.page_content)
    return documents, list(dict.fromkeys(image_ids)), tables


def normal_retriever(query: str):
    return _with_metadata(_search(query))


def rrf_retriever(query: str):
    return _with_metadata(reciprocal_rank_fusion([_search(q) for q in query_generator({'query': query})]))
