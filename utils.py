from sentence_transformers import SentenceTransformer
import numpy as np
import requests

# Shared embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def is_relevant(context, query):
    return len(context.strip()) > 30


def is_useful_content(texts):
    total_length = sum(len(t) for t in texts)
    return total_length > 200


def is_valid_page(url):
    try:
        res = requests.get(url, timeout=5)
        return res.status_code == 200 and "text/html" in res.headers.get("Content-Type", "")
    except:
        return False


def rank_links_by_query(links, query, top_k=5):
    if not links:
        return []

    link_embeddings = model.encode(links)
    query_embedding = model.encode([query])[0]

    scores = np.dot(link_embeddings, query_embedding)

    ranked_indices = np.argsort(scores)[::-1]

    return [links[i] for i in ranked_indices[:top_k]]