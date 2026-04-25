import numpy as np
import requests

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
    query_words = query.lower().split()

    scored_links = []
    for link in links:
        score = sum(1 for word in query_words if word in link.lower())
        scored_links.append((link, score))

    scored_links.sort(key=lambda x: x[1], reverse=True)

    return [link for link, _ in scored_links[:top_k]]

def is_strong_answer(answer, query):
    query_words = set(query.lower().split())
    answer_words = set(answer.lower().split())

    stop_words = {"the", "is", "are", "in", "of", "to", "and", "a", "an"}

    query_words = query_words - stop_words
    answer_words = answer_words - stop_words

    overlap = query_words.intersection(answer_words)

    if len(query_words) == 0:
        return False

    score = len(overlap) / len(query_words)

    return score > 0.3