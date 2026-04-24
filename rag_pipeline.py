from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

import os
from dotenv import load_dotenv
from groq import Groq

# Load env
load_dotenv()

# Initialize Groq
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------------------
# VECTOR STORE
# ---------------------------
def create_vector_store_from_blocks(blocks):
    combined_chunks = []
    temp = ""

    for block in blocks:
        temp += " " + block

        if len(temp) > 300:
            combined_chunks.append(temp.strip())
            temp = ""

    if temp:
        combined_chunks.append(temp.strip())

    embeddings = model.encode(combined_chunks)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index, combined_chunks


# ---------------------------
# RETRIEVE
# ---------------------------
def retrieve(query, index, chunks, k=12):
    query_embedding = model.encode([query])

    D, I = index.search(query_embedding, k)

    results = [chunks[i] for i in I[0]]

    return list(dict.fromkeys(results))


# ---------------------------
# GENERATE ANSWER
# ---------------------------
def generate_answer(query, context, url):
    prompt = f"""
You are a precise information extraction system.

Context:
{context}

Query:
{query}

Rules:
- Return ONLY the exact answer from the context
- Do NOT include explanations, summaries, or extra text
- Do NOT include notes like "the page mentions..."
- If the answer is not clearly present → return exactly: No data found
- Do NOT guess

Output:
<final answer only>

Source: {url}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content