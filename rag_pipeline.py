from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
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
vectorizer = TfidfVectorizer()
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

    if not combined_chunks or all(len(chunk.strip()) < 5 for chunk in combined_chunks):
        return None, []

    vectors = vectorizer.fit_transform(combined_chunks)

    return vectors, combined_chunks
# ---------------------------
# RETRIEVE
# ---------------------------
def retrieve(query, vectors, chunks, k=5):
    query_vec = vectorizer.transform([query])

    scores = (vectors @ query_vec.T).toarray().flatten()
    top_indices = np.argsort(scores)[::-1][:k]

    return [chunks[i] for i in top_indices]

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
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content