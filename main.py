from scraper import scrape_website
from rag_pipeline import create_vector_store_from_blocks, retrieve, generate_answer
from utils import is_relevant, rank_links_by_query, is_useful_content, is_valid_page,is_strong_answer


url = input("Enter URL: ")
query = input("Enter your query: ")

# ---------------------------
# STEP 1: MAIN PAGE FIRST
# ---------------------------
texts, links = scrape_website(url)

index, chunks = create_vector_store_from_blocks(texts)
if index is None or len(chunks) == 0:
    print("\nNo data found")
    exit()
    
retrieved = retrieve(query, index, chunks)
context = "\n\n".join(retrieved)

if is_relevant(context, query):
    answer = generate_answer(query, context, url)

    if "No data found" not in answer and is_strong_answer(answer, query):
        print("\nFinal Answer (from main page):\n")
        print(answer)
        exit()

# ---------------------------
# STEP 2: MULTI-PAGE CRAWLING
# ---------------------------
all_texts = texts.copy()

relevant_links = rank_links_by_query(links, query)

print("\nCrawling links:")
for link in relevant_links:
    print(link)

for link in relevant_links:
    if not is_valid_page(link):
        continue

    try:
        sub_texts, _ = scrape_website(link)

        if is_useful_content(sub_texts):
            all_texts.extend(sub_texts)

    except:
        continue

# ---------------------------
# STEP 3: FINAL RAG
# ---------------------------
index, chunks = create_vector_store_from_blocks(all_texts)
retrieved = retrieve(query, index, chunks)
context = "\n\n".join(retrieved)

if not is_relevant(context, query):
    print("\nNo data found")
else:
    answer = generate_answer(query, context, url)
    print("\nFinal Answer:\n")
    print(answer)