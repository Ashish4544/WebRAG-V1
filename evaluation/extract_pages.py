import os
from backend.rag import WebRAG

rag = WebRAG.__new__(WebRAG)

PAGES = {
    "technology": "https://www.geeksforgeeks.org/deep-learning/architecture-and-working-of-transformers-in-deep-learning/",
    "healthcare": "https://www.who.int/news-room/fact-sheets/detail/physical-activity",
    "ai_research": "https://arxiv.org/html/2609.03874",
    "ecommerce": "https://www.amazon.in/dp/B0H6WFYFCW"
}

OUTPUT_DIR = "evaluation/extracted_pages"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for category, url in PAGES.items():

    print(f"\nExtracting: {category}")

    try:
        text = rag.load_webpage(url)

        file_path = os.path.join(
            OUTPUT_DIR, f"{category}.txt"
        )

        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text)

        print("Success")
        print(f"Characters extracted: {len(text)}")
        print(f"Saved to: {file_path}")

    except Exception as e:
        print(f"Failed: {e}")
