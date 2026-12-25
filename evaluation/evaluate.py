import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Project paths
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / "backend" / ".env")

QUESTIONS_PATH = ROOT / "evaluation" / "dataset" / "questions.json"
PAGES_DIR = ROOT / "evaluation" / "extracted_pages"
RESULTS_DIR = ROOT / "evaluation" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Gemini configuration (same as backend/generator.py)
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0
)


def validate_questions(questions, webpage):

    prompt = f"""
You are validating a RAG evaluation dataset.

Use ONLY the provided webpage content.

WEBPAGE CONTENT:
{webpage}

QUESTIONS:
{json.dumps(questions, indent=2)}

Classify every question:

- answerable: sufficient information exists.
- partially_answerable: some information exists, but the answer is incomplete.
- unanswerable: the webpage does not contain the required information.

Return ONLY valid JSON:

{{
    "results": [
        {{
            "id": "T01",
            "status": "answerable",
            "evidence": "Relevant evidence from the webpage",
            "reason": "Explanation for the classification"
        }}
    ]
}}

Include every question exactly once.
Do not use external knowledge.
Do not invent evidence.
"""

    response = llm.invoke(prompt).content

    if isinstance(response, list):
        response = "".join(
            item.get("text", "") for item in response
            if isinstance(item, dict)
        )

    response = response.replace("```json", "").replace("```", "").strip()

    return json.loads(response)


# Load questions
with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)


validation_results = {}

for category, category_data in dataset.items():

    print(f"\nValidating: {category}")

    page_path = PAGES_DIR / f"{category}.txt"

    if not page_path.exists():
        print(f"Missing webpage: {page_path}")
        continue

    with open(page_path, "r", encoding="utf-8") as f:
        webpage = f.read()

    questions = category_data["questions"]

    try:
        result = validate_questions(questions, webpage)

        validation_results[category] = result["results"]

        for item in result["results"]:
            print(f"{item['id']}: {item['status']}")

    except Exception as e:
        print(f"Error validating {category}: {e}")


# Save results
output_path = RESULTS_DIR / "question_validation.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(validation_results, f, indent=4, ensure_ascii=False)

print("\nValidation completed.")
print(f"Results saved to: {output_path}")