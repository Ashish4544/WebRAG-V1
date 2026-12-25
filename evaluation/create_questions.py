import json
import os

questions = {
    "technology": [
        ["T01", "factual", "What are the two main components of the Transformer encoder-decoder architecture?"],
        ["T02", "factual", "What are the two primary sub-layers present in each encoder layer?"],
        ["T03", "factual", "What is the purpose of masked self-attention in the Transformer decoder?"],
        ["T04", "factual", "What are Query, Key and Value matrices, and how are they obtained from the input sequence?"],
        ["T05", "factual", "Why is positional encoding required in Transformer models?"],
        ["T06", "multi_hop", "How does the decoder use both encoder representations and previously generated tokens to produce an output sequence?"],
        ["T07", "multi_hop", "How do multi-head attention and positional encoding contribute differently to understanding relationships within an input sequence?"],
        ["T08", "detailed", "Explain the scaled dot-product attention mechanism, including the role of the scaling factor."],
        ["T09", "detailed", "How do residual connections and layer normalization contribute to stable Transformer training?"],
        ["T10", "unanswerable", "What is the exact number of parameters in the Transformer model described in this article?"]
    ],

    "healthcare": [
        ["H01", "factual", "How does WHO define physical activity?"],
        ["H02", "factual", "What percentage of adults globally do not meet the recommended physical activity levels?"],
        ["H03", "factual", "What is the global target for reducing physical inactivity by 2030?"],
        ["H04", "factual", "What is the estimated increase in the risk of death among insufficiently active people?"],
        ["H05", "factual", "How many minutes of moderate-intensity physical activity per week are recommended for adults?"],
        ["H06", "multi_hop", "How does regular physical activity benefit both children and adults in terms of physical and mental health?"],
        ["H07", "multi_hop", "How does sedentary behaviour affect health differently in children and adults?"],
        ["H08", "detailed", "Explain the global trends in physical inactivity among adults between 2010 and 2022, including the projection for 2030."],
        ["H09", "detailed", "What measures does WHO recommend to governments and communities to increase physical activity levels?"],
        ["H10", "unanswerable", "Which country has the highest percentage of physically inactive adults according to this fact sheet?"]
    ],

    "ai_research": [
        ["R01", "factual", "What problem in conventional length-based chunking does the STAIR paper attempt to address?"],
        ["R02", "factual", "What does STAIR stand for?"],
        ["R03", "factual", "What is the SearchTome benchmark, and how many books and domains does it contain?"],
        ["R04", "factual", "What Recall@1 score does STAIR achieve on the SearchTome benchmark?"],
        ["R05", "factual", "Which retrieval baseline achieves the closest performance to STAIR according to the paper?"],
        ["R06", "multi_hop", "How does using a table of contents help STAIR improve retrieval compared with conventional length-based chunking?"],
        ["R07", "multi_hop", "How does the paper connect document structure, semantic coherence and reduced hallucination in information retrieval?"],
        ["R08", "detailed", "Explain the motivation behind SearchTome and how its benchmark data is organized."],
        ["R09", "detailed", "Describe the experimental comparison between STAIR, DSI, BM25, DPR and out-of-the-box Mistral."],
        ["R10", "unanswerable", "What exact GPU model was used for every experiment in the paper?"]
    ],
    
    "ecommerce": [
    ["E01", "factual", "What processor powers the Samsung Galaxy Z Fold8 Ultra?"],
    ["E02", "factual", "What is the battery capacity of the device?"],
    ["E03", "factual", "What are the RAM and internal storage configurations?"],
    ["E04", "factual", "What is the resolution of the main rear camera?"],
    ["E05", "factual", "What is the screen size and refresh rate of the main display?"],
    ["E06", "multi_hop", "How do the processor and RAM contribute to the phone's multitasking and gaming capabilities, according to the product description?"],
    ["E07", "multi_hop", "What camera upgrades does the Galaxy Z Fold8 Ultra offer over the Galaxy Z Fold7?"],
    ["E08", "detailed", "Describe the phone's display features, including brightness, resolution, display technology and refresh rate."],
    ["E09", "detailed", "What AI-powered features does Samsung provide on this device, and how are they intended to improve productivity and photography?"],
    ["E10", "unanswerable", "What Geekbench 6 multi-core score did the Galaxy Z Fold8 Ultra achieve in independent benchmark testing?"]
]
}

# Convert lists into structured JSON
output = {}

for category, items in questions.items():
    output[category] = {
        "questions": [
            {
                "id": qid,
                "type": qtype,
                "question": question
            }
            for qid, qtype, question in items
        ]
    }

# Save JSON
output_path = "evaluation/dataset/questions.json"

os.makedirs(os.path.dirname(output_path), exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=4, ensure_ascii=False)

print(f"Questions saved to: {output_path}")
print(f"Total questions: {sum(len(v['questions']) for v in output.values())}")