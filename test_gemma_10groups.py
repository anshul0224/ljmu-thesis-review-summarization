import pandas as pd
import time
from llama_cpp import Llama

# --------------------------------------------------
# Paths
# --------------------------------------------------

MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\gemma-2-2b-it-Q4_K_M.gguf"

INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\semantic_groups_10000.csv"

OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\gemma_10group_results.csv"


# --------------------------------------------------
# Load model
# --------------------------------------------------

print("Loading Gemma 2 2B...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Gemma loaded successfully!")


# --------------------------------------------------
# Load grouped reviews
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

# Same first 10 groups used for the Phi-3 pilot
groups = df.head(10).copy()

print(f"Groups selected: {len(groups)}")


# --------------------------------------------------
# Standard summarization prompt
# --------------------------------------------------

PROMPT_TEMPLATE = """You are an e-commerce review summarization system.

Summarize the following customer reviews into one concise,
informative summary.

Requirements:
- Identify the main product aspects discussed.
- Represent the overall customer feedback accurately.
- Preserve important positive and negative opinions.
- Do not invent information.
- Do not mention information that is not supported by the reviews.
- Keep the summary concise.

Customer reviews:

{REVIEWS}

Summary:
"""


# --------------------------------------------------
# Generate summaries
# --------------------------------------------------

results = []

for _, row in groups.iterrows():

    group_id = row["group_id"]
    reviews_text = str(row["reviews"])

    prompt = PROMPT_TEMPLATE.format(
        REVIEWS=reviews_text
    )

    print("\n" + "=" * 70)
    print(f"Processing Group {group_id}")

    start_time = time.time()

    response = llm(
        prompt,
        max_tokens=180,
        temperature=0.0,
        top_p=1.0,
        stop=["Customer reviews:"]
    )

    inference_time = time.time() - start_time

    summary = response["choices"][0]["text"].strip()

    print(f"Inference time: {inference_time:.2f} seconds")
    print(f"Summary: {summary}")

    results.append({
        "group_id": group_id,
        "model": "Gemma 2 2B Instruct Q4_K_M",
        "input_reviews": reviews_text,
        "summary": summary,
        "inference_time_sec": round(inference_time, 2)
    })


# --------------------------------------------------
# Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("Gemma 10-group pilot completed!")
print(f"Results saved to:")
print(OUTPUT_FILE)

print("\nAverage inference time:",
      round(results_df["inference_time_sec"].mean(), 2),
      "seconds/group")