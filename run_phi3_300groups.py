import pandas as pd
import time
from llama_cpp import Llama

# =========================
# Paths
# =========================
INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\selected_300_groups.csv"
MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\Phi-3-mini-4k-instruct-q4.gguf"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\phi3_300group_results.csv"

# =========================
# Load selected groups
# =========================
df = pd.read_csv(INPUT_FILE)

print("Groups to process:", len(df))
print("Total reviews:", df["group_size"].sum())

# =========================
# Load model
# =========================
print("\nLoading Phi-3...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Phi-3 loaded successfully.")

# =========================
# Prompt
# =========================
PROMPT = """You are an e-commerce review summarization system.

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

results = []

# =========================
# Run inference
# =========================
for i, row in df.iterrows():

    group_id = row["group_id"]

    # CSV stores the reviews together
    reviews = str(row["reviews"])

    prompt = PROMPT.format(REVIEWS=reviews)

    print(f"\n[{i+1}/300] Processing Group {group_id}...")

    start_time = time.time()

    output = llm(
        prompt,
        max_tokens=150,
        temperature=0.2,
        top_p=0.9,
        stop=["\n\n"]
    )

    inference_time = time.time() - start_time

    summary = output["choices"][0]["text"].strip()

    results.append({
        "group_id": group_id,
        "model": "Phi-3 Mini 4K Instruct",
        "input_reviews": reviews,
        "summary": summary,
        "inference_time_sec": round(inference_time, 2)
    })

    print(f"Time: {inference_time:.2f} sec")
    print(f"Summary: {summary}")

    # Save progress after every group
    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

# =========================
# Final statistics
# =========================
results_df = pd.DataFrame(results)

print("\n==============================")
print("Phi-3 300 GROUP EXPERIMENT")
print("==============================")

print("Groups processed:", len(results_df))
print(
    "Average:",
    round(results_df["inference_time_sec"].mean(), 2),
    "sec/group"
)
print(
    "Minimum:",
    round(results_df["inference_time_sec"].min(), 2),
    "sec"
)
print(
    "Maximum:",
    round(results_df["inference_time_sec"].max(), 2),
    "sec"
)

print("\nSaved to:")
print(OUTPUT_FILE)