import pandas as pd
import time
from llama_cpp import Llama

# =========================
# Paths
# =========================
INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\selected_300_groups.csv"

MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\gemma-2-2b-it-Q4_K_M.gguf"

OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\gemma_300group_results.csv"

# =========================
# Load selected groups
# =========================
df = pd.read_csv(INPUT_FILE)

print("Groups to process:", len(df))
print("Total reviews:", df["group_size"].sum())

# =========================
# Load Gemma
# =========================
print("\nLoading Gemma 2 2B...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Gemma loaded successfully.")

# =========================
# Fixed prompt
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
        "model": "Gemma 2 2B",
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
print("GEMMA 2 2B - 300 GROUP EXPERIMENT")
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