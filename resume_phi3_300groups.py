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
# Load selected 300 groups
# =========================
selected = pd.read_csv(INPUT_FILE)

# =========================
# Load already completed results
# =========================
try:
    existing = pd.read_csv(OUTPUT_FILE)
    completed_ids = set(existing["group_id"])

    print("Already completed:", len(completed_ids))
    print("Remaining:", len(selected) - len(completed_ids))

except FileNotFoundError:
    existing = pd.DataFrame()
    completed_ids = set()

    print("No previous results found.")
    print("Starting from beginning.")

# =========================
# Find remaining groups
# =========================
remaining = selected[
    ~selected["group_id"].isin(completed_ids)
].copy()

print("\nGroups remaining:", len(remaining))

if len(remaining) == 0:
    print("\nAll 300 groups are already complete!")
    exit()

# =========================
# Load Phi-3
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

new_results = []

# =========================
# Process remaining groups
# =========================
for i, (_, row) in enumerate(remaining.iterrows(), start=1):

    group_id = row["group_id"]
    reviews = str(row["reviews"])

    prompt = PROMPT.format(REVIEWS=reviews)

    print(f"\n[{i}/{len(remaining)}] Processing Group {group_id}...")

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

    new_results.append({
        "group_id": group_id,
        "model": "Phi-3 Mini 4K Instruct",
        "input_reviews": reviews,
        "summary": summary,
        "inference_time_sec": round(inference_time, 2)
    })

    print(f"Time: {inference_time:.2f} sec")
    print(f"Summary: {summary}")

    # Save after EVERY group
    current = pd.DataFrame(new_results)

    if len(existing) > 0:
        combined = pd.concat(
            [existing, current],
            ignore_index=True
        )
    else:
        combined = current

    combined.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

# =========================
# Final statistics
# =========================
final_df = pd.read_csv(OUTPUT_FILE)

print("\n==============================")
print("PHI-3 FINAL 300 GROUP STATUS")
print("==============================")

print("Groups completed:", len(final_df))
print("Groups remaining:", 300 - len(final_df))

print(
    "Average time:",
    round(final_df["inference_time_sec"].mean(), 2),
    "sec/group"
)

print(
    "Minimum:",
    round(final_df["inference_time_sec"].min(), 2),
    "sec"
)

print(
    "Maximum:",
    round(final_df["inference_time_sec"].max(), 2),
    "sec"
)

print("\nSaved to:")
print(OUTPUT_FILE)