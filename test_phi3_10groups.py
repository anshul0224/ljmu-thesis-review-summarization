import pandas as pd
import time
from llama_cpp import Llama

MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\Phi-3-mini-4k-instruct-q4.gguf"
GROUP_FILE = r"C:\Users\Anshul\Desktop\dataset\semantic_groups_10000.csv"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\phi3_10group_results.csv"

print("Loading Phi-3...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Phi-3 loaded successfully!")

df = pd.read_csv(GROUP_FILE)

# First 10 groups
groups = df.head(10)

results = []

for i, (_, group) in enumerate(groups.iterrows(), start=1):

    group_id = group["group_id"]
    group_size = group["group_size"]
    reviews = group["reviews"]

    print(f"\nProcessing group {i}/10 - Group ID: {group_id}")

    prompt = f"""<|user|>
You are an e-commerce review summarization system.

Summarize the following customer reviews into one concise, informative summary.

Requirements:
- Identify the main product aspects discussed.
- Represent the overall customer feedback accurately.
- Preserve important positive and negative opinions.
- Do not invent information.
- Do not mention information that is not supported by the reviews.
- Keep the summary concise.

Customer reviews:

{reviews}

Summary:
<|end|>
<|assistant|>
"""

    start_time = time.time()

    output = llm(
        prompt,
        max_tokens=150,
        temperature=0.0
    )

    inference_time = time.time() - start_time

    summary = output["choices"][0]["text"].strip()

    results.append({
        "group_id": group_id,
        "group_size": group_size,
        "input_reviews": reviews,
        "summary": summary,
        "inference_time_seconds": round(inference_time, 2)
    })

    print("Summary:", summary)
    print("Time:", round(inference_time, 2), "seconds")


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n==============================")
print("10-GROUP PILOT COMPLETED")
print("==============================")

print("Average inference time:",
      round(results_df["inference_time_seconds"].mean(), 2),
      "seconds")

print("Minimum inference time:",
      round(results_df["inference_time_seconds"].min(), 2),
      "seconds")

print("Maximum inference time:",
      round(results_df["inference_time_seconds"].max(), 2),
      "seconds")

print("\nResults saved to:")
print(OUTPUT_FILE)