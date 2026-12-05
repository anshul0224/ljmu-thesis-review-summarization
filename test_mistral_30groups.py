import pandas as pd
import time
from llama_cpp import Llama

MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\mistral-7b-instruct-v0.2.Q4_K_M.gguf"
INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\selected_30_groups.csv"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\mistral_30group_results.csv"

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

df = pd.read_csv(INPUT_FILE)

results = []

prompt_template = """You are an e-commerce review summarization system.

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

for i, row in df.iterrows():

    group_id = int(row["group_id"])
    reviews = str(row["reviews"])

    prompt = prompt_template.format(REVIEWS=reviews)

    print(f"\nProcessing group {group_id} ({i+1}/30)...")

    start = time.time()

    output = llm(
        prompt,
        max_tokens=150,
        temperature=0.2,
        top_p=0.9,
        stop=["\n\n"]
    )

    inference_time = time.time() - start

    summary = output["choices"][0]["text"].strip()

    results.append({
        "group_id": group_id,
        "group_size": row["group_size"],
        "model": "Mistral 7B Instruct v0.2",
        "input_reviews": reviews,
        "summary": summary,
        "inference_time_sec": round(inference_time, 2)
    })

    print(f"Time: {inference_time:.2f} sec")
    print(f"Summary: {summary}")

result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("Mistral 30-group experiment completed!")
print("=" * 60)

print(f"Groups processed: {len(result_df)}")
print(
    f"Average inference time: "
    f"{result_df['inference_time_sec'].mean():.2f} sec/group"
)
print(
    f"Minimum: "
    f"{result_df['inference_time_sec'].min():.2f} sec"
)
print(
    f"Maximum: "
    f"{result_df['inference_time_sec'].max():.2f} sec"
)

print(f"\nSaved to:\n{OUTPUT_FILE}")