import pandas as pd
import time
from llama_cpp import Llama

MODEL_PATH = r"C:\Users\Anshul\Desktop\dataset\models\Phi-3-mini-4k-instruct-q4.gguf"
GROUP_FILE = r"C:\Users\Anshul\Desktop\dataset\semantic_groups_10000.csv"

print("Loading Phi-3...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Phi-3 loaded successfully!")

# Load grouped reviews
df = pd.read_csv(GROUP_FILE)

# Select Group 1
group = df.iloc[0]

print("\nGroup ID:", group["group_id"])
print("Group Size:", group["group_size"])

reviews = group["reviews"]

print("\nInput Reviews:")
print(reviews)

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

print("\nGenerating summary...")

start_time = time.time()

output = llm(
    prompt,
    max_tokens=150,
    temperature=0.0
)

end_time = time.time()

summary = output["choices"][0]["text"].strip()
inference_time = end_time - start_time

print("\n==============================")
print("GENERATED SUMMARY")
print("==============================")
print(summary)

print("\nInference Time:", round(inference_time, 2), "seconds")