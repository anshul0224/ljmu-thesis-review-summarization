import pandas as pd

INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\mistral_10group_results.csv"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\mistral_10group_evaluation.csv"

df = pd.read_csv(INPUT_FILE)

# Model-assisted preliminary evaluation
scores = {
    1:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
    2:  {"relevance": 4, "faithfulness": 4, "aspect_coverage": 5, "sentiment_consistency": 5},
    3:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 4, "sentiment_consistency": 5},
    4:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
    5:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
    6:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 4, "sentiment_consistency": 5},
    7:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 4, "sentiment_consistency": 5},
    8:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
    9:  {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
    10: {"relevance": 5, "faithfulness": 5, "aspect_coverage": 5, "sentiment_consistency": 5},
}

evaluation = []

for _, row in df.iterrows():

    group_id = int(row["group_id"])
    s = scores[group_id]

    overall = (
        s["relevance"]
        + s["faithfulness"]
        + s["aspect_coverage"]
        + s["sentiment_consistency"]
    ) / 4

    evaluation.append({
        "group_id": group_id,
        "model": row["model"],
        "relevance": s["relevance"],
        "faithfulness": s["faithfulness"],
        "aspect_coverage": s["aspect_coverage"],
        "sentiment_consistency": s["sentiment_consistency"],
        "overall_mean": round(overall, 2),
        "inference_time_sec": row["inference_time_sec"]
    })

eval_df = pd.DataFrame(evaluation)

eval_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nMistral evaluation completed!")
print(f"Saved to: {OUTPUT_FILE}")

print("\nAverage scores:")
print("Relevance:",
      round(eval_df["relevance"].mean(), 2))

print("Faithfulness:",
      round(eval_df["faithfulness"].mean(), 2))

print("Aspect Coverage:",
      round(eval_df["aspect_coverage"].mean(), 2))

print("Sentiment Consistency:",
      round(eval_df["sentiment_consistency"].mean(), 2))

print("Overall Quality:",
      round(eval_df["overall_mean"].mean(), 2))

print("Average Inference Time:",
      round(eval_df["inference_time_sec"].mean(), 2),
      "seconds/group")