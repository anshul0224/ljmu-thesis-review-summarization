import pandas as pd

INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\phi3_10group_results.csv"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\phi3_10group_evaluation.csv"

df = pd.read_csv(INPUT_FILE)

evaluation = pd.DataFrame({
    "group_id": df["group_id"],
    "summary": df["summary"],
    "relevance": "",
    "faithfulness": "",
    "aspect_coverage": "",
    "sentiment_consistency": "",
    "comments": ""
})

evaluation.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Evaluation template created:")
print(OUTPUT_FILE)

print("\nScoring:")
print("1 = Very Poor")
print("2 = Poor")
print("3 = Acceptable")
print("4 = Good")
print("5 = Excellent")