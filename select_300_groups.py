import pandas as pd

INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\semantic_groups_10000.csv"
OUTPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\selected_300_groups.csv"

df = pd.read_csv(INPUT_FILE)

selected = (
    df.sample(n=300, random_state=123)
      .sort_values("group_id")
      .reset_index(drop=True)
)

selected.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Selected groups:", len(selected))
print("Total reviews:", selected["group_size"].sum())

print("\nGroup-size distribution:")
print(selected["group_size"].value_counts().sort_index())

print("\nFirst 20 group IDs:")
print(selected["group_id"].head(20).tolist())

print("\nSaved to:")
print(OUTPUT_FILE)