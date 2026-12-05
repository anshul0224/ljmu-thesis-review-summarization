import pandas as pd

INPUT_FILE = r"C:\Users\Anshul\Desktop\dataset\semantic_groups_10000.csv"

df = pd.read_csv(INPUT_FILE)

# Reproducible random selection
selected = (
    df.sample(n=30, random_state=42)
      .sort_values("group_id")
      .reset_index(drop=True)
)

selected.to_csv(
    r"C:\Users\Anshul\Desktop\dataset\selected_30_groups.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Selected groups:", len(selected))
print("Group IDs:")
print(selected["group_id"].tolist())

print("\nGroup-size distribution:")
print(selected["group_size"].value_counts().sort_index())

print("\nSaved:")
print(r"C:\Users\Anshul\Desktop\dataset\selected_30_groups.csv")