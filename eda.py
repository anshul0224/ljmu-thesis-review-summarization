import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned training dataset
df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

print("=" * 70)
print("DATASET OVERVIEW")
print("=" * 70)

print("Rows:", len(df))
print("Columns:", df.columns.tolist())

# --------------------------------------------------
# 1. Rating distribution
# --------------------------------------------------

print("\nRating distribution:")

rating_distribution = (
    df["label"]
    .value_counts()
    .sort_index()
)

for label, count in rating_distribution.items():
    print(f"{label} -> {label + 1}-star: {count}")

# --------------------------------------------------
# 2. Review length statistics
# --------------------------------------------------

print("\nReview length statistics:")
print(df["word_count"].describe())

# --------------------------------------------------
# 3. Length categories
# --------------------------------------------------

def length_category(words):
    if words <= 20:
        return "Short"
    elif words <= 50:
        return "Medium"
    else:
        return "Long"


df["length_category"] = df["word_count"].apply(length_category)

print("\nReview length categories:")
print(df["length_category"].value_counts())

# --------------------------------------------------
# 4. Rating vs review length
# --------------------------------------------------

print("\nAverage review length by rating:")

avg_length = (
    df.groupby("label")["word_count"]
    .mean()
)

for label, avg in avg_length.items():
    print(
        f"{label + 1}-star: {avg:.2f} words"
    )

# --------------------------------------------------
# 5. Very long reviews
# --------------------------------------------------

print("\nReviews longer than 200 words:",
      (df["word_count"] > 200).sum())

print("Reviews longer than 500 words:",
      (df["word_count"] > 500).sum())

# --------------------------------------------------
# 6. Duplicate check after preprocessing
# --------------------------------------------------

print("\nDuplicate check:")
print("Duplicate texts:", df["clean_text"].duplicated().sum())
print("Duplicate IDs:", df["id"].duplicated().sum())

# --------------------------------------------------
# 7. Missing values
# --------------------------------------------------

print("\nMissing values:")
print(df.isnull().sum())

# --------------------------------------------------
# 8. Sample from each rating
# --------------------------------------------------

print("\nSample reviews by rating:")

for label in range(5):

    sample = df[df["label"] == label].sample(
        2,
        random_state=42
    )

    print("\n" + "=" * 70)
    print(f"{label + 1}-STAR REVIEWS")
    print("=" * 70)

    for _, row in sample.iterrows():

        print("\nReview:")
        print(row["clean_text"])

# --------------------------------------------------
# 9. Save EDA summary
# --------------------------------------------------

summary = pd.DataFrame({
    "rating": [1, 2, 3, 4, 5],
    "count": [
        (df["label"] == 0).sum(),
        (df["label"] == 1).sum(),
        (df["label"] == 2).sum(),
        (df["label"] == 3).sum(),
        (df["label"] == 4).sum()
    ]
})

summary.to_csv(
    "amazon_reviews_multi_en_eda_summary.csv",
    index=False
)

print("\nEDA summary saved.")