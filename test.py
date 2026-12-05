from datasets import load_dataset
import pandas as pd
import re

# 1. Load approved dataset
ds = load_dataset("SetFit/amazon_reviews_multi_en")

print("\nOriginal Dataset:")
print(ds)

# --------------------------------------------------
# 2. Convert training split to pandas
# --------------------------------------------------

df = ds["train"].to_pandas()

print("\nOriginal shape:", df.shape)

# --------------------------------------------------
# 3. Check missing values
# --------------------------------------------------

print("\nMissing values:")
print(df.isnull().sum())

# --------------------------------------------------
# 4. Remove missing / empty reviews
# --------------------------------------------------

df = df.dropna(subset=["text"])

df["text"] = df["text"].astype(str).str.strip()

df = df[df["text"].str.len() > 0]

print("\nAfter removing empty reviews:", df.shape)

# --------------------------------------------------
# 5. Remove exact duplicate reviews
# --------------------------------------------------

before_duplicates = len(df)

df = df.drop_duplicates(subset=["text"])

after_duplicates = len(df)

print("\nDuplicate reviews removed:",
      before_duplicates - after_duplicates)

print("After duplicate removal:", df.shape)

# --------------------------------------------------
# 6. Basic text cleaning
# --------------------------------------------------

def clean_text(text):
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    # Remove leading/trailing spaces
    text = text.strip()

    return text


df["clean_text"] = df["text"].apply(clean_text)

# --------------------------------------------------
# 7. Calculate review length
# --------------------------------------------------

df["word_count"] = df["clean_text"].str.split().str.len()

# --------------------------------------------------
# 8. Remove extremely short reviews
# --------------------------------------------------

df = df[df["word_count"] >= 3]

print("\nAfter minimum length filtering:", df.shape)

# --------------------------------------------------
# 9. Dataset statistics
# --------------------------------------------------

print("\nReview length statistics:")
print(df["word_count"].describe())

# --------------------------------------------------
# 10. Sentiment distribution
# --------------------------------------------------

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

print("\nLabel text distribution:")
print(df["label_text"].value_counts())

# --------------------------------------------------
# 11. Show sample cleaned reviews
# --------------------------------------------------

print("\nSample cleaned reviews:\n")

for i in range(5):
    print(f"Review {i+1}:")
    print(df.iloc[i]["clean_text"])
    print("Label:", df.iloc[i]["label"])
    print("Label text:", df.iloc[i]["label_text"])
    print("-" * 80)

# --------------------------------------------------
# 12. Save processed dataset
# --------------------------------------------------

output_file = "amazon_reviews_multi_en_train_cleaned.csv"

df.to_csv(output_file, index=False)

print(f"\nCleaned dataset saved as: {output_file}")