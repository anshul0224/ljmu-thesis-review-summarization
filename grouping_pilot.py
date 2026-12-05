import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. Load cleaned dataset
# --------------------------------------------------

df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

# Only 500 reviews for pilot
sample_df = df.sample(
    n=500,
    random_state=42
).reset_index(drop=True)

print("Pilot reviews:", len(sample_df))

# --------------------------------------------------
# 2. Load embedding model
# --------------------------------------------------

print("\nLoading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")

# --------------------------------------------------
# 3. Generate embeddings
# --------------------------------------------------

print("\nGenerating embeddings...")

embeddings = model.encode(
    sample_df["clean_text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

print("Embedding shape:", embeddings.shape)

# --------------------------------------------------
# 4. Calculate similarity
# --------------------------------------------------

similarity_matrix = cosine_similarity(embeddings)

print("\nSimilarity matrix shape:",
      similarity_matrix.shape)

# --------------------------------------------------
# 5. Show most similar reviews
# --------------------------------------------------

print("\n" + "=" * 80)
print("MOST SIMILAR REVIEW PAIRS")
print("=" * 80)

pairs = []

for i in range(len(sample_df)):
    for j in range(i + 1, len(sample_df)):
        pairs.append(
            (similarity_matrix[i, j], i, j)
        )

# Highest similarity first
pairs.sort(reverse=True)

# Show top 20 pairs
for similarity, i, j in pairs[:20]:

    print("\n" + "-" * 80)
    print(f"Similarity: {similarity:.4f}")

    print("\nReview A:")
    print(sample_df.iloc[i]["clean_text"])

    print("\nReview B:")
    print(sample_df.iloc[j]["clean_text"])

    print("\nRatings:")
    print(
        f"A: {sample_df.iloc[i]['label'] + 1}-star | "
        f"B: {sample_df.iloc[j]['label'] + 1}-star"
    )

print("\nPilot completed.")