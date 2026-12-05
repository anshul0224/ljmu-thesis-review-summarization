import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. Load cleaned dataset
# --------------------------------------------------

df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

# Same pilot sample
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

print("Model loaded.")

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
# 4. Cosine similarity
# --------------------------------------------------

similarity_matrix = cosine_similarity(embeddings)

# Remove self-similarity
np.fill_diagonal(similarity_matrix, 0)

# --------------------------------------------------
# 5. Test different thresholds
# --------------------------------------------------

thresholds = [
    0.60,
    0.65,
    0.70,
    0.75,
    0.80
]

print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS")
print("=" * 70)

for threshold in thresholds:

    # Count similar pairs
    pair_count = np.sum(
        similarity_matrix >= threshold
    ) // 2

    # Number of reviews having at least
    # one similar review
    reviews_with_match = np.sum(
        np.any(
            similarity_matrix >= threshold,
            axis=1
        )
    )

    print(
        f"\nThreshold: {threshold:.2f}"
    )

    print(
        f"Similar review pairs: {pair_count}"
    )

    print(
        f"Reviews having a match: "
        f"{reviews_with_match}/500"
    )

# --------------------------------------------------
# 6. Show candidate pairs at each threshold
# --------------------------------------------------

for threshold in thresholds:

    print("\n" + "=" * 80)
    print(
        f"TOP PAIRS ABOVE THRESHOLD {threshold:.2f}"
    )
    print("=" * 80)

    pairs = []

    for i in range(len(sample_df)):

        for j in range(i + 1, len(sample_df)):

            score = similarity_matrix[i, j]

            if score >= threshold:

                pairs.append(
                    (score, i, j)
                )

    pairs.sort(reverse=True)

    # Only show top 5
    for score, i, j in pairs[:5]:

        print("\n" + "-" * 80)

        print(
            f"Similarity: {score:.4f}"
        )

        print("\nReview A:")
        print(
            sample_df.iloc[i]["clean_text"]
        )

        print("\nReview B:")
        print(
            sample_df.iloc[j]["clean_text"]
        )

        print("\nRatings:")

        print(
            f"A: {sample_df.iloc[i]['label'] + 1}-star | "
            f"B: {sample_df.iloc[j]['label'] + 1}-star"
        )

print("\nThreshold experiment completed.")