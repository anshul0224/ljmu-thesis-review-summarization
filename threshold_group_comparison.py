import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

sample_df = df.sample(
    n=500,
    random_state=42
).reset_index(drop=True)

print("Pilot reviews:", len(sample_df))


# --------------------------------------------------
# 2. Load embedding model
# --------------------------------------------------

print("\nLoading model...")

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
# 4. Similarity matrix
# --------------------------------------------------

similarity_matrix = cosine_similarity(embeddings)

np.fill_diagonal(similarity_matrix, 0)


# --------------------------------------------------
# 5. Grouping function
# --------------------------------------------------

def create_groups(similarity_matrix, threshold):

    visited = set()
    groups = []

    for i in range(len(similarity_matrix)):

        if i in visited:
            continue

        similar_indices = np.where(
            similarity_matrix[i] >= threshold
        )[0]

        similar_indices = sorted(
            similar_indices,
            key=lambda x: similarity_matrix[i, x],
            reverse=True
        )

        # Maximum 5 reviews per group
        selected = [i]

        for idx in similar_indices:

            if idx not in visited:

                selected.append(idx)

            if len(selected) == 5:
                break

        # Create only groups with >=2 reviews
        if len(selected) >= 2:

            groups.append(selected)

            for idx in selected:
                visited.add(idx)

    return groups


# --------------------------------------------------
# 6. Test thresholds
# --------------------------------------------------

thresholds = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70
]

results = []


print("\n" + "=" * 80)
print("THRESHOLD COMPARISON")
print("=" * 80)


for threshold in thresholds:

    groups = create_groups(
        similarity_matrix,
        threshold
    )

    group_sizes = [
        len(group)
        for group in groups
    ]

    grouped_reviews = sum(group_sizes)

    ungrouped_reviews = (
        len(sample_df) - grouped_reviews
    )

    if group_sizes:

        average_size = np.mean(group_sizes)
        max_size = max(group_sizes)
        min_size = min(group_sizes)

    else:

        average_size = 0
        max_size = 0
        min_size = 0

    coverage = (
        grouped_reviews /
        len(sample_df)
    ) * 100

    results.append({
        "threshold": threshold,
        "groups": len(groups),
        "grouped_reviews": grouped_reviews,
        "ungrouped_reviews": ungrouped_reviews,
        "coverage_percent": coverage,
        "average_group_size": average_size,
        "min_group_size": min_size,
        "max_group_size": max_size
    })


# --------------------------------------------------
# 7. Display results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

results_df.to_csv(
    "threshold_group_comparison.csv",
    index=False
)

print(
    "\nResults saved to "
    "threshold_group_comparison.csv"
)


# --------------------------------------------------
# 9. Show groups for each threshold
# --------------------------------------------------

for threshold in thresholds:

    groups = create_groups(
        similarity_matrix,
        threshold
    )

    print("\n" + "=" * 80)

    print(
        f"THRESHOLD = {threshold}"
    )

    print("=" * 80)

    for group_number, group in enumerate(
        groups[:5],
        start=1
    ):

        print(
            f"\nGroup {group_number} "
            f"({len(group)} reviews)"
        )

        for idx in group:

            print(
                "-",
                sample_df.iloc[idx]["clean_text"]
            )


print(
    "\nThreshold comparison completed."
)