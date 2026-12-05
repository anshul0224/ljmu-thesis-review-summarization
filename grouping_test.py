import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Load cleaned dataset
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
# 4. Calculate cosine similarity
# --------------------------------------------------

similarity_matrix = cosine_similarity(embeddings)

# A review should not be similar to itself
np.fill_diagonal(similarity_matrix, 0)


# --------------------------------------------------
# 5. Create groups
# --------------------------------------------------

THRESHOLD = 0.60

MIN_GROUP_SIZE = 2
MAX_GROUP_SIZE = 5

visited = set()
groups = []


for i in range(len(sample_df)):

    if i in visited:
        continue

    # Find reviews similar to review i
    similar_indices = np.where(
        similarity_matrix[i] >= THRESHOLD
    )[0]

    # Sort by similarity
    similar_indices = sorted(
        similar_indices,
        key=lambda x: similarity_matrix[i, x],
        reverse=True
    )

    # Keep maximum 4 neighbours + original review
    selected = [
        i
    ] + [
        x for x in similar_indices
        if x not in visited
    ][:MAX_GROUP_SIZE - 1]

    # Only create group if enough reviews exist
    if len(selected) >= MIN_GROUP_SIZE:

        groups.append(selected)

        for idx in selected:
            visited.add(idx)


# --------------------------------------------------
# 6. Group statistics
# --------------------------------------------------

group_sizes = [
    len(group)
    for group in groups
]

print("\n" + "=" * 70)
print("GROUPING RESULTS")
print("=" * 70)

print(
    f"\nThreshold: {THRESHOLD}"
)

print(
    f"Number of groups: {len(groups)}"
)

if group_sizes:

    print(
        f"Average group size: "
        f"{np.mean(group_sizes):.2f}"
    )

    print(
        f"Minimum group size: "
        f"{min(group_sizes)}"
    )

    print(
        f"Maximum group size: "
        f"{max(group_sizes)}"
    )

    print(
        f"Reviews grouped: "
        f"{sum(group_sizes)} / {len(sample_df)}"
    )

    print(
        f"Reviews ungrouped: "
        f"{len(sample_df) - sum(group_sizes)}"
    )


# --------------------------------------------------
# 7. Display groups
# --------------------------------------------------

print("\n" + "=" * 80)
print("SEMANTIC REVIEW GROUPS")
print("=" * 80)


for group_number, group in enumerate(groups[:10], start=1):

    print("\n" + "#" * 80)

    print(
        f"GROUP {group_number} "
        f"({len(group)} reviews)"
    )

    print("#" * 80)

    for position, idx in enumerate(group, start=1):

        print(
            f"\nReview {position}"
        )

        print(
            sample_df.iloc[idx]["clean_text"]
        )

        print(
            f"Rating: "
            f"{sample_df.iloc[idx]['label'] + 1}-star"
        )

        # Similarity to first review
        if position > 1:

            similarity = similarity_matrix[
                group[0],
                idx
            ]

            print(
                f"Similarity to group anchor: "
                f"{similarity:.4f}"
            )


print("\nGrouping experiment completed.")