import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

sample_df = df.sample(
    n=500,
    random_state=42
).reset_index(drop=True)

print("Sample size:", len(sample_df))


# ============================================================
# 2. EMBEDDINGS
# ============================================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(
    sample_df["clean_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)


# ============================================================
# 3. COSINE SIMILARITY
# ============================================================

similarity_matrix = cosine_similarity(embeddings)


# ============================================================
# 4. GROUPING PARAMETERS
# ============================================================

THRESHOLD = 0.60
MAX_GROUP_SIZE = 5


# ============================================================
# 5. COHERENT GROUPING
# ============================================================

groups = []
used = set()

for i in range(len(sample_df)):

    if i in used:
        continue

    candidate_group = [i]

    # Try adding other reviews
    for j in range(i + 1, len(sample_df)):

        if j in used:
            continue

        # Candidate must be similar to EVERY review
        # already present in the group
        is_coherent = all(
            similarity_matrix[j][k] >= THRESHOLD
            for k in candidate_group
        )

        if is_coherent:
            candidate_group.append(j)

        if len(candidate_group) >= MAX_GROUP_SIZE:
            break

    # --------------------------------------------------------
    # IMPORTANT FIX:
    # Only mark reviews as USED if a real group was created.
    # --------------------------------------------------------

    if len(candidate_group) >= 2:

        groups.append(candidate_group)

        for idx in candidate_group:
            used.add(idx)


# ============================================================
# 6. STATISTICS
# ============================================================

grouped_reviews = sum(len(g) for g in groups)
ungrouped_reviews = len(sample_df) - grouped_reviews

print("\n========== GROUPING RESULTS ==========")

print("Total groups:", len(groups))
print("Grouped reviews:", grouped_reviews)
print("Ungrouped reviews:", ungrouped_reviews)

coverage = grouped_reviews / len(sample_df) * 100

print(f"Coverage: {coverage:.2f}%")

if groups:
    group_sizes = [len(g) for g in groups]

    print(
        "Average group size:",
        round(np.mean(group_sizes), 2)
    )

    print(
        "Minimum group size:",
        min(group_sizes)
    )

    print(
        "Maximum group size:",
        max(group_sizes)
    )


# ============================================================
# 7. SHOW GROUPS
# ============================================================

print("\n========== GROUP DETAILS ==========")

for group_id, group in enumerate(groups, start=1):

    similarities = []

    for x in range(len(group)):
        for y in range(x + 1, len(group)):
            similarities.append(
                similarity_matrix[group[x]][group[y]]
            )

    min_similarity = min(similarities)
    avg_similarity = np.mean(similarities)

    print("\n" + "=" * 80)

    print(
        f"GROUP {group_id} | "
        f"Size: {len(group)} | "
        f"Min similarity: {min_similarity:.4f} | "
        f"Avg similarity: {avg_similarity:.4f}"
    )

    print("=" * 80)

    for review_number, idx in enumerate(group, start=1):

        print(
            f"\nReview {review_number}:"
        )

        print(
            sample_df.iloc[idx]["clean_text"]
        )