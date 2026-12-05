import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv("amazon_reviews_multi_en_train_cleaned.csv")

# Same 500-review pilot sample
sample_df = df.sample(n=500, random_state=42).reset_index(drop=True)

print("Sample size:", len(sample_df))


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embeddings = model.encode(
    sample_df["clean_text"].tolist(),
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Embedding shape:", embeddings.shape)


# ============================================================
# 3. COSINE SIMILARITY MATRIX
# ============================================================

similarity_matrix = cosine_similarity(embeddings)


# ============================================================
# 4. COHERENT GROUPING
# ============================================================

THRESHOLD = 0.60
MAX_GROUP_SIZE = 5

groups = []
used = set()

for i in range(len(sample_df)):

    if i in used:
        continue

    group = [i]
    used.add(i)

    for j in range(i + 1, len(sample_df)):

        if j in used:
            continue

        # Check similarity with EVERY review already in group
        is_coherent = all(
            similarity_matrix[j][k] >= THRESHOLD
            for k in group
        )

        if is_coherent:
            group.append(j)
            used.add(j)

        if len(group) >= MAX_GROUP_SIZE:
            break

    # Only keep groups containing at least 2 reviews
    if len(group) >= 2:
        groups.append(group)

print("\nTotal groups:", len(groups))
print("Grouped reviews:", sum(len(g) for g in groups))
print("Ungrouped reviews:", len(sample_df) - sum(len(g) for g in groups))


# ============================================================
# 5. CALCULATE GROUP SIMILARITY
# ============================================================

def calculate_group_similarity(group):

    similarities = []

    for i in range(len(group)):
        for j in range(i + 1, len(group)):
            similarities.append(
                similarity_matrix[group[i]][group[j]]
            )

    return min(similarities), np.mean(similarities)


# ============================================================
# 6. CREATE MANUAL EVALUATION DATA
# ============================================================

evaluation_rows = []

for group_id, group in enumerate(groups, start=1):

    min_similarity, avg_similarity = calculate_group_similarity(group)

    row = {
        "group_id": group_id,
        "group_size": len(group),
        "min_similarity": round(min_similarity, 4),
        "avg_similarity": round(avg_similarity, 4),
    }

    # Add review columns
    for idx in range(MAX_GROUP_SIZE):

        if idx < len(group):
            review_index = group[idx]
            row[f"review_{idx + 1}"] = sample_df.iloc[
                review_index
            ]["clean_text"]
        else:
            row[f"review_{idx + 1}"] = ""

    # Manual evaluation columns
    row["topic_coherence"] = ""
    row["context_coherence"] = ""
    row["summarization_usefulness"] = ""
    row["overall_score"] = ""
    row["notes"] = ""

    evaluation_rows.append(row)


# ============================================================
# 7. SAVE CSV
# ============================================================

evaluation_df = pd.DataFrame(evaluation_rows)

output_file = "semantic_group_manual_evaluation.csv"

evaluation_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nEvaluation file created:")
print(output_file)

print("\nGroups available for manual evaluation:", len(evaluation_df))