import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import time


# =========================
# CONFIG
# =========================
INPUT_FILE = "amazon_reviews_multi_en_train_cleaned.csv"
OUTPUT_FILE = "semantic_groups_10000.csv"

N_REVIEWS = 10000
RANDOM_STATE = 42

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SIMILARITY_THRESHOLD = 0.60
N_NEIGHBORS = 20
MAX_GROUP_SIZE = 5
BATCH_SIZE = 64

# Process nearest neighbours in chunks
NEIGHBOR_CHUNK_SIZE = 500


# =========================
# 1. LOAD DATA
# =========================
print("Loading dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total reviews:", len(df))

# Random sample for controlled benchmark
df = df.sample(
    n=min(N_REVIEWS, len(df)),
    random_state=RANDOM_STATE
).reset_index(drop=True)

print("Reviews selected:", len(df))


# =========================
# 2. LOAD MODEL
# =========================
print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)

print("Model loaded.")


# =========================
# 3. CREATE EMBEDDINGS
# =========================
print("\nCreating embeddings...")

texts = df["clean_text"].astype(str).tolist()

start_time = time.time()

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    show_progress_bar=True,
    normalize_embeddings=True
)

embedding_time = time.time() - start_time

embeddings = np.asarray(
    embeddings,
    dtype=np.float32
)

print("\nEmbedding shape:", embeddings.shape)

print(
    "Embedding time:",
    round(embedding_time / 60, 2),
    "minutes"
)


# =========================
# 4. NEAREST NEIGHBOUR SEARCH
# =========================
print("\nFinding nearest neighbours...")

start_time = time.time()

nn = NearestNeighbors(
    n_neighbors=N_NEIGHBORS + 1,
    metric="cosine",
    algorithm="brute",
    n_jobs=1
)

nn.fit(embeddings)

all_distances = []
all_indices = []

total_reviews = len(embeddings)

for start_idx in range(
    0,
    total_reviews,
    NEIGHBOR_CHUNK_SIZE
):

    end_idx = min(
        start_idx + NEIGHBOR_CHUNK_SIZE,
        total_reviews
    )

    print(
        f"Processing neighbours "
        f"{start_idx + 1}-{end_idx} "
        f"of {total_reviews}"
    )

    distances_chunk, indices_chunk = nn.kneighbors(
        embeddings[start_idx:end_idx]
    )

    all_distances.append(
        distances_chunk.astype(np.float32)
    )

    all_indices.append(
        indices_chunk
    )


distances = np.vstack(all_distances)

indices = np.vstack(all_indices)

# Cosine distance → cosine similarity
similarities = 1.0 - distances

print(
    "\nNeighbour search time:",
    round(
        (time.time() - start_time) / 60,
        2
    ),
    "minutes"
)

print(
    "Neighbour matrix shape:",
    similarities.shape
)


# =========================
# 5. BUILD COHERENT GROUPS
# =========================
print("\nBuilding coherent groups...")

used = set()
groups = []

for i in range(len(df)):

    if i in used:
        continue

    candidates = []

    # Get candidate neighbours
    for j, sim in zip(
        indices[i][1:],
        similarities[i][1:]
    ):

        if sim < SIMILARITY_THRESHOLD:
            continue

        if j in used:
            continue

        candidates.append(
            (j, float(sim))
        )

    if not candidates:
        continue

    # Highest similarity first
    candidates.sort(
        key=lambda x: x[1],
        reverse=True
    )

    group = [i]

    # Add candidates while keeping
    # every pair >= threshold
    for candidate, _ in candidates:

        if len(group) >= MAX_GROUP_SIZE:
            break

        valid = True

        for member in group:

            # Find candidate in member's
            # nearest-neighbour list
            match = np.where(
                indices[member] == candidate
            )[0]

            if len(match) == 0:
                valid = False
                break

            candidate_similarity = similarities[
                member,
                match[0]
            ]

            if (
                candidate_similarity
                < SIMILARITY_THRESHOLD
            ):
                valid = False
                break

        if valid:
            group.append(candidate)

    # Keep only groups containing
    # at least 2 reviews
    if len(group) >= 2:

        pair_sims = []

        # Calculate all pairwise similarities
        for a in range(len(group)):

            for b in range(a + 1, len(group)):

                match = np.where(
                    indices[group[a]] == group[b]
                )[0]

                if len(match) > 0:

                    pair_sims.append(
                        float(
                            similarities[
                                group[a],
                                match[0]
                            ]
                        )
                    )

        if pair_sims:

            groups.append(
                {
                    "indices": group,
                    "min_similarity": min(
                        pair_sims
                    ),
                    "avg_similarity": np.mean(
                        pair_sims
                    )
                }
            )

            used.update(group)


# =========================
# 6. SAVE GROUPS
# =========================
print("\nSaving groups...")

output_rows = []

for group_id, group_info in enumerate(
    groups,
    start=1
):

    group_indices = group_info["indices"]

    reviews = (
        df.iloc[group_indices]["clean_text"]
        .tolist()
    )

    review_ids = (
        df.iloc[group_indices]["id"]
        .tolist()
    )

    output_rows.append(
        {
            "group_id": group_id,

            "group_size": len(
                group_indices
            ),

            "min_similarity": round(
                group_info[
                    "min_similarity"
                ],
                4
            ),

            "avg_similarity": round(
                group_info[
                    "avg_similarity"
                ],
                4
            ),

            "review_ids": " || ".join(
                map(str, review_ids)
            ),

            "reviews": " || ".join(
                reviews
            )
        }
    )


output_df = pd.DataFrame(
    output_rows
)

output_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# =========================
# 7. SUMMARY
# =========================
if len(output_df) > 0:

    grouped_reviews = int(
        output_df["group_size"].sum()
    )

else:

    grouped_reviews = 0


coverage = (
    grouped_reviews
    / len(df)
    * 100
)


print("\n==============================")
print("GROUPING COMPLETE")
print("==============================")

print(
    "Reviews processed:",
    len(df)
)

print(
    "Groups:",
    len(output_df)
)

print(
    "Grouped reviews:",
    grouped_reviews
)

print(
    "Ungrouped reviews:",
    len(df) - grouped_reviews
)

print(
    "Coverage:",
    round(coverage, 2),
    "%"
)


if len(output_df) > 0:

    print(
        "Average group size:",
        round(
            output_df[
                "group_size"
            ].mean(),
            2
        )
    )

    print(
        "Minimum group size:",
        output_df[
            "group_size"
        ].min()
    )

    print(
        "Maximum group size:",
        output_df[
            "group_size"
        ].max()
    )


print(
    "\nOutput:",
    OUTPUT_FILE
)