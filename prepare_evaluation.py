import pandas as pd
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(r"C:\Users\Anshul\Desktop\dataset")

GROUP_FILE = BASE_DIR / "selected_300_groups.csv"
PHI_FILE = BASE_DIR / "phi3_300group_results.csv"
GEMMA_FILE = BASE_DIR / "gemma_300group_results.csv"
MISTRAL_FILE = BASE_DIR / "mistral_300group_results.csv"

OUTPUT_FILE = BASE_DIR / "human_evaluation_50_groups.csv"

N_GROUPS = 50
RANDOM_STATE = 2026


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING DATA")
print("=" * 60)

groups = pd.read_csv(GROUP_FILE)
phi = pd.read_csv(PHI_FILE)
gemma = pd.read_csv(GEMMA_FILE)
mistral = pd.read_csv(MISTRAL_FILE)

print(f"Selected groups : {len(groups)}")
print(f"Phi-3 results   : {len(phi)}")
print(f"Gemma results   : {len(gemma)}")
print(f"Mistral results : {len(mistral)}")


# ============================================================
# BASIC VALIDATION
# ============================================================

assert len(groups) == 300, \
    f"Expected 300 groups, found {len(groups)}"

assert len(phi) == 300, \
    f"Expected 300 Phi-3 results, found {len(phi)}"

assert len(gemma) == 300, \
    f"Expected 300 Gemma results, found {len(gemma)}"

assert len(mistral) == 300, \
    f"Expected 300 Mistral results, found {len(mistral)}"


# Convert group IDs to integers for safe comparison
groups["group_id"] = groups["group_id"].astype(int)
phi["group_id"] = phi["group_id"].astype(int)
gemma["group_id"] = gemma["group_id"].astype(int)
mistral["group_id"] = mistral["group_id"].astype(int)


# ============================================================
# CHECK SAME GROUPS
# ============================================================

group_ids = set(groups["group_id"])

phi_ids = set(phi["group_id"])
gemma_ids = set(gemma["group_id"])
mistral_ids = set(mistral["group_id"])

assert group_ids == phi_ids, "Phi-3 group IDs do not match!"
assert group_ids == gemma_ids, "Gemma group IDs do not match!"
assert group_ids == mistral_ids, "Mistral group IDs do not match!"

print("\nAll three models contain the same 300 groups.")


# ============================================================
# STRATIFIED SELECTION OF 50 GROUPS
# ============================================================

print("\nSelecting 50 evaluation groups...")

# Group-size distribution in the 300-group experiment
print("\nOriginal group-size distribution:")
print(groups["group_size"].value_counts().sort_index())


# We want approximately 50/300 of each group-size category.
# Select proportionally, while ensuring every category is represented.

size_counts = groups["group_size"].value_counts().sort_index()

target_counts = {}

remaining = N_GROUPS

for size, count in size_counts.items():

    target = round(count / len(groups) * N_GROUPS)

    # Keep at least one group from every size category
    target = max(1, target)

    target_counts[size] = target


# Adjust total to exactly 50
difference = N_GROUPS - sum(target_counts.values())

if difference != 0:

    # Add/remove from largest category
    largest_size = size_counts.idxmax()
    target_counts[largest_size] += difference


print("\nTarget evaluation groups:")
for size in sorted(target_counts):
    print(
        f"Group size {size}: "
        f"{target_counts[size]} groups"
    )

assert sum(target_counts.values()) == N_GROUPS


# Sample within each group-size category
selected_parts = []

for size in sorted(target_counts):

    n = target_counts[size]

    subset = groups[groups["group_size"] == size]

    selected = subset.sample(
        n=n,
        random_state=RANDOM_STATE + int(size)
    )

    selected_parts.append(selected)


selected_groups = (
    pd.concat(selected_parts)
    .sort_values("group_id")
    .reset_index(drop=True)
)


assert len(selected_groups) == 50
assert selected_groups["group_id"].nunique() == 50


print("\nSelected 50 group IDs:")
print(selected_groups["group_id"].tolist())


# ============================================================
# PREPARE MODEL SUMMARIES
# ============================================================

phi_selected = phi[
    ["group_id", "summary", "inference_time_sec"]
].copy()

gemma_selected = gemma[
    ["group_id", "summary", "inference_time_sec"]
].copy()

mistral_selected = mistral[
    ["group_id", "summary", "inference_time_sec"]
].copy()


phi_selected = phi_selected.rename(
    columns={
        "summary": "model_a_summary",
        "inference_time_sec": "model_a_time_sec"
    }
)

gemma_selected = gemma_selected.rename(
    columns={
        "summary": "model_b_summary",
        "inference_time_sec": "model_b_time_sec"
    }
)

mistral_selected = mistral_selected.rename(
    columns={
        "summary": "model_c_summary",
        "inference_time_sec": "model_c_time_sec"
    }
)


# ============================================================
# MERGE
# ============================================================

evaluation = selected_groups[
    [
        "group_id",
        "group_size",
        "min_similarity",
        "avg_similarity",
        "reviews"
    ]
].copy()

evaluation = evaluation.rename(
    columns={
        "reviews": "input_reviews"
    }
)

evaluation = evaluation.merge(
    phi_selected,
    on="group_id",
    how="left"
)

evaluation = evaluation.merge(
    gemma_selected,
    on="group_id",
    how="left"
)

evaluation = evaluation.merge(
    mistral_selected,
    on="group_id",
    how="left"
)


# ============================================================
# VERIFY NO MISSING SUMMARIES
# ============================================================

summary_columns = [
    "model_a_summary",
    "model_b_summary",
    "model_c_summary"
]

for col in summary_columns:

    missing = evaluation[col].isna().sum()

    assert missing == 0, \
        f"{missing} summaries missing in {col}"


# ============================================================
# BLIND MODEL NAMES
# ============================================================

evaluation["model_a_name"] = "Model A"
evaluation["model_b_name"] = "Model B"
evaluation["model_c_name"] = "Model C"


# ============================================================
# ADD HUMAN EVALUATION COLUMNS
# ============================================================

metrics = [
    "relevance",
    "faithfulness",
    "aspect_coverage",
    "sentiment_consistency",
    "readability"
]

for model in ["a", "b", "c"]:

    for metric in metrics:

        evaluation[
            f"model_{model}_{metric}"
        ] = ""


# ============================================================
# FINAL COLUMN ORDER
# ============================================================

columns = [
    "group_id",
    "group_size",
    "min_similarity",
    "avg_similarity",
    "input_reviews",

    "model_a_name",
    "model_a_summary",
    "model_a_time_sec",

    "model_b_name",
    "model_b_summary",
    "model_b_time_sec",

    "model_c_name",
    "model_c_summary",
    "model_c_time_sec",
]

for model in ["a", "b", "c"]:

    for metric in metrics:

        columns.append(
            f"model_{model}_{metric}"
        )


evaluation = evaluation[columns]


# ============================================================
# SAVE
# ============================================================

evaluation.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION FILE CREATED")
print("=" * 60)

print(f"Rows: {len(evaluation)}")
print(f"Output: {OUTPUT_FILE}")

print("\nGroup-size distribution:")
print(
    evaluation["group_size"]
    .value_counts()
    .sort_index()
)

print("\nModel mapping:")
print("Model A = Phi-3 Mini 4K Instruct")
print("Model B = Gemma 2 2B")
print("Model C = Mistral 7B Instruct v0.2")

print("\nReady for human evaluation.")