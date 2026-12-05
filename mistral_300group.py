import os
import time
import pandas as pd
from llama_cpp import Llama

# =========================================================
# 1. PATHS
# =========================================================

BASE_DIR = r"C:\Users\Anshul\Desktop\dataset"

GROUP_FILE = os.path.join(
    BASE_DIR,
    "selected_300_groups.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "mistral-7b-instruct-v0.2.Q4_K_M.gguf"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR,
    "mistral_300group_results.csv"
)

# =========================================================
# 2. LOAD SAME 300 GROUPS
# =========================================================

groups_df = pd.read_csv(GROUP_FILE)

print("Total selected groups:", groups_df["group_id"].nunique())

print("\nColumns found:")
print(groups_df.columns.tolist())

# =========================================================
# 3. PROMPT
# =========================================================

PROMPT_TEMPLATE = """You are an e-commerce review summarization system.

Summarize the following customer reviews into one concise,
informative summary.

Requirements:
- Identify the main product aspects discussed.
- Represent the overall customer feedback accurately.
- Preserve important positive and negative opinions.
- Do not invent information.
- Do not mention information that is not supported by the reviews.
- Keep the summary concise.

Customer reviews:

{REVIEWS}

Summary:
"""

# =========================================================
# 4. LOAD MODEL
# =========================================================

print("\nLoading Mistral 7B...")

llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=2048,
    n_threads=6,
    verbose=False
)

print("Model loaded successfully.")

# =========================================================
# 5. LOAD EXISTING RESULTS IF ANY
# =========================================================

if os.path.exists(OUTPUT_FILE):

    results_df = pd.read_csv(OUTPUT_FILE)

    completed_ids = set(
        results_df["group_id"].astype(int).tolist()
    )

    print(
        f"\nExisting results found: "
        f"{len(completed_ids)}"
    )

    print(
        "Remaining groups:",
        300 - len(completed_ids)
    )

else:

    results_df = pd.DataFrame(
        columns=[
            "group_id",
            "model",
            "input_reviews",
            "summary",
            "inference_time_sec"
        ]
    )

    completed_ids = set()

    print("\nNo previous results found.")
    print("Starting from Group 1.")

# =========================================================
# 6. IDENTIFY REMAINING GROUPS
# =========================================================

results = results_df.to_dict("records")

remaining_groups = [
    gid
    for gid in sorted(groups_df["group_id"].unique())
    if int(gid) not in completed_ids
]

print("\nGroups remaining:", len(remaining_groups))

# =========================================================
# 7. RUN REMAINING GROUPS
# =========================================================

if len(remaining_groups) == 0:

    print("\n======================================")
    print("ALL 300 GROUPS ARE ALREADY COMPLETE")
    print("======================================")

else:

    for i, group_id in enumerate(
        remaining_groups,
        start=1
    ):

        # -------------------------------------------------
        # Get current group
        # -------------------------------------------------

        group = groups_df[
            groups_df["group_id"] == group_id
        ]

        # -------------------------------------------------
        # IMPORTANT:
        # `selected_300_groups.csv` already stores all
        # grouped reviews inside the `reviews` column.
        # -------------------------------------------------

        review_text = str(
            group["reviews"].iloc[0]
        )

        group_size = int(
            group["group_size"].iloc[0]
        )

        # -------------------------------------------------
        # Create prompt
        # -------------------------------------------------

        prompt = PROMPT_TEMPLATE.format(
            REVIEWS=review_text
        )

        print(
            f"\n[{i}/{len(remaining_groups)}] "
            f"Group {group_id} "
            f"({group_size} reviews)"
        )

        start_time = time.time()

        try:

            # -------------------------------------------------
            # Generate summary
            # -------------------------------------------------

            output = llm(
                prompt,
                max_tokens=150,
                temperature=0.2,
                top_p=0.9,
                stop=["\n\n"]
            )

            summary = (
                output["choices"][0]["text"]
                .strip()
            )

            elapsed = time.time() - start_time

            # -------------------------------------------------
            # Store result
            # -------------------------------------------------

            results.append({
                "group_id": int(group_id),
                "model": "Mistral-7B-Instruct-v0.2",
                "input_reviews": review_text,
                "summary": summary,
                "inference_time_sec": round(
                    elapsed,
                    2
                )
            })

            print(
                f"Time: {elapsed:.2f} sec"
            )

            print(
                f"Summary: {summary[:200]}"
            )

        except Exception as e:

            print(
                f"ERROR in Group {group_id}: {e}"
            )

            continue

        # -------------------------------------------------
        # SAVE AFTER EVERY GROUP
        # -------------------------------------------------

        pd.DataFrame(results).to_csv(
            OUTPUT_FILE,
            index=False
        )

        print("Saved progress.")

    # =====================================================
    # 8. FINAL STATUS
    # =====================================================

    final_df = pd.DataFrame(results)

    completed = (
        final_df["group_id"]
        .nunique()
    )

    print("\n======================================")
    print("MISTRAL RUN STATUS")
    print("======================================")

    print(
        "Groups completed:",
        completed
    )

    print(
        "Groups remaining:",
        300 - completed
    )

    if completed > 0:

        print(
            "Average time:",
            round(
                final_df[
                    "inference_time_sec"
                ].mean(),
                2
            ),
            "sec/group"
        )

        print(
            "Minimum:",
            round(
                final_df[
                    "inference_time_sec"
                ].min(),
                2
            ),
            "sec"
        )

        print(
            "Maximum:",
            round(
                final_df[
                    "inference_time_sec"
                ].max(),
                2
            ),
            "sec"
        )

    print("\nOutput file:")
    print(OUTPUT_FILE)