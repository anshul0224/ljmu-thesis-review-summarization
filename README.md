# Lightweight LLMs for E-commerce Review Summarisation

Code, processed data and results for the MSc thesis *Comparative Analysis of Lightweight Large Language Models for E-commerce Review Summarisation* (Anshul Mishra, MSc Machine Learning and Artificial Intelligence, Liverpool John Moores University, 2026).

The study compares three quantised, instruction-tuned models that run locally on a laptop CPU, with no GPU and no cloud API:

- Phi-3 Mini 4K Instruct (Q4 GGUF)
- Gemma 2 2B Instruct (Q4_K_M GGUF)
- Mistral 7B Instruct v0.2 (Q4_K_M GGUF)

Each model summarised the same 300 groups of semantically similar Amazon reviews (702 reviews, 900 summaries in total) with one shared prompt and the same generation settings. Summary quality was scored on a stratified sample of 50 groups (150 summaries), and inference time was measured on all 300 groups.

## Main results

| Model | Core quality (1–5, 50 groups) | Mean time per group (300 groups) |
|---|---|---|
| Gemma 2 2B | 4.58 | 7.71 s |
| Phi-3 Mini | 4.56 | 14.60 s |
| Mistral 7B | 4.75 | 41.67 s |

Core quality is the mean of relevance, faithfulness, aspect coverage and sentiment consistency. Mistral scored highest, with significant differences on aspect coverage and sentiment consistency, but was about 5.4 times slower than Gemma. Gemma matched Phi-3 on quality while running about 1.9 times faster. Full results are in Chapter 5 of the thesis and in the three `*_outputs` folders.

## Pipeline

1. **Clean** the English training split: 200,000 → 199,372 reviews (`test.py`).
2. **Explore** the cleaned data (`eda.py`, `eda_extended.py`).
3. **Group** 10,000 sampled reviews into 1,711 groups of 2–5 similar reviews, using all-MiniLM-L6-v2 embeddings and cosine similarity ≥ 0.60 (`full_semantic_grouping.py`).
4. **Sample** 300 groups (702 reviews) as the fixed experimental set (`select_300_groups.py`).
5. **Summarise** every group with every model: 900 summaries (`run_phi3_300groups.py`, `run_gemma_300groups.py`, `mistral_300group.py`).
6. **Evaluate** quality on 50 groups stratified by group size (`prepare_evaluation.py`, `evaluation_stats.py`).
7. **Analyse** inference time and output characteristics (`model_output_analysis.py`).

## Repository contents

All scripts and CSV files are in the repository root. Generated tables (CSV), figures (PNG, 300 dpi) and text reports are in `eda_outputs/` (Chapter 4), `evaluation_outputs/` and `analysis_outputs/` (Chapter 5).

### Final pipeline scripts

| Script | What it does | Input → output |
|---|---|---|
| `test.py` | Downloads the dataset from Hugging Face, removes empty and duplicate reviews, normalises whitespace and drops reviews under 3 words | Hugging Face → `amazon_reviews_multi_en_train_cleaned.csv` (not in the repository) |
| `eda.py` | Basic dataset statistics (ratings, review length, duplicates) | cleaned CSV → console output and `amazon_reviews_multi_en_eda_summary.csv` (not in the repository) |
| `eda_extended.py` | Chapter 4 figures and tables: review length, ratings, bigrams, threshold sensitivity, group statistics | cleaned CSV + grouping files → `eda_outputs/` |
| `full_semantic_grouping.py` | Samples 10,000 reviews (seed 42), embeds them and forms groups of 2–5 similar reviews | cleaned CSV → `semantic_groups_10000.csv` |
| `select_300_groups.py` | Draws the fixed sample of 300 groups (seed 123) | `semantic_groups_10000.csv` → `selected_300_groups.csv` |
| `run_phi3_300groups.py` | Phi-3 summaries; `resume_phi3_300groups.py` continues an interrupted run | `selected_300_groups.csv` → `phi3_300group_results.csv` |
| `run_gemma_300groups.py` | Gemma summaries | `selected_300_groups.csv` → `gemma_300group_results.csv` |
| `mistral_300group.py` | Mistral summaries (resumes if the output file already exists) | `selected_300_groups.csv` → `mistral_300group_results.csv` |
| `prepare_evaluation.py` | Selects 50 of the 300 groups (seed 2026) and builds the scoring sheet, with the three summaries labelled Model A, B and C | result CSVs → `human_evaluation_50_groups.csv` |
| `evaluation_stats.py` | Descriptive statistics, Friedman tests with Kendall's W, Holm-corrected Wilcoxon tests, Figure Q1 | `ai_evaluation_50_groups.csv` → `evaluation_outputs/` |
| `model_output_analysis.py` | Inference-time statistics and tests, summary length, rule-based output checks, list of flagged outputs | result CSVs → `analysis_outputs/` |
| `environment_info.py` | Records hardware, Python and library versions and model file sizes | → `environment_info.txt` |

### Development and pilot scripts

These were used while designing the method. They are kept for transparency and are not needed to reproduce the final results.

| Script | Purpose |
|---|---|
| `grouping_pilot.py`, `grouping_test.py`, `threshold_test.py`, `coherent_grouping_test.py`, `manual_evaluation.py` | Grouping trials on a 500-review sample |
| `threshold_group_comparison.py` | Compares similarity thresholds 0.50–0.70 → `threshold_group_comparison.csv` |
| `test_phi3.py` | Single-group test of Phi-3 |
| `test_phi3_10groups.py`, `test_gemma_10groups.py`, `test_mistral_10groups.py`, `evaluate_phi3.py`, `evaluate_gemma.py`, `evaluate_mistral.py` | 10-group pilot runs and preliminary scoring |
| `run_30_groups.py`, `test_phi3_30groups.py`, `test_gemma_30groups.py`, `test_mistral_30groups.py` | 30-group pilot (`selected_30_groups.csv`) |
| `test2.py` | Quick look at another dataset (McAuley-Lab/Amazon-Reviews-2023); not used |

### Data and result files

| File | Contents |
|---|---|
| `semantic_groups_10000.csv` | All 1,711 groups formed from the 10,000-review sample |
| `selected_300_groups.csv` | The 300 experimental groups (reviews in a group are joined with ` \|\| `) |
| `phi3_300group_results.csv`, `gemma_300group_results.csv`, `mistral_300group_results.csv` | Final summaries and inference times, 300 per model |
| `ai_evaluation_50_groups.csv` | Scores (1–5) for the 150 evaluated summaries, used in the thesis |
| `human_evaluation_50_groups.csv` | The same 50 groups as an empty scoring sheet |
| `semantic_groups_5000_benchmark.csv`, `semantic_groups_5000_random_benchmark.csv` | Earlier grouping benchmarks on 5,000 reviews (not used in the final experiment) |
| `*_10group_*.csv`, `*_30group_results.csv`, `selected_30_groups.csv` | Pilot outputs |
| `semantic_group_manual_evaluation.csv` | Sheet for checking grouping quality (scores not filled in) |
| `environment_info.txt` | Machine and library versions used for the experiment |

In the evaluation files, Model A = Phi-3 Mini, Model B = Gemma 2 2B and Model C = Mistral 7B. The scores in `ai_evaluation_50_groups.csv` were assigned by an AI-assisted evaluator (Claude Opus 5.5) using the rubric in Appendix D of the thesis. No independent human scores were collected; Chapters 3 and 6 of the thesis discuss this limitation.

### Not included

- **Model files** (`models/*.gguf`, 1.7–4.4 GB each): too large for GitHub. See the download links below.
- **Raw and cleaned dataset CSVs**: the dataset is public on Hugging Face, and `test.py` recreates the cleaned file.
- **Thesis and presentation documents**: not published in this repository.

## Dataset

[SetFit/amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) on Hugging Face: the English part of the Multilingual Amazon Reviews Corpus (Keung et al., 2020). Only the training split (200,000 reviews, 1–5 stars) was used. Cleaning removed 574 exact duplicates and 54 reviews shorter than 3 words, leaving 199,372 reviews.

## Setup

### Environment used

| Item | Value |
|---|---|
| Operating system | Windows 11 |
| CPU | Intel Core i3-10110U @ 2.10 GHz (2 cores, 4 threads), no GPU |
| RAM | 7.8 GB |
| Python | 3.13.14 |
| Libraries | llama-cpp-python 0.3.36, sentence-transformers 6.1.0, torch 2.14.1, transformers 5.18.0, scikit-learn 1.9.1, pandas 3.0.3, numpy 2.5.0, scipy 1.18.1, matplotlib 3.11.2 |

### Install the packages

```
pip install pandas numpy scipy scikit-learn matplotlib datasets sentence-transformers llama-cpp-python psutil
```

`llama-cpp-python` is usually compiled during installation, which needs a C/C++ compiler (on Windows, Visual Studio Build Tools). See the [llama-cpp-python documentation](https://github.com/abetlen/llama-cpp-python) if the installation fails.

### Download the models

Create a `models` folder in the repository root and put these three files in it:

| Model | File | Hugging Face repository |
|---|---|---|
| Phi-3 Mini 4K Instruct | `Phi-3-mini-4k-instruct-q4.gguf` | [microsoft/Phi-3-mini-4k-instruct-gguf](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf) |
| Gemma 2 2B Instruct | `gemma-2-2b-it-Q4_K_M.gguf` | [bartowski/gemma-2-2b-it-GGUF](https://huggingface.co/bartowski/gemma-2-2b-it-GGUF) |
| Mistral 7B Instruct v0.2 | `mistral-7b-instruct-v0.2.Q4_K_M.gguf` | [TheBloke/Mistral-7B-Instruct-v0.2-GGUF](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GGUF) |

Hugging Face lists these files as 2.39, 1.71 and 4.37 GB. The thesis reports the same files in binary units: 2.23, 1.59 and 4.07 GB.

### Set the paths

`select_300_groups.py`, the three generation scripts, `resume_phi3_300groups.py`, `prepare_evaluation.py` and the pilot scripts use the absolute path `C:\Users\Anshul\Desktop\dataset`, the folder this repository was created from. Change that path near the top of each script (`INPUT_FILE`, `MODEL_PATH`, `OUTPUT_FILE`, `BASE_DIR` and similar) to your copy of the repository. The other scripts use plain file names or their own folder, so run them from the repository root.

## Running the pipeline

From the repository root, in this order:

```
python test.py
python eda.py
python full_semantic_grouping.py
python select_300_groups.py
python eda_extended.py
python run_phi3_300groups.py
python run_gemma_300groups.py
python mistral_300group.py
python prepare_evaluation.py
python evaluation_stats.py --file ai_evaluation_50_groups.csv
python model_output_analysis.py
```

- To check the reported statistics without re-running the models, only the last two commands are needed: the summaries, inference times and scores are already in the repository.
- Re-running the earlier steps overwrites the CSV files in the repository. The exception is `mistral_300group.py`, which skips groups already saved in `mistral_300group_results.csv`; delete or rename that file first to regenerate the Mistral summaries. `prepare_evaluation.py` only rebuilds the empty scoring sheet.
- `evaluation_stats.py` reads `human_evaluation_50_groups.csv` by default, which has no scores, so pass `--file ai_evaluation_50_groups.csv`.
- `model_output_analysis.py --semantic` adds an embedding-similarity check between each summary and its reviews (needs sentence-transformers).
- On the test machine, generation took roughly 40 minutes for Gemma, 75 minutes for Phi-3 and 3.5 hours for Mistral (inference time only).

## Generation settings

All three models used the same raw prompt (no model-specific chat template) and the same llama-cpp-python settings:

| Setting | Value |
|---|---|
| `max_tokens` | 150 |
| `temperature` | 0.2 |
| `top_p` | 0.9 |
| `n_ctx` | 2048 |
| `n_threads` | 6 |
| `stop` | `["\n\n"]` |

No random seed was fixed, so re-running the models gives slightly different summaries. Inference times depend on the hardware.

<details>
<summary>Prompt</summary>

```text
You are an e-commerce review summarization system.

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
```

</details>

## Reference

Mishra, A. (2026) *Comparative Analysis of Lightweight Large Language Models for E-commerce Review Summarisation*. MSc thesis, Liverpool John Moores University.

Dataset: Keung, P., Lu, Y., Szarvas, G. and Smith, N.A. (2020) 'The Multilingual Amazon Reviews Corpus', in *Proceedings of EMNLP 2020*, pp. 4563–4568.
