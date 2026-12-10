# 15.561 HW4: Finding uninsured Texans with machine learning

An outreach nonprofit can only contact some Texans. This project ranks Texans under 65 by their chance of being uninsured. It compares two ML models (logistic regression and gradient-boosted trees) against non-AI approaches, including a hand-written points rule.

The data is the Census Bureau's 2024 American Community Survey (ACS) person-level file for Texas.

**Webpage:** https://rh0123.github.io/15561-hw4-uninsured-texas/ (built from [`docs/index.html`](docs/index.html) and served by GitHub Pages).

## Reproduce everything

Requires Python 3.9 or newer and about 300 MB of disk space for the Census file.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py   # downloads the 2024 ACS PUMS Texas person file (~52 MB zip) into data/raw/
python scripts/build_site.py      # trains, evaluates and builds the webpage (~2 minutes)
python -m pytest                  # input-checking and data-split tests (~1 second, no download needed)
```

`build_site.py` regenerates every number, chart and table on the page:

| Output | What it is |
|---|---|
| `docs/results.json` | Every number used on the page |
| `docs/figures/recall_by_budget.png` | Share of uninsured reached at each outreach budget |
| `docs/figures/recall_by_group.png` | Share reached by age, income and citizenship group |
| `docs/figures/distilled_tree.png` | The trees model distilled into one small decision tree |
| `docs/index.html` | The webpage, built from `site/template.html` |

No number on the page is typed by hand: the template only holds placeholders that the script fills from the results.

All randomness (train/test split, tie-breaking, models, bootstrap) uses fixed seeds, so repeated runs give identical output.

`python scripts/run_cv_only.py` reruns only the training-data comparisons (input sets and settings). It never touches the test set.

## Data

- **Source:** U.S. Census Bureau, [2024 ACS 1-year PUMS](https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/), Texas person file `csv_ptx.zip`, plus the [2024 data dictionary](https://www2.census.gov/programs-surveys/acs/tech_docs/pums/data_dict/PUMS_Data_Dictionary_2024.csv).
- The raw files are not stored in the repository. `scripts/download_data.py` fetches them.
- **Label:** `HICOV` = 2 (no health insurance coverage).
- **Kept** (`src/data.py`):
  - people under 65;
  - not in institutions and not active-duty military (the official uninsured definition);
  - whose insurance answer was not filled in by the Census (allocation flag `FHICOVP` = 0).
- 179,200 people in 78,680 households.
- **Split:** 80/20 by household, so family members are never split between training and test.
- **Sanity check:** the weighted uninsured rate for all ages is 16.75%, versus the [published Census figure](https://www.census.gov/library/publications/2025/acs/acsbr-024.html) of 16.7%.

## Repository layout

```
data/raw/              Census download (not committed; created by download_data.py)
scripts/
  download_data.py     Downloads the Census file and data dictionary
  build_site.py        Runs everything and builds docs/
  run_cv_only.py       Training-only comparison of input sets and settings
src/
  data.py              Loads the file, applies the data choices, builds inputs
  baselines.py         Non-AI approaches: treat no one, random, lowest income, points rule
  models.py            Logistic regression and gradient-boosted trees, tuning by grouped CV
  metrics.py           Weighted precision/recall at a budget, confusion matrix, PR-AUC, MCC, Brier
  experiment.py        Split, model selection on training data, final test scoring
  failures.py          Who is caught and missed, by group
  uncertainty.py       Household bootstrap for 95% ranges
  distill.py           Distills the trees model into one small readable tree
  predict.py           Input checks and safe scoring for new data
  charts.py            Webpage charts
site/template.html     Webpage template
tests/test_predict.py  Tests for input checks and the household split
docs/                  Generated webpage, figures and results
```

## Notes

- No API keys or secrets are used.
- The webpage explains the main choices:
  - why accuracy is not the headline measure;
  - why household inputs and race/ethnicity were left out;
  - the limitations.
