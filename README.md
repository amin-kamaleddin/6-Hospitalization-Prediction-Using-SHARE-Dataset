# SHARE hospitalization risk

Python pipeline for predicting overnight hospitalization in adults aged 50 or older using the Survey of Health, Ageing and Retirement in Europe (SHARE). It links successive interviews, groups respondents by household and evaluates predictions in a later wave.

## Reproduce the analysis

[Request individual access from SHARE](https://share-eric.eu/data/become-a-user). Use the original Stata ZIP files for waves 5, 6 and 7 (release 9.0.0). Keep their original names, such as `sharew5_rel9-0-0_ALL_datasets_stata.zip`. Store all inputs and outputs outside Git.

Use Python 3.12 and Arial. On macOS, install OpenMP with `brew install libomp`. Run these commands in the repository root, adjusting both paths. Choose an empty work directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --data "$HOME/SHARE/archives" --work "$HOME/SHARE/run-01"
```

The private work directory contains `cache/` and `results/`. See `python run.py --help` for optional analyses. Run tests without survey data with `python -m unittest discover -s tests`.

Related manuscript under review.
