# 6-Hospitalization-Prediction-Using-SHARE-Dataset

## Setup

Python (pinned versions, see `requirements.txt`):
```bash
pip install -r requirements.txt
```

R (required for the Step 2/3 LCA cells in `trials/disease_symptom_flags_tier_d.ipynb`
— not pip-installable):
```bash
brew install r
R -e 'install.packages("poLCA", repos="https://cloud.r-project.org")'
```

Data: point the notebook's Step 1 cell at your local SHARE Wave 6 `.dta` files
by setting the `SHARE_W6_DATA_DIR` environment variable, or edit `DATA_DIR`
directly in that cell. SHARE microdata is licensed and must never be
committed to this repo.

- **Shell**: `export SHARE_W6_DATA_DIR="/path/to/your/SHARE Wave 6 Data File"`
  before launching Jupyter.
- **VS Code**: create a `.env` file at the repo root (already git-ignored)
  containing `SHARE_W6_DATA_DIR=/path/to/your/SHARE Wave 6 Data File`, then
  reload the window so the Jupyter kernel picks it up. A plain shell
  `export` won't reach the kernel unless VS Code was launched from that
  same terminal session.