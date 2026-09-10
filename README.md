# 6-Hospitalization-Prediction-Using-SHARE-Dataset

## Setup

Python (pinned versions, see `requirements.txt`):
```bash
pip install -r requirements.txt
```

R (required for the Step 2/3 LCA cells in `notebooks/disease_symptom_flags_tier_d.ipynb`
— not pip-installable):
```bash
brew install r
R -e 'install.packages("poLCA", repos="https://cloud.r-project.org")'
```

Data: point the notebook's Step 1 cell at the directory holding your local
SHARE `.dta` files by setting the `SHARE_W6_DATA_DIR` environment variable, or
edit `DATA_DIR` directly in that cell. The pipeline reads **Waves 5, 6 and 7**
from that one directory — Wave 5 and Wave 6 supply predictors, Wave 6 and Wave 7
supply outcomes — so all three releases must be present (the variable name is
historical, from when only Wave 6 was used). SHARE microdata is licensed and
must never be committed to this repo.

- **Shell**: `export SHARE_W6_DATA_DIR="/path/to/your/SHARE Wave 6 Data File"`
  before launching Jupyter.
- **VS Code**: create a `.env` file at the repo root (already git-ignored)
  containing `SHARE_W6_DATA_DIR=/path/to/your/SHARE Wave 6 Data File`, then
  reload the window so the Jupyter kernel picks it up. A plain shell
  `export` won't reach the kernel unless VS Code was launched from that
  same terminal session.