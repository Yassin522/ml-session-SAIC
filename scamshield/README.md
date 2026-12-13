# ScamShield 🛡️

**Paste a job post, find out if it is a scam, and see why.**
An end-to-end machine learning product built in the Syrian AI Community ML session: data → model → evaluation → API → app.

```
User → Streamlit app → FastAPI /predict → features + trained model → risk score + red flags → User
```

## Get the dataset
The data files are not in this repo (they are too large for GitHub). Download them once:

1. Download `fake_job_postings.csv` (about 48 MB) from Kaggle:
   [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).
   Or use the Kaggle CLI (needs a Kaggle API token in `~/.kaggle/kaggle.json`):
   ```bash
   pip install kaggle
   kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction -p data --unzip
   ```
2. Check that the file is at `data/fake_job_postings.csv`.
3. Build the class file:
   ```bash
   python scripts/prepare_data.py
   ```
   This writes `data/job_posts.csv`: duplicates removed, plus the leakage-game column `flagged_by_moderator_later`.

The trained model in `models/` is already in the repo, so the app runs without the dataset. You only need the data for the notebooks and for retraining. More about the columns in [data/README.md](data/README.md).

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/prepare_data.py     # once, after downloading the dataset (see above)
python -m src.train                # runs every experiment + selects the best (same as notebooks 02 to 06)
streamlit run app/app.py           # the product, at http://localhost:8501
```

Optional:
```bash
uvicorn api.main:app --reload      # API + interactive docs at http://127.0.0.1:8000/docs
```

## Project layout
| Path | What it is |
|---|---|
| `notebooks/01_data_exploration.ipynb` | Step 1: EDA charts and the leakage game |
| `notebooks/02` to `05_experiment_*.ipynb` | One experiment each: baseline, logistic regression, random forest, XGBoost. Each saves to `experiments/` and shows its charts |
| `notebooks/06_select_best_model.ipynb` | Compares all experiments, tests the winner once, saves it for the app |
| `src/data.py` | The one shared train/test split |
| `src/experiments.py` | `run_experiment`, `leaderboard`, `select_best` |
| `src/plots.py` | All lab charts |
| `src/features.py` | Feature engineering shared by training, app and API |
| `src/model.py` | Pipelines (TF-IDF + one-hot + scaling), threshold tuning, word explanations |
| `src/train.py` | Script version of the notebook, writes `models/metrics.json` |
| `src/predict.py` | `analyze()`: one post in, verdict out. Used by app and API |
| `app/app.py`, `app/style.css` | Streamlit product UI |
| `api/main.py` | FastAPI service: `GET /health`, `POST /predict` |

## How it works
- **Features:** TF-IDF words and word pairs from title, profile, description, requirements and benefits; one-hot job categories; flags such as *no logo*, *empty company profile*, *mentions WhatsApp/Telegram*, *talks about fees or money*.
- **Models compared:** Logistic Regression, Random Forest, XGBoost, with stratified 5-fold cross-validation and class weighting, because only about 5% of posts are scams.
- **Metric:** F1 and PR-AUC on the scam class. Accuracy is misleading here: a model that always says "real" already scores about 95%.
- **Threshold:** tuned on out-of-fold predictions for best F1. The app's Strict / Balanced / Relaxed modes move it.
- **Explanations:** rule-based red flags, plus the words that pushed the logistic-regression score up.

## Results
See `models/metrics.json` after training, or the "How the model works" tab in the app.

## Responsible use
This is a learning project trained on public English job ads from 2012 to 2014. It makes mistakes both ways: it can miss scams and it can flag honest employers. Use it as a second opinion and always verify the employer yourself.
