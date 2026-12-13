# ScamShield: take-home challenges

Pick at least **two**. Submit through a Pull Request to the camp repository, with a short note in your README about what you changed and what you measured.

## Level 1: polish the product
- [ ] **Batch tab:** upload a CSV of posts, show a ranked table with a progress bar per row, and a download button. (Hint: `src.predict.analyze_many`.)
- [ ] **Model card tab:** show test precision / recall / F1 and the confusion matrix from `models/metrics.json`.
- [ ] **Share card:** a "Copy result" button that produces a short text summary a student can send to a friend.

## Level 2: better ML
- [ ] **Beat the leaderboard:** tune `C` for logistic regression or `max_depth` / `n_estimators` for XGBoost with `GridSearchCV` (inside the training set only!). Report CV F1 before and after.
- [ ] **New feature:** add one engineered flag to `src/features.py`, for example "salary unusually high", "all-caps title", or "free email domain (gmail/yahoo) in text". Did F1 move? Explain why or why not.
- [ ] **SHAP explanations:** use the `shap` library to show per-post explanations for the XGBoost model.
- [ ] **Error analysis:** print 10 false negatives (missed scams). What do they have in common? Write 5 lines about it.

## Level 3: real-world product
- [ ] **Go local:** collect and label 50 or more real Arabic / Syrian job posts (Telegram groups, Facebook, job sites). How does the current model do on them? What breaks?
- [ ] **Arabic support:** add a multilingual sentence-embedding model (e.g. from `sentence-transformers`) as features and compare.
- [ ] **Ship it:** make the app call the API (set `SCAMSHIELD_API_URL=http://127.0.0.1:8000`), then deploy the app to Streamlit Community Cloud or Hugging Face Spaces.
- [ ] **Browser extension idea:** sketch (or build) a tiny extension that sends the selected text on a job site to your `/predict` endpoint.

## Always
- Do not commit the raw dataset if it is large; document how to get it.
- Keep the test set untouched until the very end.
- Keep the responsible-use note in your app.
