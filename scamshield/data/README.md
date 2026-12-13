# Data

ScamShield uses the public **EMSCAD (Employment Scam Aegean Dataset)**: about 17,880 real job ads from 2012 to 2014, of which about 866 (around 5%) were labelled fraudulent. It was published by the University of the Aegean and is mirrored on Kaggle as "Real / Fake Job Posting Prediction".

## Get it (instructor, once, before the session)
1. Download `fake_job_postings.csv` from Kaggle: search "Real / Fake Job Posting Prediction" (file name `fake_job_postings.csv`, about 48 MB).
2. Put it in this folder: `data/fake_job_postings.csv`.
3. From the project root run:
   ```bash
   python scripts/prepare_data.py
   ```
   This writes `data/job_posts.csv`, the file used in class. It removes duplicates and adds the leakage-game column `flagged_by_moderator_later`.
4. Share `job_posts.csv` with students (USB / Drive / repo) so nobody needs to download during the session.

## Columns students will meet
| Column | Meaning |
|---|---|
| title, company_profile, description, requirements, benefits | Free text of the ad |
| salary_range | e.g. `40000-50000`, often empty |
| telecommuting, has_company_logo, has_questions | 0 / 1 flags |
| employment_type, required_experience, required_education, industry, function | Categories |
| fraudulent | **Target**: 1 = scam, 0 = real |
| flagged_by_moderator_later | **Trap**: only known after a post is reported. Never use it. |

Limitations to tell students: English-only, mostly US ads, from 2012 to 2014. Scam styles change, and local (Arabic, Telegram) scams look different.
