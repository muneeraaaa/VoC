# Final structure (paste this into a README.md file for reference):
# voc-pipeline/
# ├── venv/                          (virtual environment)
# ├── data/
# │   ├── raw/                       (original scraped reviews — NEVER edit)
# │   ├── processed/                 (cleaned data files)
# │   └── incidents/                 (incident log CSV)
# ├── src/
# │   ├── collect.py                 (Phase 2: scraping logic)
# │   ├── preprocess.py              (Phase 3: cleaning logic)
# │   ├── sentiment.py               (Phase 4: sentiment analysis)
# │   ├── topics.py                  (Phase 5: topic modeling)
# │   ├── correlation.py             (Phase 6: incident correlation)
# │   └── pipeline.py                (Phase 8: full orchestration)
# ├── dashboard/
# │   └── app.py                     (Phase 7: Plotly Dash app)
# ├── logs/                          (pipeline execution logs)
# ├── requirements.txt               (all dependencies)
# └── README.md                      (project documentation)
