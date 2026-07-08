# OULAD Model Comparison

Comparing SVM variants (linear, tuned RBF, RBF with engineered features) and boosted
tree models (CatBoost / XGBoost / LightGBM, where available) on the OULAD
(Open University Learning Analytics Dataset) to evaluate student performance prediction.

## Project structure

```
├── src/
│   ├── compare_svm_variants.py         # Runs the 3 SVM variant scripts below,
│   │                                   # aggregates results, generates comparison charts
│   ├── comparing_svm_linear_old.py     # Baseline linear SVM (C in [0.5, 1.0, 2.0])
│   ├── comparing_svm_improved.py       # Moderately tuned RBF SVM
│   ├── comparing_svm_all_features.py   # Aggressively tuned RBF SVM, all engineered features
│   └── compare_three_models.py         # Standalone: SVM Linear vs SVM (all features) vs
│                                       # boosted models, on OULAD data directly
├── comparison_outputs/                 # Generated charts, dashboard, and summary CSV
├── paper/
│   └── Research Paper.pdf
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

This project uses the [OULAD dataset](https://analyse.kmi.open.ac.uk/open-dataset).
Download the following CSVs and place them in the project root (or wherever `load_csv()`
expects them) before running any script:

- `studentInfo.csv`
- `studentAssessment.csv`
- `assessments.csv`
- `studentRegistration.csv`
- `courses.csv`
- `studentVle.csv` *(optional — enables VLE engagement features)*
- `vle.csv` *(optional)*

> Raw data files are not tracked in this repo (see `.gitignore`) — download them directly
> from the OULAD site above.

## Running

```bash
# Compare the 3 SVM variants (linear old / improved RBF / all-features RBF)
python src/compare_svm_variants.py

# Compare SVM (linear + all-features) against boosted tree models
python src/compare_three_models.py
```

Outputs (charts, dashboard, summary CSV, logs) are written to `comparison_outputs/`.

## Results

See `comparison_outputs/comparison_dashboard.html` for an interactive summary, or the
individual PNGs (`compare_accuracy_time.png`, `compare_svm_cv_time.png`,
`oulad_accuracy_only.png`, etc.) for specific comparisons between SVM variants or
between SVM and boosted models.

## Paper

Full write-up in [`paper/Research Paper.pdf`](paper/Research%20Paper.pdf).
