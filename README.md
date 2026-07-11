# SML-dicoding-digdaya

Experimentation repository for Dicoding MSML final assignment by Michael Dimas Chrispradipta.

## Dataset

This project uses the Breast Cancer Wisconsin Diagnostic dataset from scikit-learn/UCI. The raw CSV is stored in `breast_cancer_raw/breast_cancer_raw.csv`. The task is binary classification: `benign=0` and `malignant=1`.

## Notebook Workflow

`Eksperimen_Michael_Dimas_Chrispradipta.ipynb` follows the required template:

1. Perkenalan Dataset
2. Import Library
3. Memuat Dataset
4. Exploratory Data Analysis
5. Data Preprocessing

The notebook loads the raw dataset, performs EDA, cleans columns, validates missing values and duplicates, encodes the target, performs stratified train/test split, scales features with `StandardScaler`, and writes processed CSV outputs.

## Automation

Run:

```bash
python -m pip install -r requirements.txt
python preprocessing/automate_Michael_Dimas_Chrispradipta.py
```

Expected outputs:

- `breast_cancer_preprocessing/breast_cancer_preprocessed.csv`
- `breast_cancer_preprocessing/train.csv`
- `breast_cancer_preprocessing/test.csv`

## GitHub Actions

`.github/workflows/preprocessing.yml` runs preprocessing on push and manual trigger, verifies the output files, uploads them as an Actions artifact, and safely commits regenerated CSV files when they changed.

## Reviewer Checklist

- Notebook uses the official template sections.
- Raw dataset is loaded from repository data.
- EDA and preprocessing are implemented manually in notebook cells.
- Automation script mirrors the notebook logic.
- Workflow has run successfully at least once in the public repository.
