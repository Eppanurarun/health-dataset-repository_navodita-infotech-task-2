# Healthcare Predictive Modeling Project

This project uses four provided healthcare datasets to build predictive models for disease diagnosis and patient readmission.

## Datasets
- `archive (9)/diabetes.csv`: Pima Indian diabetes dataset, target is `Outcome`.
- `archive (10)/cleanned.csv`: Heart disease dataset, target is binary `num > 0`.
- `archive (11)/diabetic_data.csv`: Hospital readmission dataset, target is binary readmission within 30 days.
- `archive (12)/breast-cancer.csv`: Breast cancer dataset, target is `diagnosis`.

## Files
- `healthcare_predictive_modeling.py`: Command-line script for training and evaluating all models.
- `healthcare_eda_modeling.ipynb`: Jupyter notebook with exploratory data analysis, visualizations, and modeling.
- `dashboard.py`: Interactive Streamlit dashboard for visualizing model results.

## Run
### Script
```bash
c:/Users/E ARUN/Desktop/Navodita Infotch internship/.venv/Scripts/python.exe healthcare_predictive_modeling.py
```

### Notebook
Open `healthcare_eda_modeling.ipynb` in Jupyter and run all cells for interactive analysis with charts.

### Dashboard
```bash
cd "c:\Users\E ARUN\Desktop\Navodita Infotch internship"
python -m streamlit run dashboard.py
```
Then open http://localhost:8501 in your browser for an interactive dashboard with:
- Model performance metrics
- Interactive charts and visualizations
- Dataset exploration
- Confusion matrices and classification reports

## Notes
- The `readmission` model converts `readmitted` into a binary target (`NO` = 0, `>30` or `<30` = 1).
- The heart disease dataset encodes the target as `num > 0`.
# Healthcare Predictive Modeling Project

This project uses four healthcare datasets to build predictive classification models for disease diagnosis, patient readmission, and treatment decision support.

## Included datasets

- `archive (9)/diabetes.csv` - Pima Indian diabetes dataset for diabetes diagnosis.
- `archive (10)/cleanned.csv` - Heart disease dataset for cardiovascular diagnosis.
- `archive (11)/diabetic_data.csv` - Hospital readmission dataset for diabetes readmission prediction.
- `archive (12)/breast-cancer.csv` - Breast cancer biopsy dataset for malignancy detection.

## What the script does

- Loads each dataset.
- Preprocesses numeric and categorical features.
- Trains a `RandomForestClassifier` for each problem.
- Evaluates performance using test accuracy, classification report, confusion matrix, and 5-fold cross validation.
- Saves trained models under `models/`.

## Run the project

From the project root:

```powershell
c:/Users/E ARUN/Desktop/Navodita Infotch internship/.venv/Scripts/python.exe healthcare_predictive_modeling.py
```

## Notes

- The readmission task is converted to a binary prediction: readmitted within 30 days vs not readmitted.
- The heart disease target is derived from the `num` field: `0` means no disease, `>0` means disease.
- The breast cancer target maps `M` (malignant) to `1` and `B` (benign) to `0`.
