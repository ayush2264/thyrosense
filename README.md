# ThyroSense — Thyroid Disease & Thyroid Cancer ML Framework

A single-page local web application implementing the workflow described in the supplied project report: clinical-data preprocessing, filter-based feature selection, comparison of SVM / Random Forest / KNN / Logistic Regression, hyperparameter search, evaluation metrics, and an interactive prediction form.

> **Important academic/medical limitation:** The supplied report describes a clinical dataset and lists its attributes, but the uploaded PDF does not include the actual labelled dataset. This project therefore starts with a deterministic **synthetic demonstration dataset** (1,200 generated rows) so the complete software workflow can be run immediately. Synthetic demo metrics are only software demonstration results and must not be presented as clinical performance. Upload a properly licensed, de-identified, labelled clinical CSV to train on real research data. This prototype is not a medical device and must not be used to diagnose, screen, or make treatment decisions.

## Features

- Responsive single-page dashboard with model laboratory, performance comparison, selected features, and patient assessment.
- One-click training using the included synthetic demo dataset.
- Upload a labelled CSV (maximum 16 MB) and specify the target column (default: `Diagnosis`).
- Missing-value imputation, categorical one-hot encoding, and numeric scaling.
- Filter selectors: information gain (mutual information), chi-square, and correlation-style ANOVA F-score.
- Four classifiers: Support Vector Machine, Random Forest, K-Nearest Neighbors, and Logistic Regression.
- Small GridSearchCV hyperparameter search with cross-validation; model selected by weighted F1-score.
- Holdout metrics: accuracy, weighted precision, weighted recall, weighted F1-score, and ROC-AUC where calculable.
- Prediction probabilities for each target class and a separate transparent TSH/T4 heuristic note.
- Runs locally; patient form submissions are handled by the local Python server.

## Requirements

- Python 3.10 or newer (3.11 recommended)
- pip
- A modern browser (Chrome, Edge, Firefox, Safari)

## Run on Windows

1. Extract `thyrosense_project.zip` to a folder.
2. Open **Command Prompt** or **PowerShell** in the extracted `thyroid-ai-app` folder.
3. Create a virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the app:

   ```powershell
   python app.py
   ```

6. Open this address in your browser: **http://127.0.0.1:5000**
7. In **Model laboratory**, keep **Demo dataset** selected and click **Train & compare models**. When training finishes, the metrics and selected model appear and the patient assessment form becomes available.

## Run on macOS / Linux

```bash
cd thyroid-ai-app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Then visit **http://127.0.0.1:5000**.

## Train with your own CSV

1. Prepare a labelled CSV with one row per case and one target/label column.
2. In **Model laboratory**, select **Upload CSV** and choose the file.
3. Enter the exact target column name (for example `Diagnosis`, `class`, or `Thyroid_Cancer_Risk`).
4. Select the feature-selection method and click **Train & compare models**.
5. After training, the four model results are compared on a held-out test split. The best weighted-F1 model is used by the prediction form.

The report's listed attributes include `Age`, `Gender`, `Country`, `Ethnicity`, `Family_History`, `Radiation_Exposure`, `Iodine_Deficiency`, `Smoking`, `Obesity`, `Diabetes`, `TSH_Level`, `T3_Level`, `T4_Level`, and `Nodule_Size`. `Microcalcifications` is also supported as an optional clinical feature. Column names in your CSV are used as-is; the prediction form supplies these standard fields. If your custom dataset uses different feature names, rename/map the columns to the form's supported field names before using interactive inference, or extend `FEATURES` and the form in `app.py` / `templates/index.html`.

A synthetic CSV can also be downloaded from the dashboard using **Download synthetic demo CSV**. Its labels are generated from artificial patterns and are not based on real patient records.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Single-page application |
| GET | `/api/status` | Current in-memory training status |
| POST | `/api/train` | Train models; accepts multipart form fields `target`, `selector`, and optional `file` |
| POST | `/api/predict` | Predict using JSON feature values after training |
| GET | `/api/demo-csv` | Download the synthetic demonstration CSV |

## Project structure

```text
thyroid-ai-app/
├── app.py                 # Local HTTP API, demo data, ML preprocessing/training/prediction
├── requirements.txt       # Python dependencies
├── README.md              # Setup and usage guide
├── templates/
│   └── index.html         # Single-page dashboard
└── static/
    ├── app.js             # Frontend interactions and API calls
    └── style.css          # Responsive UI styling
```

## Notes / troubleshooting

- **`python` not found:** Install Python 3.10+ and enable the PATH option, then reopen the terminal.
- **PowerShell activation blocked:** Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate `.venv` again.
- **Port 5000 already in use:** Stop the other process or run with a different port, e.g. `PORT=5050 python app.py` (PowerShell: `$env:PORT=5050; python app.py`). Open the matching local URL.
- **CSV target error:** Check spelling/case and ensure the selected target column exists and has at least two classes. At least 30 labelled rows are required.
- **Custom CSV has rare classes:** Use enough examples in each target class for a meaningful train/test evaluation.
- The app uses Python’s built-in HTTP server (no Flask installation is needed). The trained models live in server memory and are reset when the server stops. Train again after restarting the app.
- Google Fonts are an optional visual enhancement; the app itself does not require an internet connection after Python dependencies are installed.

## Methodology mapping

| Report stage | Application implementation |
|---|---|
| Data collection | Synthetic demo generator or user-uploaded CSV |
| Preprocessing | Imputation, one-hot encoding, scaling |
| Filter feature selection | Mutual information, chi-square, ANOVA F-score |
| Model training | SVM, Random Forest, KNN, Logistic Regression |
| Hyperparameter tuning | GridSearchCV with cross-validation |
| Evaluation | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix calculation |
| Web interface | Python standard-library HTTP server + HTML/CSS/JavaScript single-page app |

**Clinical safety:** The output is a machine-learning classification demonstration, not a medical diagnosis. A clinician must interpret laboratory values, imaging, pathology, symptoms, and patient history. Do not enter identifiable patient information into an academic prototype.
