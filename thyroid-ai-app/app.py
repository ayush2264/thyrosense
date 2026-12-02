from __future__ import annotations

import io
import os
import threading
import json
import mimetypes
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from email.parser import BytesParser
from email.policy import default as email_policy
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD = 16 * 1024 * 1024

FEATURES = [
    "Age", "Gender", "Country", "Ethnicity", "Family_History",
    "Radiation_Exposure", "Iodine_Deficiency", "Smoking", "Obesity",
    "Diabetes", "TSH_Level", "T3_Level", "T4_Level", "Nodule_Size",
    "Microcalcifications"
]
NUMERIC = ["Age", "TSH_Level", "T3_Level", "T4_Level", "Nodule_Size"]
CATEGORICAL = [x for x in FEATURES if x not in NUMERIC]
TARGET_DEFAULT = "Diagnosis"

STATE: dict[str, Any] = {"models": {}, "results": [], "best": None, "features": [],
                         "target": TARGET_DEFAULT, "source": "Not trained", "rows": 0,
                         "selector": "mutual_info", "label_encoder": None,
                         "class_names": [], "numeric_features": [], "confusion_matrix": [], "lock": threading.Lock()}


def make_demo_data(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Deterministic synthetic data for software demonstration only; not clinical data."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 86, n)
    tsh = np.clip(rng.lognormal(np.log(2.0), 0.85, n), 0.05, 35)
    t3 = np.clip(rng.normal(1.8, 0.55, n), 0.25, 5.0)
    t4 = np.clip(rng.normal(10.5, 2.3, n), 2.0, 22.0)
    nodule = np.clip(rng.gamma(1.7, 0.8, n), 0, 6)
    family = rng.choice(["Yes", "No"], n, p=[.25, .75])
    radiation = rng.choice(["Yes", "No"], n, p=[.12, .88])
    iodine = rng.choice(["Yes", "No"], n, p=[.18, .82])
    micro = rng.choice(["Present", "Absent"], n, p=[.22, .78])
    gender = rng.choice(["Female", "Male"], n, p=[.62, .38])
    country = rng.choice(["India", "USA", "UK", "Other"], n, p=[.65, .15, .1, .1])
    ethnicity = rng.choice(["Asian", "Caucasian", "African", "Other"], n)
    smoking = rng.choice(["Yes", "No"], n, p=[.2, .8])
    obesity = rng.choice(["Yes", "No"], n, p=[.27, .73])
    diabetes = rng.choice(["Yes", "No"], n, p=[.14, .86])
    # Demonstration labels are generated from transparent synthetic patterns, not a medical model.
    cancer_score = (0.9 * (nodule > 1.8) + 1.0 * (micro == "Present") +
                    0.7 * (radiation == "Yes") + 0.45 * (family == "Yes") +
                    0.25 * (age > 55) + rng.normal(0, .65, n))
    disease_score = (0.95 * (tsh > 4.0) + 0.9 * (tsh < .4) +
                     0.45 * (t4 < 8.0) + 0.4 * (t3 > 2.8) +
                     0.2 * (iodine == "Yes") + rng.normal(0, .7, n))
    diagnosis = np.where(cancer_score > 1.55, "Thyroid Cancer",
                         np.where(disease_score > 1.15, "Thyroid Disease", "Normal"))
    return pd.DataFrame({
        "Age": age, "Gender": gender, "Country": country, "Ethnicity": ethnicity,
        "Family_History": family, "Radiation_Exposure": radiation,
        "Iodine_Deficiency": iodine, "Smoking": smoking, "Obesity": obesity,
        "Diabetes": diabetes, "TSH_Level": np.round(tsh, 2),
        "T3_Level": np.round(t3, 2), "T4_Level": np.round(t4, 2),
        "Nodule_Size": np.round(nodule, 2), "Microcalcifications": micro,
        "Diagnosis": diagnosis
    })


def selector_score(name: str):
    if name == "chi2":
        return chi2
    if name == "correlation":
        return f_classif
    return mutual_info_classif


def build_pipeline(X: pd.DataFrame, selector: str, estimator):
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                                 ("scale", MinMaxScaler() if selector == "chi2" else StandardScaler())])
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        transformers.append(("cat", categorical_pipe, categorical))
    preprocess = ColumnTransformer(transformers, remainder="drop")
    # chi-square requires non-negative features. Numeric data is min-max scaled above.
    score_func = selector_score(selector)
    selector_step = SelectKBest(score_func=score_func, k=10)
    return Pipeline([("preprocess", preprocess), ("select", selector_step), ("model", estimator)])


def safe_auc(y_true, probabilities, classes):
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1]))
        y_bin = label_binarize(y_true, classes=np.arange(len(classes)))
        return float(roc_auc_score(y_bin, probabilities, multi_class="ovr", average="macro"))
    except Exception:
        return None


def train_models(df: pd.DataFrame, target: str, selector: str, source: str):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found in the CSV.")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[target]).drop_duplicates()
    if len(df) < 30:
        raise ValueError("At least 30 labelled rows are required to train and evaluate models.")
    y_raw = df[target].astype(str).str.strip()
    if y_raw.nunique() < 2:
        raise ValueError("The target column must contain at least two different classes.")
    X = df.drop(columns=[target]).copy()
    # Remove empty columns and high-cardinality identifiers that would cause leakage/noise.
    X = X.dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("No feature columns were found beside the target column.")
    for col in X.select_dtypes(include="object").columns:
        X[col] = X[col].astype(str).replace({"nan": np.nan, "None": np.nan})
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    stratify = y if np.min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.22, random_state=42, stratify=stratify
    )
    estimators = {
        "Random Forest": (RandomForestClassifier(random_state=42, class_weight="balanced"),
                          {"model__n_estimators": [120, 220], "model__max_depth": [None, 12]}),
        "Support Vector Machine": (SVC(probability=True, class_weight="balanced", random_state=42),
                                   {"model__C": [0.5, 2], "model__kernel": ["rbf"]}),
        "K-Nearest Neighbors": (KNeighborsClassifier(),
                                {"model__n_neighbors": [5, 9], "model__weights": ["uniform", "distance"]}),
        "Logistic Regression": (LogisticRegression(max_iter=1500, class_weight="balanced"),
                                {"model__C": [0.5, 2]})
    }
    results, fitted = [], {}
    for name, (estimator, grid) in estimators.items():
        pipe = build_pipeline(X_train, selector, estimator)
        cv = min(3, int(np.min(np.bincount(y_train))))
        if cv >= 2:
            search = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            model = search.best_estimator_
            params = search.best_params_
        else:
            model = pipe.fit(X_train, y_train)
            params = {}
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        try:
            feature_names = model.named_steps["preprocess"].get_feature_names_out()
            mask = model.named_steps["select"].get_support()
            selected = [str(feature_names[i]).replace("num__", "").replace("cat__", "")
                        for i, keep in enumerate(mask) if keep]
        except Exception:
            selected = []
        metrics = {
            "model": name,
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, pred, average="weighted", zero_division=0)), 4),
            "roc_auc": round(safe_auc(y_test, prob, label_encoder.classes_), 4) if prob is not None and safe_auc(y_test, prob, label_encoder.classes_) is not None else None,
            "selected_features": selected,
            "best_params": {k.replace("model__", ""): str(v) for k, v in params.items()}
        }
        results.append(metrics)
        fitted[name] = model
    best_name = max(results, key=lambda r: (r["f1"], r["accuracy"]))["model"]
    cm = confusion_matrix(y_test, fitted[best_name].predict(X_test), labels=np.arange(len(label_encoder.classes_))).tolist()
    return {"models": fitted, "results": sorted(results, key=lambda r: r["f1"], reverse=True),
            "best": best_name, "features": X.columns.tolist(), "target": target,
            "source": source, "rows": int(len(df)), "selector": selector,
            "label_encoder": label_encoder, "class_names": label_encoder.classes_.tolist(),
            "numeric_features": X.select_dtypes(include=[np.number]).columns.tolist(),
            "confusion_matrix": cm, "test_rows": int(len(X_test))}


class ThyroidHandler(BaseHTTPRequestHandler):
    server_version = "ThyroSense/1.0"

    def _send(self, status: int, body: bytes, content_type: str = "application/json", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict):
        self._send(status, json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            html = (BASE_DIR / "templates" / "index.html").read_text(encoding="utf-8")
            html = html.replace("{{ url_for('static', filename='style.css') }}", "/static/style.css")
            html = html.replace("{{ url_for('static', filename='app.js') }}", "/static/app.js")
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        elif path.startswith("/static/"):
            name = path.removeprefix("/static/")
            if "/" in name or ".." in name:
                self._json(404, {"ok": False, "error": "Not found"}); return
            file_path = BASE_DIR / "static" / name
            if not file_path.is_file():
                self._json(404, {"ok": False, "error": "Not found"}); return
            mime = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            self._send(200, file_path.read_bytes(), mime + ("; charset=utf-8" if mime.startswith("text/") or "javascript" in mime else ""))
        elif path == "/api/status":
            with STATE["lock"]:
                self._json(200, {"trained": bool(STATE["models"]), "best": STATE["best"],
                                 "rows": STATE["rows"], "source": STATE["source"],
                                 "results": STATE["results"], "classes": STATE["class_names"],
                                 "features": STATE["features"]})
        elif path == "/api/demo-csv":
            csv = make_demo_data(1200).to_csv(index=False).encode("utf-8")
            self._send(200, csv, "text/csv; charset=utf-8", {"Content-Disposition": "attachment; filename=thyroid_demo_synthetic.csv"})
        else:
            self._json(404, {"ok": False, "error": "Not found"})

    def _read_post(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_UPLOAD:
            raise ValueError("Upload exceeds the 16 MB limit.")
        raw = self.rfile.read(length)
        content_type = self.headers.get("Content-Type", "")
        if content_type.startswith("multipart/form-data"):
            message = BytesParser(policy=email_policy).parsebytes(
                (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode() + raw)
            fields = {}
            uploaded = None
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                filename = part.get_filename()
                content = part.get_payload(decode=True) or b""
                if filename:
                    uploaded = (filename, content)
                elif name:
                    fields[name] = content.decode("utf-8-sig").strip()
            return fields, uploaded
        if content_type.startswith("application/json"):
            return json.loads(raw.decode("utf-8")), None
        parsed = parse_qs(raw.decode("utf-8"), keep_blank_values=True)
        return {k: v[-1] for k, v in parsed.items()}, None

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            payload, uploaded = self._read_post()
            if path == "/api/train":
                selector = payload.get("selector", "mutual_info")
                if selector not in {"mutual_info", "chi2", "correlation"}:
                    raise ValueError("Choose a valid feature selection method.")
                target = payload.get("target", TARGET_DEFAULT).strip() or TARGET_DEFAULT
                if uploaded and uploaded[1]:
                    filename, file_bytes = uploaded
                    df = pd.read_csv(io.BytesIO(file_bytes))
                    source = filename
                else:
                    df = make_demo_data()
                    source = "Synthetic demonstration dataset (1,200 rows)"
                outcome = train_models(df, target, selector, source)
                with STATE["lock"]:
                    for key, value in outcome.items():
                        STATE[key] = value
                self._json(200, {"ok": True, "best": outcome["best"], "results": outcome["results"],
                                 "rows": outcome["rows"], "test_rows": outcome["test_rows"],
                                 "source": source, "features": outcome["features"],
                                 "classes": outcome["class_names"], "confusion_matrix": outcome["confusion_matrix"],
                                 "selected": next((r["selected_features"] for r in outcome["results"] if r["model"] == outcome["best"]), [])})
            elif path == "/api/predict":
                with STATE["lock"]:
                    if not STATE["models"]:
                        self._json(400, {"ok": False, "error": "Train a model first."}); return
                    model = STATE["models"][STATE["best"]]
                    features = list(STATE["features"])
                    label_encoder = STATE["label_encoder"]
                    class_names = list(STATE["class_names"])
                    numeric_features = list(STATE["numeric_features"])
                    best_model = STATE["best"]
                row = {}
                for col in features:
                    value = payload.get(col, None)
                    if value in (None, ""):
                        row[col] = np.nan
                    elif col in NUMERIC or col in numeric_features:
                        try: row[col] = float(value)
                        except (TypeError, ValueError): row[col] = np.nan
                    else:
                        row[col] = str(value)
                frame = pd.DataFrame([row], columns=features)
                prediction = int(model.predict(frame)[0])
                probabilities = model.predict_proba(frame)[0]
                ordered = sorted(zip(class_names, probabilities.tolist()), key=lambda x: x[1], reverse=True)
                tsh = float(payload.get("TSH_Level", 2.0)); t4 = float(payload.get("T4_Level", 10.0))
                if tsh > 4.0 and t4 < 10.0:
                    thyroid_status, rule = "Pattern consistent with hypothyroidism", "TSH > 4.0 and T4 < 10.0"
                elif tsh < 0.4 and t4 > 12.0:
                    thyroid_status, rule = "Pattern consistent with hyperthyroidism", "TSH < 0.4 and T4 > 12.0"
                else:
                    thyroid_status, rule = "No abnormality detected by this simple rule", "Does not meet the two heuristic thresholds"
                self._json(200, {"ok": True, "prediction": label_encoder.inverse_transform([prediction])[0],
                                 "probability": round(float(max(probabilities)), 4),
                                 "probabilities": [{"label": str(k), "value": round(float(v), 4)} for k, v in ordered],
                                 "model": best_model, "thyroid_status": thyroid_status, "rule": rule,
                                 "disclaimer": "Educational software output only. This is not a diagnosis, cancer screening test, or substitute for a clinician's assessment."})
            else:
                self._json(404, {"ok": False, "error": "Not found"})
        except Exception as exc:
            self._json(400, {"ok": False, "error": str(exc)})

    def log_message(self, fmt, *args):
        print("[ThyroSense] " + fmt % args)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    server = ThreadingHTTPServer(("127.0.0.1", port), ThyroidHandler)
    print(f"\nThyroSense is running at http://127.0.0.1:{port}\nPress Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ThyroSense…")
        server.server_close()
