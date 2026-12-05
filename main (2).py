#!/usr/bin/env python3
"""Complete Forest Cover Type Classification project.
Run: python main.py
First run automatically installs missing packages and downloads public datasets.
Requires Python 3.10–3.12 recommended, internet, writable storage and sufficient RAM.
Optional PR_DATA_DIR points to existing datasets; PR_CACHE_DIR overrides cache.
Results are saved automatically; no interactive input is required.
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")


# # Forest Cover Type Classification — Complete executable project
# Suru SaiSreekar and P. Rahul | IIIT Sri City
# 
# Public datasets are automatically downloaded when not already available. No interactive input. Full experiments may take considerable time. Original multi-model script is used rather than the RF-only upload. All results are recomputed, not copied from the report.

# Notebook cell 1
from pathlib import Path
import os, sys, importlib.util, importlib.metadata, subprocess, json, gc
def display(value):
    print(value.to_string() if hasattr(value, "to_string") else value)
ROOT = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path.cwd()
INPUT_ROOT = Path(os.environ.get('PR_DATA_DIR', '/kaggle/input' if Path('/kaggle/input').is_dir() else str(Path.cwd() / 'data')))
RESULT_ROOT = ROOT / 'Forest_Cover_Project_Results'
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
packages = {'numpy':'numpy','pandas':'pandas','sklearn':'scikit-learn','matplotlib':'matplotlib','seaborn':'seaborn','scipy':'scipy','imblearn':'imbalanced-learn','xgboost':'xgboost','tifffile':'tifffile','imagecodecs':'imagecodecs','skimage':'scikit-image','PIL':'Pillow','rasterio':'rasterio','tqdm':'tqdm','joblib':'joblib','kagglehub':'kagglehub'}
missing = [pkg for mod,pkg in packages.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
versions = {pkg:importlib.metadata.version(pkg) for pkg in packages.values()}
(RESULT_ROOT/'environment.json').write_text(json.dumps(versions, indent=2))
print(versions)
import pandas as pd
import numpy as np
import gzip, zipfile
COVER_NAMES = ['Elevation','Aspect','Slope','Horizontal_Distance_To_Hydrology','Vertical_Distance_To_Hydrology','Horizontal_Distance_To_Roadways','Hillshade_9am','Hillshade_Noon','Hillshade_3pm','Horizontal_Distance_To_Fire_Points'] + [f'Wilderness_Area{i}' for i in range(1,5)] + [f'Soil_Type{i}' for i in range(1,41)]
# Automatic retrieval of the exact datasets used in the project.
import shutil
from sklearn.datasets import fetch_openml
import kagglehub
CACHE = Path(os.environ.get('PR_CACHE_DIR', str(ROOT / 'data_cache')))
CACHE.mkdir(parents=True, exist_ok=True)

def load_cover():
    print('Loading Covertype via OpenML (cached after first retrieval)...', flush=True)
    dataset = fetch_openml(name="covertype", version=3, as_frame=True,
                           data_home=str(CACHE / 'openml'))
    data = dataset.data.apply(pd.to_numeric).copy()
    if list(data.columns) != COVER_NAMES:
        if set(data.columns) != set(COVER_NAMES):
            raise ValueError('Unexpected OpenML feature names: ' + str(list(data.columns)))
        data = data[COVER_NAMES]
    data['Cover_Type'] = pd.to_numeric(dataset.target).astype(int).to_numpy()
    if data.shape != (581012, 55) or data.isna().any().any():
        raise ValueError('Unexpected Covertype data shape or missing values')
    return data

EXPECTED_CLASSES = {'AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial','Pasture','PermanentCrop','Residential','River','SeaLake'}

def load_satellite_paths():
    relative_tif = Path('sentinel_2/ds/images/remote_sensing/otherDatasets/sentinel_2/tif')
    relative_rgb = Path('EuroSAT/2750')
    candidates = [INPUT_ROOT / 'datasets/gallo33henrique/sentinel-2-satellite-imagery', INPUT_ROOT / 'sentinel-2-satellite-imagery', INPUT_ROOT]
    base = next((p for p in candidates if (p / relative_tif).is_dir()), None)
    if base is None:
        print('Retrieving exact Kaggle Sentinel-2 dataset...', flush=True)
        base = Path(kagglehub.dataset_download('gallo33henrique/sentinel-2-satellite-imagery'))
    tif = base / relative_tif
    rgb = base / relative_rgb
    if not tif.is_dir() or {p.name for p in tif.iterdir() if p.is_dir()} != EXPECTED_CLASSES or len(list(tif.rglob('*.tif'))) != 27000:
        raise ValueError(f'Unexpected satellite dataset structure: {tif}')
    return tif, rgb if rgb.is_dir() else None

# ## 1. Original Covertype comparison
# Eight model configurations, training-only ranking, stratified cross-validation and independent test evaluation. The earlier multi-model implementation refits ranking on development data; the reported feature list may differ if the ranking changes.

# Notebook cell 3
"""
Forest Cover Type Classification
Hybrid Feature Selection + Multi-Model Comparison

Models compared:
  1. Random Forest - all 54 features
  2. Random Forest - hybrid top 10 features
  3. Linear SVM - all 54 features
  4. Linear SVM - hybrid top 10 features
  5. KNN - all 54 features
  6. KNN - hybrid top 10 features
  7. XGBoost - all 54 features
  8. XGBoost - hybrid top 10 features

Run:
    pip install numpy pandas scikit-learn matplotlib xgboost
    python main.py

The script retrieves Covertype through OpenML and saves
CSV results, per-model confusion matrices, per-class metrics and plots
in the "results" folder. Five-fold CV remains for Hybrid Random Forest only.
"""

from pathlib import Path
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import LinearSVC

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

RANDOM_STATE = 42
N_ESTIMATORS = 100
TOP_K = 10
N_SPLITS = 5
OUTPUT_DIR = RESULT_ROOT / "Original_Covertype"
OUTPUT_DIR.mkdir(exist_ok=True)


def make_rf():
    return RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_hybrid_feature_scores(X_part, y_part):
    """Combine normalized RF importance and mutual-information scores."""
    selector = make_rf()
    selector.fit(X_part, y_part)
    rf_scores = selector.feature_importances_
    mi_scores = mutual_info_classif(
        X_part, y_part, random_state=RANDOM_STATE
    )

    rf_norm = MinMaxScaler().fit_transform(
        rf_scores.reshape(-1, 1)
    ).ravel()
    mi_norm = MinMaxScaler().fit_transform(
        mi_scores.reshape(-1, 1)
    ).ravel()

    alpha = 0.5
    hybrid_scores = alpha * rf_norm + (1 - alpha) * mi_norm

    return pd.DataFrame({
        "Feature": X_part.columns,
        "Random_Forest_Score": rf_scores,
        "Mutual_Information_Score": mi_scores,
        "RF_Normalized": rf_norm,
        "MI_Normalized": mi_norm,
        "Hybrid_Score": hybrid_scores,
    }).sort_values("Hybrid_Score", ascending=False)


def evaluate_model(name, model, X_fit, y_fit, X_eval, y_eval,
                   fit_labels=None, prediction_shift=0):
    """Fit one model and return its evaluation metrics and predictions."""
    print(f"\nTraining: {name}")
    start_fit = time.perf_counter()
    model.fit(X_fit, fit_labels if fit_labels is not None else y_fit)
    fit_seconds = time.perf_counter() - start_fit

    start_predict = time.perf_counter()
    predictions = model.predict(X_eval)
    predict_seconds = time.perf_counter() - start_predict

    predictions = np.asarray(predictions).astype(int) + prediction_shift

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y_eval, predictions),
        "Macro_Precision": precision_score(
            y_eval, predictions, average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_eval, predictions, average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(
            y_eval, predictions, average="macro", zero_division=0
        ),
        "Fit_Time_Seconds": fit_seconds,
        "Prediction_Time_Seconds": predict_seconds,
    }

    print(
        f"Accuracy={result['Accuracy']:.5f} | "
        f"Macro-F1={result['Macro_F1']:.5f} | "
        f"Fit={fit_seconds:.1f}s | Predict={predict_seconds:.1f}s"
    )
    return result, predictions


def main():
    if XGBClassifier is None:
        raise ImportError(
            "XGBoost is required. Install it with: pip install xgboost"
        )

    # ---------------- LOAD DATA ----------------
    print("\nLoading Covertype dataset...")
    dataset = load_cover()
    X = dataset[COVER_NAMES].copy()
    y = dataset["Cover_Type"].astype(int)
    del dataset

    print(f"Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    print("\nClass distribution:")
    print(y.value_counts().sort_index())

    # ---------------- STRATIFIED SPLIT ----------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50,
        stratify=y_temp, random_state=RANDOM_STATE
    )

    print("\nSplit sizes:")
    print(f"Training:   {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Testing:    {len(X_test):,}")

    # ---------------- HYBRID FEATURE SELECTION ----------------
    print("\nCalculating hybrid feature scores on training data...")
    feature_scores = get_hybrid_feature_scores(X_train, y_train)
    top_features = feature_scores["Feature"].head(TOP_K).tolist()
    feature_scores.to_csv(
        OUTPUT_DIR / "Feature_Importance.csv", index=False
    )

    print("\nSelected top 10 features:")
    for rank, feature in enumerate(top_features, 1):
        print(f"{rank:2d}. {feature}")

    pd.DataFrame({
        "Rank": range(1, TOP_K + 1),
        "Selected_Feature": top_features,
    }).to_csv(OUTPUT_DIR / "Selected_Top_10_Features.csv", index=False)

    # ---------------- PREPROCESSING FOR SVM AND KNN ----------------
    # Standardize the 10 quantitative attributes only. Leave binary
    # wilderness/soil indicators unchanged. Fit scaler on training data.
    continuous_features = [
        c for c in X.columns
        if not c.startswith("Wilderness_Area")
        and not c.startswith("Soil_Type")
    ]

    scaler = StandardScaler()
    X_train_scaled = X_train.copy().astype(np.float32)
    X_val_scaled = X_val.copy().astype(np.float32)
    X_test_scaled = X_test.copy().astype(np.float32)

    X_train_scaled.loc[:, continuous_features] = scaler.fit_transform(
        X_train[continuous_features]
    ).astype(np.float32)
    X_val_scaled.loc[:, continuous_features] = scaler.transform(
        X_val[continuous_features]
    ).astype(np.float32)
    X_test_scaled.loc[:, continuous_features] = scaler.transform(
        X_test[continuous_features]
    ).astype(np.float32)

    # ---------------- DEFINE EIGHT MODEL CONFIGURATIONS ----------------
    configs = [
        (
            "Random Forest - All 54 Features",
            make_rf(),
            X_train,
            X_val,
            None,
            0,
        ),
        (
            "Random Forest - Hybrid Top 10",
            make_rf(),
            X_train[top_features],
            X_val[top_features],
            None,
            0,
        ),
        (
            "Linear SVM - All 54 Features",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            ),
            X_train_scaled,
            X_val_scaled,
            None,
            0,
        ),
        (
            "Linear SVM - Hybrid Top 10",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            ),
            X_train_scaled[top_features],
            X_val_scaled[top_features],
            None,
            0,
        ),
        (
            "KNN - All 54 Features",
            KNeighborsClassifier(
                n_neighbors=5, weights="distance", n_jobs=-1
            ),
            X_train_scaled,
            X_val_scaled,
            None,
            0,
        ),
        (
            "KNN - Hybrid Top 10",
            KNeighborsClassifier(
                n_neighbors=5, weights="distance", n_jobs=-1
            ),
            X_train_scaled[top_features],
            X_val_scaled[top_features],
            None,
            0,
        ),
        (
            "XGBoost - All 54 Features",
            XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                objective="multi:softprob",
                num_class=7,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            X_train,
            X_val,
            y_train - 1,
            1,
        ),
        (
            "XGBoost - Hybrid Top 10",
            XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                objective="multi:softprob",
                num_class=7,
                eval_metric="mlogloss",
                tree_method="hist",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            X_train[top_features],
            X_val[top_features],
            y_train - 1,
            1,
        ),
    ]

    # ---------------- VALIDATION COMPARISON ----------------
    validation_rows = []
    validation_predictions = {}

    for name, model, X_fit, X_eval, fit_labels, shift in configs:
        result, predictions = evaluate_model(
            name, model, X_fit, y_train, X_eval, y_val,
            fit_labels=fit_labels,
            prediction_shift=shift,
        )
        result["Number_of_Features"] = (
            TOP_K if "Top 10" in name else X.shape[1]
        )
        validation_rows.append(result)
        validation_predictions[name] = predictions

    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(
        OUTPUT_DIR / "Model_Comparison_Validation.csv", index=False
    )

    print("\n========== VALIDATION MODEL COMPARISON ==========")
    print(validation_df[
        ["Model", "Number_of_Features", "Accuracy",
         "Macro_Precision", "Macro_Recall", "Macro_F1",
         "Fit_Time_Seconds", "Prediction_Time_Seconds"]
    ].to_string(index=False))

    # ---------------- FIVE-FOLD CV FOR PROPOSED HYBRID RF ----------------
    print("\nRunning 5-fold stratified CV for Hybrid Random Forest...")
    cv = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    fold_rows = []

    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(X_train, y_train), start=1
    ):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]
        y_fold_valid = y_train.iloc[valid_idx]

        fold_scores = get_hybrid_feature_scores(
            X_fold_train, y_fold_train
        )
        fold_features = fold_scores["Feature"].head(TOP_K).tolist()

        fold_model = make_rf()
        fold_model.fit(
            X_fold_train[fold_features], y_fold_train
        )
        fold_pred = fold_model.predict(
            X_fold_valid[fold_features]
        )

        fold_acc = accuracy_score(y_fold_valid, fold_pred)
        fold_f1 = f1_score(
            y_fold_valid, fold_pred, average="macro", zero_division=0
        )
        fold_rows.append({
            "Fold": fold,
            "Accuracy": fold_acc,
            "Macro_F1": fold_f1,
        })
        print(
            f"Fold {fold}: Accuracy={fold_acc:.5f}, Macro-F1={fold_f1:.5f}"
        )

    cv_df = pd.DataFrame(fold_rows)
    cv_df.to_csv(
        OUTPUT_DIR / "Cross_Validation_Results.csv", index=False
    )
    cv_summary = pd.DataFrame([{
        "Model": "Hybrid Random Forest - Top 10",
        "Folds": N_SPLITS,
        "Mean_Accuracy": cv_df["Accuracy"].mean(),
        "Std_Accuracy": cv_df["Accuracy"].std(ddof=1),
        "Mean_Macro_F1": cv_df["Macro_F1"].mean(),
        "Std_Macro_F1": cv_df["Macro_F1"].std(ddof=1),
    }])
    cv_summary.to_csv(
        OUTPUT_DIR / "Cross_Validation_Summary.csv", index=False
    )

    # ---------------- FINAL TEST COMPARISON ----------------
    # Refit preprocessing and feature ranking on train + validation only.
    X_train_final = pd.concat([X_train, X_val])
    y_train_final = pd.concat([y_train, y_val])

    final_scores = get_hybrid_feature_scores(
        X_train_final, y_train_final
    )
    final_features = final_scores["Feature"].head(TOP_K).tolist()
    final_scores.to_csv(
        OUTPUT_DIR / "Final_Feature_Importance.csv", index=False
    )

    final_scaler = StandardScaler()
    X_train_final_scaled = X_train_final.copy().astype(np.float32)
    X_test_final_scaled = X_test.copy().astype(np.float32)
    X_train_final_scaled.loc[:, continuous_features] = (
        final_scaler.fit_transform(
            X_train_final[continuous_features]
        ).astype(np.float32)
    )
    X_test_final_scaled.loc[:, continuous_features] = (
        final_scaler.transform(
            X_test[continuous_features]
        ).astype(np.float32)
    )

    final_configs = [
        (
            "Random Forest - All 54 Features",
            make_rf(), X_train_final, X_test, None, 0
        ),
        (
            "Random Forest - Hybrid Top 10",
            make_rf(), X_train_final[final_features],
            X_test[final_features], None, 0
        ),
        (
            "Linear SVM - All 54 Features",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            ),
            X_train_final_scaled, X_test_final_scaled, None, 0
        ),
        (
            "Linear SVM - Hybrid Top 10",
            LinearSVC(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=5000,
            ),
            X_train_final_scaled[final_features],
            X_test_final_scaled[final_features], None, 0
        ),
        (
            "KNN - All 54 Features",
            KNeighborsClassifier(
                n_neighbors=5, weights="distance", n_jobs=-1
            ),
            X_train_final_scaled, X_test_final_scaled, None, 0
        ),
        (
            "KNN - Hybrid Top 10",
            KNeighborsClassifier(
                n_neighbors=5, weights="distance", n_jobs=-1
            ),
            X_train_final_scaled[final_features],
            X_test_final_scaled[final_features], None, 0
        ),
        (
            "XGBoost - All 54 Features",
            XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                objective="multi:softprob", num_class=7,
                eval_metric="mlogloss", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            X_train_final, X_test, y_train_final - 1, 1
        ),
        (
            "XGBoost - Hybrid Top 10",
            XGBClassifier(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                objective="multi:softprob", num_class=7,
                eval_metric="mlogloss", tree_method="hist",
                random_state=RANDOM_STATE, n_jobs=-1
            ),
            X_train_final[final_features],
            X_test[final_features], y_train_final - 1, 1
        ),
    ]

    test_rows = []
    classwise_rows = []

    labels = sorted(y.unique())
    for name, model, X_fit, X_eval, fit_labels, shift in final_configs:
        result, predictions = evaluate_model(
            name, model, X_fit, y_train_final, X_eval, y_test,
            fit_labels=fit_labels,
            prediction_shift=shift,
        )
        result["Number_of_Features"] = (
            TOP_K if "Top 10" in name else X.shape[1]
        )
        test_rows.append(result)

        # Save a detailed classification report for every model.
        safe_name = (
            name.replace(" - ", "_")
                .replace(" ", "_")
                .replace("/", "_")
        )
        report = classification_report(
            y_test, predictions, labels=labels,
            output_dict=True, zero_division=0
        )
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(
            OUTPUT_DIR / f"{safe_name}_Classification_Report.csv"
        )

        # Save per-class precision, recall, F1 and support.
        for class_label in labels:
            class_result = report[str(class_label)]
            classwise_rows.append({
                "Model": name,
                "Class": class_label,
                "Precision": class_result["precision"],
                "Recall": class_result["recall"],
                "F1_Score": class_result["f1-score"],
                "Support": class_result["support"],
            })

        # Save confusion matrix as CSV and PNG for every model.
        cm = confusion_matrix(y_test, predictions, labels=labels)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual_Class_{c}" for c in labels],
            columns=[f"Predicted_Class_{c}" for c in labels],
        )
        cm_df.to_csv(OUTPUT_DIR / f"{safe_name}_Confusion_Matrix.csv")

        fig, ax = plt.subplots(figsize=(9, 7))
        ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=labels
        ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
        ax.set_title(f"{name} - Test Confusion Matrix")
        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"{safe_name}_Confusion_Matrix.png",
            dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

        # Also save row-normalized confusion matrix for easier class comparison.
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_normalized = np.divide(
            cm, row_sums, out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        )
        fig, ax = plt.subplots(figsize=(9, 7))
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm_normalized, display_labels=labels
        )
        disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=True)
        ax.set_title(f"{name} - Normalized Test Confusion Matrix")
        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"{safe_name}_Normalized_Confusion_Matrix.png",
            dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(
        OUTPUT_DIR / "Model_Comparison_Test.csv", index=False
    )

    classwise_df = pd.DataFrame(classwise_rows)
    classwise_df.to_csv(
        OUTPUT_DIR / "Per_Class_Metrics_All_Models.csv", index=False
    )

    print("\\n========== FINAL TEST MODEL COMPARISON ==========")
    print(test_df[
        ["Model", "Number_of_Features", "Accuracy",
         "Macro_Precision", "Macro_Recall", "Macro_F1",
         "Fit_Time_Seconds", "Prediction_Time_Seconds"]
    ].to_string(index=False))

    # ---------------- AUTOMATIC COMPARISON PLOTS ----------------
    plot_specs = [
        ("Accuracy", "Accuracy_Comparison.png", "Test Accuracy"),
        ("Macro_Precision", "Macro_Precision_Comparison.png", "Macro Precision"),
        ("Macro_Recall", "Macro_Recall_Comparison.png", "Macro Recall"),
        ("Macro_F1", "Macro_F1_Comparison.png", "Macro F1-score"),
        ("Fit_Time_Seconds", "Training_Time_Comparison.png", "Training Time (seconds)"),
        ("Prediction_Time_Seconds", "Prediction_Time_Comparison.png", "Prediction Time (seconds)"),
    ]

    for metric, filename, ylabel in plot_specs:
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(test_df["Model"], test_df[metric])
        ax.set_title(f"Test Set - {ylabel} Comparison")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=35)
        if "Time" in metric:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 1.05)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bar, value in zip(bars, test_df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.3f}" if "Time" not in metric else f"{value:.2f}",
                ha="center", va="bottom", fontsize=8, rotation=0
            )
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Combined grouped comparison of all four classification metrics.
    metric_columns = ["Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1"]
    x_pos = np.arange(len(test_df))
    width = 0.19
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, metric in enumerate(metric_columns):
        ax.bar(
            x_pos + (i - 1.5) * width, test_df[metric],
            width, label=metric.replace("_", " ")
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(test_df["Model"], rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Overall Test Performance - All Four Metrics")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "Combined_Classification_Metrics.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # Per-class precision, recall and F1 heatmaps across all eight models.
    for metric in ["Precision", "Recall", "F1_Score"]:
        pivot = classwise_df.pivot(
            index="Class", columns="Model", values=metric
        )
        fig, ax = plt.subplots(figsize=(15, 6))
        image = ax.imshow(pivot.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels([f"Class {c}" for c in pivot.index])
        ax.set_title(f"Per-Class {metric.replace('_', ' ')} - All Models")
        ax.set_xlabel("Classification Model")
        ax.set_ylabel("Cover Type Class")
        fig.colorbar(image, ax=ax, label=metric.replace("_", " "))
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                ax.text(j, i, f"{pivot.iloc[i, j]:.2f}",
                        ha="center", va="center", fontsize=7)
        fig.tight_layout()
        fig.savefig(
            OUTPUT_DIR / f"Per_Class_{metric}_All_Models.png",
            dpi=300, bbox_inches="tight"
        )
        plt.close(fig)

    # Final hybrid feature ranking plot.
    top_final = final_scores.head(TOP_K).sort_values("Hybrid_Score")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_final["Feature"], top_final["Hybrid_Score"])
    ax.set_xlabel("Hybrid Feature Score")
    ax.set_title("Top 10 Features - Hybrid Feature Selection")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "Hybrid_Top_10_Feature_Importance.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # Five-fold stability plot and summary are for the proposed Hybrid RF only.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(cv_df["Fold"], cv_df["Accuracy"], marker="o", label="Accuracy")
    ax.plot(cv_df["Fold"], cv_df["Macro_F1"], marker="s", label="Macro F1")
    ax.set_xticks(cv_df["Fold"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Fold")
    ax.set_ylabel("Score")
    ax.set_title("Hybrid Random Forest - Five-Fold Stability")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "Five_Fold_Stability.png",
        dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # Save class-wise report separately for the proposed Hybrid RF as well.
    hybrid_name = "Random_Forest_Hybrid_Top_10"
    hybrid_report_path = OUTPUT_DIR / f"{hybrid_name}_Classification_Report.csv"
    pd.read_csv(hybrid_report_path, index_col=0).to_csv(
        OUTPUT_DIR / "Hybrid_RF_Classification_Report.csv"
    )
    hybrid_cm_path = OUTPUT_DIR / f"{hybrid_name}_Confusion_Matrix.csv"
    pd.read_csv(hybrid_cm_path, index_col=0).to_csv(
        OUTPUT_DIR / "Hybrid_RF_Confusion_Matrix.csv"
    )
    import shutil
    shutil.copy2(
        OUTPUT_DIR / f"{hybrid_name}_Confusion_Matrix.png",
        OUTPUT_DIR / "Hybrid_RF_Confusion_Matrix.png"
    )

    cv_summary.to_csv(
        OUTPUT_DIR / "Hybrid_RF_CV_Summary.csv", index=False
    )

    print("\nCross-validation summary for proposed model:")
    print(cv_summary.to_string(index=False))
    print(f"\nAll result files saved in: {OUTPUT_DIR.resolve()}")
    print("Project execution completed.")


if __name__ == "__main__":
    main()


# ## 2. EuroSAT satellite classification (Feedback 1)
# The band ordering follows the original EuroSAT convention; TIFF metadata did not independently identify bands. The methodology is transferred, not the trained Covertype model.

# Notebook cell 5
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tifffile
from pathlib import Path

TIF_ROOT, RGB_ROOT = load_satellite_paths()
TIF_DIR = TIF_ROOT
RGB_DIR = RGB_ROOT if RGB_ROOT is not None else TIF_ROOT.parent / 'missing_rgb'
OUTPUT_DIR = RESULT_ROOT / 'EuroSAT_Results'
OUTPUT_DIR.mkdir(exist_ok=True)

classes = sorted([
    p.name for p in TIF_DIR.iterdir()
    if p.is_dir()
])

image_paths = sorted(TIF_DIR.rglob("*.tif"))

print("Number of classes:", len(classes))
print("Total images:", len(image_paths))

print("\nCLASS DISTRIBUTION")
print("-" * 40)

for cls in classes:
    count = len(list((TIF_DIR / cls).glob("*.tif")))
    print(f"{cls:25s}: {count}")

img = tifffile.imread(image_paths[0])

print("\nIMAGE DETAILS")
print("-" * 40)
print("Image:", image_paths[0].name)
print("Shape:", img.shape)
print("Data type:", img.dtype)
print("Minimum:", img.min())
print("Maximum:", img.max())

# Notebook cell 6
from PIL import Image

fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for ax, cls in zip(axes.ravel(), classes):

    paths = sorted((RGB_DIR / cls).glob("*.jpg"))
    if paths:
        image = Image.open(paths[0])
    else:
        arr = tifffile.imread(sorted((TIF_DIR / cls).glob("*.tif"))[0]).astype(np.float32)
        if arr.shape == (13,64,64): arr = arr.transpose(1,2,0)
        image = arr[:,:, [3,2,1]]
        lo, hi = np.percentile(image,[2,98])
        image = np.clip((image-lo)/(hi-lo+1e-8),0,1)

    ax.imshow(image)
    ax.set_title(cls, fontsize=11)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "EuroSAT_Classes.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(plt.gcf())

# Notebook cell 7
img = tifffile.imread(image_paths[0])

# Convert to height × width × channels format
if img.shape == (13, 64, 64):
    img = np.transpose(img, (1, 2, 0))

assert img.shape == (64, 64, 13), \
    f"Unexpected image shape: {img.shape}"

band_names = [
    "B1 - Coastal Aerosol",
    "B2 - Blue",
    "B3 - Green",
    "B4 - Red",
    "B5 - Red Edge 1",
    "B6 - Red Edge 2",
    "B7 - Red Edge 3",
    "B8 - NIR",
    "B9 - Water Vapour",
    "B10 - Cirrus",
    "B11 - SWIR 1",
    "B12 - SWIR 2",
    "B8A - Narrow NIR"
]

fig, axes = plt.subplots(3, 5, figsize=(15, 9))

for i, ax in enumerate(axes.ravel()):

    if i < 13:
        ax.imshow(img[:, :, i], cmap="gray")
        ax.set_title(band_names[i], fontsize=10)

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "Spectral_Bands.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(plt.gcf())

# Notebook cell 8
import rasterio

with rasterio.open(str(image_paths[0])) as src:

    print("Band count:", src.count)
    print("Band descriptions:", src.descriptions)
    print("Metadata:", src.tags())

    for i in range(1, src.count + 1):
        print(f"Band {i}: {src.tags(i)}")

# Notebook cell 9
import numpy as np
import pandas as pd
import tifffile

from skimage.feature import graycomatrix, graycoprops
from tqdm.auto import tqdm

# Corrected EuroSAT spectral band ordering
BANDS = [
    "B1", "B2", "B3", "B4", "B5",
    "B6", "B7", "B8", "B9", "B10",
    "B11", "B12", "B8A"
]

STATISTICS = ["Mean", "Std", "Median", "Min", "Max"]

TEXTURE_PROPERTIES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM"
]

# Generate feature names
feature_names = []

for stat in STATISTICS:
    for band in BANDS:
        feature_names.append(f"{band}_{stat}")

for index in ["NDVI", "NDWI", "NDBI"]:
    for stat in ["Mean", "Std", "Median"]:
        feature_names.append(f"{index}_{stat}")

for prop in TEXTURE_PROPERTIES:
    feature_names.append(f"Texture_{prop}")


def normalized_difference(a, b):
    return (a - b) / (a + b + 1e-8)


def extract_features(path):

    img = tifffile.imread(path).astype(np.float32)

    if img.shape == (13, 64, 64):
        img = np.transpose(img, (1, 2, 0))

    assert img.shape == (64, 64, 13)

    features = []

    # 1. Spectral statistical features (65)
    pixels = img.reshape(-1, 13)

    features.extend(np.mean(pixels, axis=0))
    features.extend(np.std(pixels, axis=0))
    features.extend(np.median(pixels, axis=0))
    features.extend(np.min(pixels, axis=0))
    features.extend(np.max(pixels, axis=0))

    # 2. Spectral index features (9)
    blue  = img[:, :, 1]
    green = img[:, :, 2]
    red   = img[:, :, 3]
    nir   = img[:, :, 7]
    swir  = img[:, :, 10]

    ndvi = normalized_difference(nir, red)
    ndwi = normalized_difference(green, nir)
    ndbi = normalized_difference(swir, nir)

    for index in [ndvi, ndwi, ndbi]:

        features.extend([
            np.mean(index),
            np.std(index),
            np.median(index)
        ])

    # 3. GLCM texture features (6)
    gray = (
        0.299 * red +
        0.587 * green +
        0.114 * blue
    )

    gray = (
        (gray - gray.min()) /
        (gray.max() - gray.min() + 1e-8)
    )

    gray = (gray * 31).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=32,
        symmetric=True,
        normed=True
    )

    for prop in TEXTURE_PROPERTIES:
        features.append(
            graycoprops(glcm, prop).mean()
        )

    return np.asarray(features, dtype=np.float32)


# Verify feature extraction on one image
sample_features = extract_features(image_paths[0])

print("=" * 50)
print("FEATURE EXTRACTION VERIFICATION")
print("=" * 50)

print("Image:", image_paths[0].name)
print("Spectral statistical features: 65")
print("Spectral index features: 9")
print("Texture features: 6")
print("Total extracted features:", len(sample_features))

assert len(sample_features) == len(feature_names) == 80
assert np.isfinite(sample_features).all()

display(pd.DataFrame({
    "Feature": feature_names,
    "Value": sample_features
}))

# Notebook cell 10
import time
from pathlib import Path

OUTPUT_DIR = RESULT_ROOT / "EuroSAT_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

start = time.time()

X_sat = np.zeros(
    (len(image_paths), len(feature_names)),
    dtype=np.float32
)

y_sat = []

for i, path in enumerate(
    tqdm(image_paths, desc="Extracting satellite features")
):

    X_sat[i] = extract_features(path)
    y_sat.append(path.parent.name)

y_sat = np.array(y_sat)

assert np.isfinite(X_sat).all(), \
    "Non-finite features found"

elapsed = time.time() - start

print("\n" + "=" * 50)
print("FEATURE EXTRACTION COMPLETED")
print("=" * 50)

print("Total images:", len(image_paths))
print("Feature matrix shape:", X_sat.shape)
print("Label vector shape:", y_sat.shape)
print("Number of classes:", len(np.unique(y_sat)))
print(f"Extraction time: {elapsed:.2f} seconds")
print(f"Extraction time: {elapsed/60:.2f} minutes")

# Create feature dataframe
sat_df = pd.DataFrame(
    X_sat,
    columns=feature_names
)

sat_df["Class"] = y_sat

# Save CSV file
sat_df.to_csv(
    OUTPUT_DIR / "EuroSAT_Features.csv",
    index=False
)

# Save NumPy feature matrix
np.savez_compressed(
    OUTPUT_DIR / "EuroSAT_Features.npz",
    X=X_sat,
    y=y_sat,
    feature_names=np.array(feature_names),
    paths=np.array([str(p) for p in image_paths])
)

print("\nCLASS DISTRIBUTION")
print("=" * 50)

print(sat_df["Class"].value_counts().sort_index())

print("\nSaved results to:", OUTPUT_DIR)

display(sat_df.head())

# Notebook cell 11
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

# Arrange bands in increasing wavelength order
plot_bands = [
    "B1", "B2", "B3", "B4", "B5",
    "B6", "B7", "B8", "B8A", "B9",
    "B10", "B11", "B12"
]

mean_features = [
    f"{band}_Mean" for band in plot_bands
]

fig, ax = plt.subplots(figsize=(12, 6))

markers = [
    "o", "s", "^", "D", "v",
    "P", "X", "*", "<", ">"
]

for i, cls in enumerate(classes):

    signature = sat_df.loc[
        sat_df["Class"] == cls,
        mean_features
    ].mean()

    ax.plot(
        plot_bands,
        signature.values,
        marker=markers[i],
        linewidth=1.6,
        markersize=4,
        label=cls
    )

ax.set_xlabel("Sentinel-2 Spectral Band")
ax.set_ylabel("Mean Spectral Pixel Value")

ax.set_title(
    "Spectral Signatures of Land-Cover Categories"
)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False
)

ax.grid(False)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "Spectral_Signatures.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_DIR / "Spectral_Signatures.pdf",
    bbox_inches="tight"
)

plt.close(plt.gcf())

# Notebook cell 12
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y_sat)

indices = np.arange(len(X_sat))

# 70% training, 30% temporary
idx_train, idx_temp = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=y_encoded
)

# Divide remaining data into validation and test
idx_val, idx_test = train_test_split(
    idx_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_encoded[idx_temp]
)

X_train = X_sat[idx_train]
X_val   = X_sat[idx_val]
X_test  = X_sat[idx_test]

y_train = y_encoded[idx_train]
y_val   = y_encoded[idx_val]
y_test  = y_encoded[idx_test]

print("=" * 50)
print("STRATIFIED DATA SPLITTING")
print("=" * 50)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)

split_df = pd.DataFrame({
    "Class": encoder.classes_,
    "Training": np.bincount(y_train),
    "Validation": np.bincount(y_val),
    "Testing": np.bincount(y_test)
})

display(split_df)

split_df.to_csv(
    OUTPUT_DIR / "Data_Split.csv",
    index=False
)

# Notebook cell 13
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

import time

start = time.time()

# Random Forest feature importance
rf_selector = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

rf_selector.fit(X_train, y_train)

rf_scores = rf_selector.feature_importances_

# Mutual Information
mi_scores = mutual_info_classif(
    X_train,
    y_train,
    random_state=SEED
)

# Min-max normalization
def normalize(scores):

    return (
        (scores - scores.min()) /
        (scores.max() - scores.min() + 1e-12)
    )

rf_normalized = normalize(rf_scores)
mi_normalized = normalize(mi_scores)

# Hybrid scoring
alpha = 0.5

hybrid_scores = (
    alpha * rf_normalized +
    (1 - alpha) * mi_normalized
)

# Rank features
ranked_indices = np.argsort(hybrid_scores)[::-1]

TOP_K = 10

selected_indices = ranked_indices[:TOP_K]

selected_features = [
    feature_names[i]
    for i in selected_indices
]

ranking_df = pd.DataFrame({
    "Feature": feature_names,
    "RF_Score": rf_normalized,
    "MI_Score": mi_normalized,
    "Hybrid_Score": hybrid_scores
})

ranking_df = ranking_df.sort_values(
    "Hybrid_Score",
    ascending=False
).reset_index(drop=True)

ranking_df.insert(
    0, "Rank", np.arange(1, len(ranking_df) + 1)
)

print("=" * 50)
print("HYBRID FEATURE SELECTION")
print("=" * 50)

print("Original features:", X_train.shape[1])
print("Selected features:", TOP_K)

print(
    "Feature reduction:",
    f"{(1 - TOP_K / X_train.shape[1])*100:.2f}%"
)

print(f"Execution time: {time.time()-start:.2f} seconds")

display(ranking_df.head(TOP_K))

ranking_df.to_csv(
    OUTPUT_DIR / "Hybrid_Feature_Ranking.csv",
    index=False
)

# Reduced feature matrices
X_train_selected = X_train[:, selected_indices]
X_val_selected   = X_val[:, selected_indices]
X_test_selected  = X_test[:, selected_indices]

# Notebook cell 14
top_features = ranking_df.head(10).iloc[::-1]

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.barh(
    top_features["Feature"],
    top_features["Hybrid_Score"],
    color="#2878B5",
    edgecolor="black",
    linewidth=0.5
)

for bar, value in zip(
    bars, top_features["Hybrid_Score"]
):

    ax.text(
        value + 0.015,
        bar.get_y() + bar.get_height()/2,
        f"{value:.3f}",
        va="center",
        fontsize=10
    )

ax.set_xlabel("Normalized Hybrid Feature Score")
ax.set_ylabel("Selected Features")

ax.set_title("Top 10 Hybrid Selected Features")

ax.set_xlim(0, 1.15)
ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "Hybrid_Top10_Features.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(plt.gcf())

# Notebook cell 15
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier
import time

def create_models():

    return {

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1
        ),

        "Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(
                class_weight="balanced",
                max_iter=5000,
                random_state=SEED
            )
        ),

        "KNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=5,
                weights="distance",
                n_jobs=-1
            )
        ),

        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            objective="multi:softprob",
            num_class=len(encoder.classes_),
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1
        )
    }


def calculate_metrics(y_true, y_pred):

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Macro_Precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_Recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    }


feature_sets = {
    "All 80": np.arange(X_train.shape[1]),
    "Hybrid 10": selected_indices
}

validation_results = []

for feature_type, columns in feature_sets.items():

    models = create_models()

    for model_name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {model_name} - {feature_type}")

        start = time.time()

        model.fit(
            X_train[:, columns],
            y_train
        )

        fit_time = time.time() - start

        start = time.time()

        y_pred = model.predict(
            X_val[:, columns]
        )

        prediction_time = time.time() - start

        metrics = calculate_metrics(y_val, y_pred)

        result = {
            "Model": model_name,
            "Feature_Set": feature_type,
            "Number_of_Features": len(columns),
            **metrics,
            "Fit_Time": fit_time,
            "Prediction_Time": prediction_time
        }

        validation_results.append(result)

        print(f"Accuracy       : {metrics['Accuracy']*100:.4f}%")
        print(f"Macro Precision: {metrics['Macro_Precision']*100:.4f}%")
        print(f"Macro Recall   : {metrics['Macro_Recall']*100:.4f}%")
        print(f"Macro F1       : {metrics['Macro_F1']*100:.4f}%")
        print(f"Training time  : {fit_time:.2f} seconds")


val_results_df = pd.DataFrame(validation_results)

val_results_df.to_csv(
    OUTPUT_DIR / "Satellite_Validation_Results.csv",
    index=False
)

print("\n" + "=" * 70)
print("SATELLITE CLASSIFICATION - VALIDATION RESULTS")
print("=" * 70)

display(val_results_df.round(5))

# Select the best configuration using validation data only
best_config = val_results_df.loc[
    val_results_df["Macro_F1"].idxmax()
]

print("\nBEST VALIDATION CONFIGURATION")
print(best_config)

# Notebook cell 16
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

import joblib

# Combine training and validation datasets
X_final = np.vstack([X_train, X_val])
y_final = np.concatenate([y_train, y_val])

print("=" * 60)
print("FINAL INDEPENDENT TEST EVALUATION")
print("=" * 60)

print("Final training samples:", len(y_final))
print("Independent test samples:", len(y_test))

test_results = []
test_predictions = {}
trained_models = {}

for feature_type, columns in feature_sets.items():

    models = create_models()

    for model_name, model in models.items():

        model_key = f"{model_name} - {feature_type}"

        print("\n" + "=" * 60)
        print("Training:", model_key)

        start = time.time()

        model.fit(
            X_final[:, columns],
            y_final
        )

        fit_time = time.time() - start

        start = time.time()

        y_pred = model.predict(
            X_test[:, columns]
        )

        prediction_time = time.time() - start

        metrics = calculate_metrics(y_test, y_pred)

        result = {
            "Model": model_name,
            "Feature_Set": feature_type,
            "Number_of_Features": len(columns),
            **metrics,
            "Fit_Time": fit_time,
            "Prediction_Time": prediction_time
        }

        test_results.append(result)

        test_predictions[model_key] = y_pred
        trained_models[model_key] = model

        print(f"Test Accuracy   : {metrics['Accuracy']*100:.4f}%")
        print(f"Macro Precision : {metrics['Macro_Precision']*100:.4f}%")
        print(f"Macro Recall    : {metrics['Macro_Recall']*100:.4f}%")
        print(f"Macro F1        : {metrics['Macro_F1']*100:.4f}%")
        print(f"Training Time   : {fit_time:.2f} seconds")

        # Save individual classification reports
        report = classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(encoder.classes_)),
            target_names=encoder.classes_,
            output_dict=True,
            zero_division=0
        )

        safe_name = model_key.replace(" ", "_")

        pd.DataFrame(report).transpose().to_csv(
            OUTPUT_DIR / f"Report_{safe_name}.csv"
        )

        # Save individual confusion matrices
        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=np.arange(len(encoder.classes_))
        )

        pd.DataFrame(
            cm,
            index=encoder.classes_,
            columns=encoder.classes_
        ).to_csv(
            OUTPUT_DIR / f"CM_{safe_name}.csv"
        )


test_results_df = pd.DataFrame(test_results)

test_results_df.to_csv(
    OUTPUT_DIR / "Satellite_Test_Results.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL SATELLITE CLASSIFICATION RESULTS")
print("=" * 70)

display(test_results_df.round(5))

# Save predictions from all eight configurations
predictions_df = pd.DataFrame({
    "Image_Path": [str(image_paths[i]) for i in idx_test],
    "True_Class": encoder.inverse_transform(y_test)
})

for key, predictions in test_predictions.items():

    predictions_df[key] = encoder.inverse_transform(
        predictions
    )

predictions_df.to_csv(
    OUTPUT_DIR / "Satellite_Test_Predictions.csv",
    index=False
)

# Select deployment model based on validation performance
best_key = (
    f"{best_config['Model']} - "
    f"{best_config['Feature_Set']}"
)

best_model = trained_models[best_key]
best_columns = feature_sets[best_config["Feature_Set"]]
best_predictions = test_predictions[best_key]

# Save trained model and preprocessing information
joblib.dump(
    {
        "model": best_model,
        "selected_indices": best_columns,
        "feature_names": feature_names,
        "label_encoder": encoder,
        "band_order": BANDS
    },
    OUTPUT_DIR / "Best_Satellite_Model.joblib"
)

print("\nVALIDATION-SELECTED MODEL:", best_key)

print(
    classification_report(
        y_test,
        best_predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

# Notebook cell 17
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

MODEL_ORDER = [
    "Random Forest",
    "Linear SVM",
    "KNN",
    "XGBoost"
]

COLORS = ["#2878B5", "#E07A28"]


def save_figure(fig, name):

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(plt.gcf())
    plt.close(fig)


# ================================================
# 1. INDIVIDUAL PERFORMANCE COMPARISON PLOTS
# ================================================

metrics_to_plot = {
    "Accuracy": "Accuracy",
    "Macro_Precision": "Macro Precision",
    "Macro_Recall": "Macro Recall",
    "Macro_F1": "Macro F1-Score"
}

for metric, label in metrics_to_plot.items():

    pivot = test_results_df.pivot(
        index="Model",
        columns="Feature_Set",
        values=metric
    ).reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(MODEL_ORDER))
    width = 0.35

    bars1 = ax.bar(
        x - width/2,
        pivot["All 80"] * 100,
        width,
        label="All 80 Features",
        color=COLORS[0],
        edgecolor="black",
        linewidth=0.5
    )

    bars2 = ax.bar(
        x + width/2,
        pivot["Hybrid 10"] * 100,
        width,
        label="Hybrid 10 Features",
        color=COLORS[1],
        edgecolor="black",
        linewidth=0.5
    )

    for bars in [bars1, bars2]:

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9
        )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)

    ax.set_ylabel(f"{label} (%)")
    ax.set_title(f"Satellite Classification - {label}")

    ax.set_ylim(0, 110)

    ax.legend(loc="lower right", frameon=False)
    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_figure(fig, f"Comparison_{metric}")


# ================================================
# 2. COMBINED PERFORMANCE COMPARISON
# ================================================

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, (metric, label) in zip(
    axes.ravel(),
    metrics_to_plot.items()
):

    pivot = test_results_df.pivot(
        index="Model",
        columns="Feature_Set",
        values=metric
    ).reindex(MODEL_ORDER)

    x = np.arange(len(MODEL_ORDER))
    width = 0.35

    b1 = ax.bar(
        x - width/2,
        pivot["All 80"] * 100,
        width,
        color=COLORS[0],
        label="All 80"
    )

    b2 = ax.bar(
        x + width/2,
        pivot["Hybrid 10"] * 100,
        width,
        color=COLORS[1],
        label="Hybrid 10"
    )

    ax.bar_label(b1, fmt="%.1f", fontsize=8)
    ax.bar_label(b2, fmt="%.1f", fontsize=8)

    ax.set_xticks(x)

    ax.set_xticklabels(
        ["RF", "SVM", "KNN", "XGBoost"]
    )

    ax.set_ylabel(f"{label} (%)")
    ax.set_ylim(0, 110)
    ax.set_title(label)

    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

handles, labels = axes[0, 0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

save_figure(fig, "Combined_Performance")


# ================================================
# 3. COMPUTATIONAL TIME COMPARISON
# ================================================

for metric, title in [
    ("Fit_Time", "Training Time"),
    ("Prediction_Time", "Prediction Time")
]:

    pivot = test_results_df.pivot(
        index="Model",
        columns="Feature_Set",
        values=metric
    ).reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5))

    x = np.arange(len(MODEL_ORDER))
    width = 0.35

    b1 = ax.bar(
        x - width/2,
        pivot["All 80"],
        width,
        color=COLORS[0],
        label="All 80 Features"
    )

    b2 = ax.bar(
        x + width/2,
        pivot["Hybrid 10"],
        width,
        color=COLORS[1],
        label="Hybrid 10 Features"
    )

    ax.bar_label(b1, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(b2, fmt="%.3f", padding=3, fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER)

    ax.set_ylabel("Time (seconds)")
    ax.set_title(title + " Comparison")

    ax.set_ylim(
        0,
        max(pivot.max()) * 1.25
    )

    ax.legend(frameon=False)
    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_figure(fig, f"Comparison_{metric}")


# ================================================
# 4. CONFUSION MATRICES FOR ALL EIGHT MODELS
# ================================================

short_classes = [
    "Annual Crop",
    "Forest",
    "Herb. Veg.",
    "Highway",
    "Industrial",
    "Pasture",
    "Perm. Crop",
    "Residential",
    "River",
    "Sea/Lake"
]

for key, predictions in test_predictions.items():

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_classes,
        yticklabels=short_classes,
        linewidths=0.3,
        square=True,
        cbar=True,
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(key)

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    safe_name = key.replace(" ", "_")

    save_figure(
        fig,
        f"Confusion_Matrix_{safe_name}"
    )


# ================================================
# 5. CLASS-WISE PERFORMANCE OF SELECTED MODEL
# ================================================

report = classification_report(
    y_test,
    best_predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0
)

classwise_df = pd.DataFrame(report).transpose()

classwise_df = classwise_df.loc[
    encoder.classes_,
    ["precision", "recall", "f1-score"]
]

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    classwise_df * 100,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=100,
    linewidths=0.5,
    cbar_kws={"label": "Performance (%)"},
    ax=ax
)

ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Land-Cover Category")

ax.set_title(
    f"Class-wise Performance\n{best_key}"
)

plt.yticks(rotation=0)

plt.tight_layout()

save_figure(fig, "Classwise_Performance")

print("\nAll performance plots saved to:", OUTPUT_DIR)

# Notebook cell 18
from PIL import Image

rng = np.random.default_rng(SEED)

# Select two independent test images from each class
sample_positions = []

for class_id in range(len(encoder.classes_)):

    candidates = np.where(y_test == class_id)[0]

    selected = rng.choice(
        candidates,
        size=2,
        replace=False
    )

    sample_positions.extend(selected)

fig, axes = plt.subplots(
    4, 5,
    figsize=(17, 14)
)

demo_results = []

for ax, position in zip(
    axes.ravel(),
    sample_positions
):

    original_index = idx_test[position]

    tif_path = image_paths[original_index]

    # Extract features directly from satellite image
    features = extract_features(tif_path)

    model_input = features[
        best_columns
    ].reshape(1, -1)

    # Predict land-cover category
    prediction = best_model.predict(
        model_input
    )[0]

    predicted_class = encoder.inverse_transform(
        [prediction]
    )[0]

    true_class = encoder.inverse_transform(
        [y_test[position]]
    )[0]

    # Obtain model confidence if supported
    confidence = None

    if hasattr(best_model, "predict_proba"):

        probabilities = best_model.predict_proba(
            model_input
        )[0]

        confidence = float(np.max(probabilities))

    # Load corresponding RGB image for visualization
    rgb_path = (
        RGB_DIR /
        tif_path.parent.name /
        (tif_path.stem + ".jpg")
    )

    if rgb_path.exists():

        rgb_image = Image.open(rgb_path)

    else:

        img = tifffile.imread(
            tif_path
        ).astype(np.float32)

        if img.shape == (13, 64, 64):
            img = np.transpose(img, (1, 2, 0))

        rgb_image = img[:, :, [3, 2, 1]]

        low = np.percentile(rgb_image, 2)
        high = np.percentile(rgb_image, 98)

        rgb_image = np.clip(
            (rgb_image - low) /
            (high - low + 1e-8),
            0, 1
        )

    correct = predicted_class == true_class

    title_color = (
        "#137333" if correct else "#C62828"
    )

    ax.imshow(rgb_image)

    title = (
        f"True: {true_class}\n"
        f"Pred: {predicted_class}"
    )

    if confidence is not None:

        title += f"\nScore: {confidence*100:.1f}%"

    ax.set_title(
        title,
        fontsize=10,
        color=title_color
    )

    ax.axis("off")

    demo_results.append({
        "Image": tif_path.name,
        "True_Class": true_class,
        "Predicted_Class": predicted_class,
        "Confidence": confidence,
        "Correct": correct
    })


fig.suptitle(
    f"Satellite Image Classification Using {best_key}",
    fontsize=16
)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)

save_figure(
    fig,
    "Satellite_Image_Predictions"
)

demo_df = pd.DataFrame(demo_results)

demo_df.to_csv(
    OUTPUT_DIR / "Satellite_Demo_Predictions.csv",
    index=False
)

print("=" * 60)
print("SATELLITE IMAGE CLASSIFICATION DEMONSTRATION")
print("=" * 60)

print("Selected model:", best_key)
print("Input: 64 x 64 x 13 multispectral image")
print("Extracted features:", len(feature_names))
print("Features used by model:", len(best_columns))

print(
    "Correctly classified demonstration images:",
    demo_df["Correct"].sum(),
    "/",
    len(demo_df)
)

display(demo_df)

# Notebook cell 19
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import mutual_info_classif

# Development data only
X_cv = np.vstack([X_train, X_val])
y_cv = np.concatenate([y_train, y_val])

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

cv_results = []

for fold, (train_idx, val_idx) in enumerate(
    skf.split(X_cv, y_cv), 1
):

    print("\n" + "=" * 60)
    print(f"FOLD {fold}/5")
    print("=" * 60)

    Xtr = X_cv[train_idx]
    Xva = X_cv[val_idx]

    ytr = y_cv[train_idx]
    yva = y_cv[val_idx]

    # Hybrid feature selection within training fold
    selector = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    selector.fit(Xtr, ytr)

    rf_scores = selector.feature_importances_

    mi_scores = mutual_info_classif(
        Xtr,
        ytr,
        random_state=SEED
    )

    rf_norm = (
        (rf_scores - rf_scores.min()) /
        (np.ptp(rf_scores) + 1e-12)
    )

    mi_norm = (
        (mi_scores - mi_scores.min()) /
        (np.ptp(mi_scores) + 1e-12)
    )

    hybrid_scores_cv = 0.5 * rf_norm + 0.5 * mi_norm

    top10_cv = np.argsort(
        hybrid_scores_cv
    )[::-1][:10]

    fold_feature_sets = {
        "All 80": np.arange(Xtr.shape[1]),
        "Hybrid 10": top10_cv
    }

    for feature_type, columns in fold_feature_sets.items():

        model = create_models()["XGBoost"]

        start = time.time()

        model.fit(Xtr[:, columns], ytr)

        fit_time = time.time() - start

        predictions = model.predict(
            Xva[:, columns]
        )

        metrics = calculate_metrics(
            yva,
            predictions
        )

        cv_results.append({
            "Fold": fold,
            "Feature_Set": feature_type,
            **metrics,
            "Fit_Time": fit_time
        })

        print(f"\nXGBoost - {feature_type}")
        print(f"Accuracy : {metrics['Accuracy']*100:.4f}%")
        print(f"Macro F1 : {metrics['Macro_F1']*100:.4f}%")
        print(f"Fit Time : {fit_time:.2f} seconds")


cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    OUTPUT_DIR / "Five_Fold_CV_Results.csv",
    index=False
)

print("\nFIVE-FOLD CROSS-VALIDATION RESULTS")

display(cv_df.round(5))

summary_df = cv_df.groupby("Feature_Set")[
    [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1"
    ]
].agg(["mean", "std"]) * 100

print("\nMEAN AND STANDARD DEVIATION (%)")

display(summary_df.round(4))

summary_df.to_csv(
    OUTPUT_DIR / "Five_Fold_CV_Summary.csv"
)

for feature_type in ["All 80", "Hybrid 10"]:

    subset = cv_df[
        cv_df["Feature_Set"] == feature_type
    ]

    print(f"\nXGBoost - {feature_type}")

    for metric in [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1"
    ]:

        mean = subset[metric].mean() * 100
        std = subset[metric].std() * 100

        print(f"{metric}: {mean:.4f} ± {std:.4f}%")

# Notebook cell 20
fig, ax = plt.subplots(figsize=(9, 5))

for feature_type, color, marker in [
    ("All 80", "#2878B5", "o"),
    ("Hybrid 10", "#E07A28", "s")
]:

    subset = cv_df[
        cv_df["Feature_Set"] == feature_type
    ]

    ax.plot(
        subset["Fold"],
        subset["Accuracy"] * 100,
        marker=marker,
        color=color,
        linewidth=2,
        markersize=7,
        label=feature_type
    )

ax.set_xlabel("Fold")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Five-Fold Cross-Validation — XGBoost")

ax.set_xticks(range(1, 6))
ax.legend(frameon=False)

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Five_Fold_CV_Comparison")

del trained_models, best_model
gc.collect()

# ## 3. Class balancing (Feedback 2)
# Resampling is restricted to training data; validation and test distributions remain unchanged.

# Notebook cell 22
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os
import gzip
import zipfile

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler

SEED = 42

OUTPUT_DIR = RESULT_ROOT / "Covertype_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = load_cover()

# Original 10 quantitative features
feature_names = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points"
]

# Four wilderness attributes
feature_names += [
    f"Wilderness_Area{i}"
    for i in range(1, 5)
]

# Forty soil attributes
feature_names += [
    f"Soil_Type{i}"
    for i in range(1, 41)
]

df.columns = feature_names + ["Cover_Type"]

# Separate features and target
X = df[feature_names].astype(np.float32)
y = df["Cover_Type"].astype(int).to_numpy()

class_names = [
    "Spruce/Fir",
    "Lodgepole Pine",
    "Ponderosa Pine",
    "Cottonwood/Willow",
    "Aspen",
    "Douglas-fir",
    "Krummholz"
]

# Verify dataset
assert X.shape == (581012, 54)
assert set(np.unique(y)) == set(range(1, 8))
assert X.isnull().sum().sum() == 0

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Total samples:", X.shape[0])
print("Total features:", X.shape[1])
print("Number of classes:", len(np.unique(y)))
print("Missing values:", X.isnull().sum().sum())
print("Available CPU cores:", os.cpu_count())

display(X.head())

print("\nCLASS DISTRIBUTION")

display(
    pd.Series(y)
    .value_counts()
    .sort_index()
    .rename("Samples")
    .to_frame()
)

del df

# Notebook cell 23
counts = pd.Series(y).value_counts().sort_index()

distribution_df = pd.DataFrame({
    "Class": counts.index,
    "Forest_Type": class_names,
    "Samples": counts.values,
    "Percentage": counts.values / len(y) * 100
})

display(distribution_df.round(4))

imbalance_ratio = counts.max() / counts.min()

print(f"Imbalance ratio: {imbalance_ratio:.2f}:1")

# IEEE-style plotting settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})

# Function to save all future plots
def save_figure(fig, name):

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(plt.gcf())
    plt.close(fig)


colors = [
    "#2878B5",
    "#2878B5",
    "#2878B5",
    "#E07A28",
    "#E07A28",
    "#2878B5",
    "#2878B5"
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.barh(
    class_names,
    counts.values,
    color=colors,
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(
    bars,
    labels=[
        f"{v:,} ({v/len(y)*100:.2f}%)"
        for v in counts.values
    ],
    padding=5,
    fontsize=10
)

ax.invert_yaxis()

ax.set_xlabel("Number of Samples")
ax.set_ylabel("Forest Cover Type")
ax.set_title("Original Covertype Class Distribution")

ax.set_xlim(0, counts.max() * 1.30)

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Original_Class_Distribution")

distribution_df.to_csv(
    OUTPUT_DIR / "Original_Class_Distribution.csv",
    index=False
)

# Notebook cell 24
indices = np.arange(len(y))

# 70% training and 30% temporary
idx_train, idx_temp = train_test_split(
    indices,
    test_size=0.30,
    random_state=SEED,
    stratify=y
)

# 15% validation and 15% testing
idx_val, idx_test = train_test_split(
    idx_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y[idx_temp]
)

# Feature matrices
X_train = X.iloc[idx_train].to_numpy()
X_val = X.iloc[idx_val].to_numpy()
X_test = X.iloc[idx_test].to_numpy()

# Class labels
y_train = y[idx_train]
y_val = y[idx_val]
y_test = y[idx_test]

print("=" * 60)
print("STRATIFIED DATA SPLITTING")
print("=" * 60)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

split_df = pd.DataFrame({
    "Class": np.arange(1, 8),
    "Forest_Type": class_names,

    "Training": np.bincount(
        y_train, minlength=8
    )[1:],

    "Validation": np.bincount(
        y_val, minlength=8
    )[1:],

    "Testing": np.bincount(
        y_test, minlength=8
    )[1:]
})

split_df["Total"] = (
    split_df["Training"] +
    split_df["Validation"] +
    split_df["Testing"]
)

display(split_df)

# Training class weights
training_counts = np.bincount(
    y_train, minlength=8
)[1:]

class_weights = len(y_train) / (
    7 * training_counts
)

weights_df = pd.DataFrame({
    "Class": np.arange(1, 8),
    "Forest_Type": class_names,
    "Training_Samples": training_counts,
    "Class_Weight": class_weights
})

print("\nTRAINING CLASS WEIGHTS")

display(weights_df.round(4))

# Save results
split_df.to_csv(
    OUTPUT_DIR / "Data_Split.csv",
    index=False
)

weights_df.to_csv(
    OUTPUT_DIR / "Training_Class_Weights.csv",
    index=False
)

np.savez_compressed(
    OUTPUT_DIR / "Split_Indices.npz",
    idx_train=idx_train,
    idx_val=idx_val,
    idx_test=idx_test
)

# Notebook cell 25
print("=" * 60)
print("HYBRID RF + MI FEATURE SELECTION")
print("=" * 60)

start_time = time.time()

# 1. Random Forest feature importance
print("\nCalculating Random Forest importance...")

rf_selector = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

rf_selector.fit(X_train, y_train)

rf_scores = rf_selector.feature_importances_

print("Random Forest importance completed.")

# 2. Mutual Information
print("\nCalculating Mutual Information...")

# First 10 features are quantitative.
# Remaining 44 features are discrete binary attributes.
discrete_mask = np.array(
    [False] * 10 + [True] * 44
)

mi_scores = mutual_info_classif(
    X_train,
    y_train,
    discrete_features=discrete_mask,
    random_state=SEED
)

print("Mutual Information completed.")

# 3. Normalize both scores
def normalize_scores(scores):

    return (
        (scores - scores.min()) /
        (scores.max() - scores.min() + 1e-12)
    )

rf_norm = normalize_scores(rf_scores)
mi_norm = normalize_scores(mi_scores)

# 4. Hybrid feature ranking
ALPHA = 0.5
TOP_K = 10

hybrid_scores = (
    ALPHA * rf_norm +
    (1 - ALPHA) * mi_norm
)

ranked_indices = np.argsort(
    hybrid_scores
)[::-1]

selected_indices = ranked_indices[:TOP_K]

selected_features = [
    feature_names[i]
    for i in selected_indices
]

ranking_df = pd.DataFrame({
    "Rank": np.arange(1, len(feature_names) + 1),
    "Feature": np.array(feature_names)[ranked_indices],
    "RF_Score": rf_norm[ranked_indices],
    "MI_Score": mi_norm[ranked_indices],
    "Hybrid_Score": hybrid_scores[ranked_indices]
})

print("\nTOP 10 SELECTED FEATURES")

display(ranking_df.head(10).round(6))

# 5. Reduced feature matrices
X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]
X_test_selected = X_test[:, selected_indices]

print("\nREDUCED DATASET DIMENSIONS")

print("Training:", X_train_selected.shape)
print("Validation:", X_val_selected.shape)
print("Testing:", X_test_selected.shape)

reduction = (1 - TOP_K / len(feature_names)) * 100

print(f"\nFeature reduction: {reduction:.2f}%")

print(
    f"Total execution time: "
    f"{time.time() - start_time:.2f} seconds"
)

# 6. Save feature ranking
ranking_df.to_csv(
    OUTPUT_DIR / "Hybrid_Feature_Ranking.csv",
    index=False
)

np.save(
    OUTPUT_DIR / "Selected_Feature_Indices.npy",
    selected_indices
)

# 7. Plot selected features
top_df = ranking_df.head(10)

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    top_df["Feature"],
    top_df["Hybrid_Score"],
    color="#2878B5",
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(
    bars,
    fmt="%.4f",
    padding=5,
    fontsize=10
)

ax.invert_yaxis()

ax.set_xlabel("Normalized Hybrid Importance")
ax.set_ylabel("Selected Features")
ax.set_title("Top 10 Hybrid-Selected Features")

ax.set_xlim(
    0,
    top_df["Hybrid_Score"].max() * 1.2
)

ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Hybrid_Top10_Features")

# Notebook cell 26
from sklearn.utils.class_weight import compute_class_weight

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

weight_dict = dict(zip(classes, weights))

print("=" * 60)
print("METHOD 1: CLASS WEIGHTING")
print("=" * 60)

for c, w in weight_dict.items():
    print(
        f"Class {c} - {class_names[c-1]:20s}: "
        f"{w:.4f}"
    )

print("\nTraining samples:", len(y_train))
print("No samples added or removed.")

# Notebook cell 27
print("=" * 60)
print("METHOD 2: RANDOM OVERSAMPLING")
print("=" * 60)

start = time.time()

original_counts = pd.Series(
    y_train
).value_counts().sort_index()

oversampling_strategy = {
    int(c): 25000
    for c, count in original_counts.items()
    if count < 25000
}

ros = RandomOverSampler(
    sampling_strategy=oversampling_strategy,
    random_state=SEED
)

X_ros, y_ros = ros.fit_resample(
    X_train_selected,
    y_train
)

ros_counts = pd.Series(
    y_ros
).value_counts().sort_index()

ros_df = pd.DataFrame({
    "Forest_Type": class_names,
    "Before": original_counts.values,
    "After": ros_counts.values
})

display(ros_df)

print("Original samples:", len(y_train))
print("Oversampled samples:", len(y_ros))
print("Added samples:", len(y_ros) - len(y_train))
print(f"Execution time: {time.time()-start:.2f} seconds")

ros_df.to_csv(
    OUTPUT_DIR / "Random_Oversampling_Distribution.csv",
    index=False
)

# Notebook cell 28
print("=" * 60)
print("METHOD 3: RANDOM UNDERSAMPLING")
print("=" * 60)

start = time.time()

undersampling_strategy = {
    int(c): 50000
    for c, count in original_counts.items()
    if count > 50000
}

rus = RandomUnderSampler(
    sampling_strategy=undersampling_strategy,
    random_state=SEED
)

X_rus, y_rus = rus.fit_resample(
    X_train_selected,
    y_train
)

rus_counts = pd.Series(
    y_rus
).value_counts().sort_index()

rus_df = pd.DataFrame({
    "Forest_Type": class_names,
    "Before": original_counts.values,
    "After": rus_counts.values
})

display(rus_df)

print("Original samples:", len(y_train))
print("Undersampled samples:", len(y_rus))
print("Removed samples:", len(y_train) - len(y_rus))
print(f"Execution time: {time.time()-start:.2f} seconds")

rus_df.to_csv(
    OUTPUT_DIR / "Random_Undersampling_Distribution.csv",
    index=False
)

# Notebook cell 29
from sklearn.preprocessing import StandardScaler

print("=" * 60)
print("METHOD 4: SMOTENC")
print("=" * 60)

start = time.time()

# Identify quantitative features
continuous_positions = [
    i for i, name in enumerate(selected_features)
    if not name.startswith(
        ("Wilderness_Area", "Soil_Type")
    )
]

# Identify categorical features
w1 = selected_features.index("Wilderness_Area1")
w4 = selected_features.index("Wilderness_Area4")
s10 = selected_features.index("Soil_Type10")

# Combine wilderness indicators
# 0 = Other wilderness area
# 1 = Wilderness Area 1
# 2 = Wilderness Area 4

wilderness_category = (
    X_train_selected[:, w1] +
    2 * X_train_selected[:, w4]
)

assert np.all(
    np.isin(wilderness_category, [0, 1, 2])
)

# Standardize continuous features
smote_scaler = StandardScaler()

X_continuous = smote_scaler.fit_transform(
    X_train_selected[:, continuous_positions]
)

# Construct mixed numerical and categorical matrix
X_mixed = np.column_stack([
    X_continuous,
    wilderness_category,
    X_train_selected[:, s10]
])

categorical_positions = [
    len(continuous_positions),
    len(continuous_positions) + 1
]

print("Continuous attributes:", len(continuous_positions))
print("Categorical attributes:", len(categorical_positions))
print("Generating synthetic samples...")

smotenc = SMOTENC(
    categorical_features=categorical_positions,
    sampling_strategy=oversampling_strategy,
    random_state=SEED,
    k_neighbors=5
)

X_mixed_resampled, y_smote = smotenc.fit_resample(
    X_mixed,
    y_train
)

# Restore original 10-feature representation
X_smote = np.zeros(
    (len(y_smote), len(selected_features)),
    dtype=np.float32
)

# Restore continuous attributes
X_smote[:, continuous_positions] = (
    smote_scaler.inverse_transform(
        X_mixed_resampled[:, :len(continuous_positions)]
    )
)

# Restore wilderness indicators
wilderness_resampled = X_mixed_resampled[
    :, categorical_positions[0]
]

X_smote[:, w1] = (
    wilderness_resampled == 1
).astype(np.float32)

X_smote[:, w4] = (
    wilderness_resampled == 2
).astype(np.float32)

# Restore soil indicator
X_smote[:, s10] = X_mixed_resampled[
    :, categorical_positions[1]
]

# Verify categorical validity
assert np.all(
    X_smote[:, w1] + X_smote[:, w4] <= 1
)

for position in [w1, w4, s10]:

    assert np.all(
        np.isin(X_smote[:, position], [0, 1])
    )

smote_counts = pd.Series(
    y_smote
).value_counts().sort_index()

smote_df = pd.DataFrame({
    "Forest_Type": class_names,
    "Before": original_counts.values,
    "After": smote_counts.values
})

display(smote_df)

print("Original samples:", len(y_train))
print("SMOTENC samples:", len(y_smote))
print("Synthetic samples:", len(y_smote) - len(y_train))
print("Categorical validity: PASSED")
print(f"Execution time: {time.time()-start:.2f} seconds")

smote_df.to_csv(
    OUTPUT_DIR / "SMOTENC_Distribution.csv",
    index=False
)

# Notebook cell 30
balancing_distribution = pd.DataFrame({
    "Forest_Type": class_names,
    "Original": original_counts.values,
    "Class Weighting": original_counts.values,
    "Oversampling": ros_counts.values,
    "Undersampling": rus_counts.values,
    "SMOTENC": smote_counts.values
})

display(balancing_distribution)

balancing_distribution.to_csv(
    OUTPUT_DIR / "All_Balancing_Distributions.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(13, 6))

positions = np.arange(7)
width = 0.20

methods = [
    "Original",
    "Oversampling",
    "Undersampling",
    "SMOTENC"
]

colors = [
    "#2878B5",
    "#E07A28",
    "#29966F",
    "#9467BD"
]

for i, (method, color) in enumerate(
    zip(methods, colors)
):

    ax.bar(
        positions + (i - 1.5) * width,
        balancing_distribution[method],
        width=width,
        label=method,
        color=color,
        edgecolor="black",
        linewidth=0.4
    )

ax.set_xticks(positions)

ax.set_xticklabels(
    class_names,
    rotation=25,
    ha="right"
)

ax.set_xlabel("Forest Cover Type")
ax.set_ylabel("Number of Training Samples")

ax.set_title(
    "Class Distribution Before and After Balancing"
)

ax.legend(frameon=False, ncol=2)

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Class_Balancing_Comparison")

# Imbalance ratio comparison
imbalance_results = []

for method in balancing_distribution.columns[1:]:

    values = balancing_distribution[method]

    imbalance_results.append({
        "Method": method,
        "Total_Samples": values.sum(),
        "Imbalance_Ratio": values.max() / values.min()
    })

imbalance_df = pd.DataFrame(imbalance_results)

print("\nIMBALANCE RATIO COMPARISON")

display(imbalance_df.round(4))

imbalance_df.to_csv(
    OUTPUT_DIR / "Imbalance_Ratio_Comparison.csv",
    index=False
)

# Notebook cell 31
import gc
import joblib

MODEL_DIR = OUTPUT_DIR / "Models"
MODEL_DIR.mkdir(exist_ok=True)

# Define five experimental configurations
configurations = {
    "Without Balancing": (
        X_train_selected,
        y_train,
        None
    ),

    "Class Weighting": (
        X_train_selected,
        y_train,
        "balanced"
    ),

    "Random Oversampling": (
        X_ros,
        y_ros,
        None
    ),

    "Random Undersampling": (
        X_rus,
        y_rus,
        None
    ),

    "SMOTENC": (
        X_smote,
        y_smote,
        None
    )
}

def calculate_metrics(y_true, y_pred):

    class_recalls = recall_score(
        y_true,
        y_pred,
        labels=np.arange(1, 8),
        average=None,
        zero_division=0
    )

    return {
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Macro_Precision": precision_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_Recall": recall_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        ),

        "Weighted_F1": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),

        "Cottonwood_Recall": class_recalls[3],

        "Aspen_Recall": class_recalls[4],

        "Minority_Recall": np.mean(
            class_recalls[[3, 4]]
        )
    }


validation_results = []
model_paths = {}

total_start = time.time()

for name, (Xtr, ytr, weights) in configurations.items():

    print("\n" + "=" * 65)
    print("TRAINING:", name)
    print("=" * 65)

    print("Training samples:", len(ytr))

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight=weights,
        random_state=SEED,
        n_jobs=-1
    )

    start = time.time()

    model.fit(Xtr, ytr)

    fit_time = time.time() - start

    start = time.time()

    predictions = model.predict(
        X_val_selected
    )

    prediction_time = time.time() - start

    metrics = calculate_metrics(
        y_val,
        predictions
    )

    validation_results.append({
        "Method": name,
        "Training_Samples": len(ytr),
        **metrics,
        "Fit_Time": fit_time,
        "Prediction_Time": prediction_time
    })

    for metric, value in metrics.items():

        print(f"{metric:22s}: {value*100:.4f}%")

    print(f"Training time: {fit_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.2f} seconds")

    # Save trained model
    filename = name.replace(" ", "_") + ".joblib"

    model_path = MODEL_DIR / filename

    joblib.dump(model, model_path, compress=3)

    model_paths[name] = model_path

    # Save intermediate results
    pd.DataFrame(validation_results).to_csv(
        OUTPUT_DIR / "Balancing_Validation_Results.csv",
        index=False
    )

    del model
    gc.collect()


validation_df = pd.DataFrame(validation_results)

print("\n" + "=" * 65)
print("FINAL VALIDATION RESULTS")
print("=" * 65)

display(validation_df.round(6))

best_method = validation_df.loc[
    validation_df["Macro_F1"].idxmax(),
    "Method"
]

print("\nBest method based on Macro F1:", best_method)

print(
    f"Total execution time: "
    f"{(time.time()-total_start)/60:.2f} minutes"
)

# Notebook cell 32
test_results = []
test_predictions = {}
classwise_results = []

for name, model_path in model_paths.items():

    print("\n" + "=" * 65)
    print("TESTING:", name)
    print("=" * 65)

    model = joblib.load(model_path)

    start = time.time()

    predictions = model.predict(
        X_test_selected
    )

    prediction_time = time.time() - start

    test_predictions[name] = predictions

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    test_results.append({
        "Method": name,
        **metrics,
        "Prediction_Time": prediction_time
    })

    for metric, value in metrics.items():

        print(f"{metric:22s}: {value*100:.4f}%")

    # Detailed classification report
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(1, 8),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).T

    display(report_df.round(4))

    safe_name = name.replace(" ", "_")

    report_df.to_csv(
        OUTPUT_DIR / f"Report_{safe_name}.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(1, 8)
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        OUTPUT_DIR / f"CM_{safe_name}.csv"
    )

    # Store class-wise metrics
    for i, forest_type in enumerate(class_names):

        classwise_results.append({
            "Method": name,
            "Class": i + 1,
            "Forest_Type": forest_type,
            "Precision": report[forest_type]["precision"],
            "Recall": report[forest_type]["recall"],
            "F1": report[forest_type]["f1-score"],
            "Support": report[forest_type]["support"]
        })

    del model
    gc.collect()


test_df = pd.DataFrame(test_results)

classwise_df = pd.DataFrame(classwise_results)

print("\n" + "=" * 65)
print("FINAL INDEPENDENT TEST RESULTS")
print("=" * 65)

display(test_df.round(6))

test_df.to_csv(
    OUTPUT_DIR / "Balancing_Test_Results.csv",
    index=False
)

classwise_df.to_csv(
    OUTPUT_DIR / "Balancing_Classwise_Results.csv",
    index=False
)

# Save predictions
predictions_df = pd.DataFrame({
    "Actual": y_test,
    **test_predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "Balancing_Test_Predictions.csv",
    index=False
)

# Report the validation-selected method
print("\nVALIDATION-SELECTED BEST METHOD")

display(
    test_df[
        test_df["Method"] == best_method
    ].round(6)
)

# Notebook cell 33
baseline = test_df.loc[
    test_df["Method"] == "Without Balancing"
].iloc[0]

improvement_df = test_df[["Method"]].copy()

metrics_to_compare = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Cottonwood_Recall",
    "Aspen_Recall",
    "Minority_Recall"
]

for metric in metrics_to_compare:

    improvement_df[metric + "_Change_pp"] = (
        test_df[metric] - baseline[metric]
    ) * 100

print("=" * 65)
print("PERFORMANCE CHANGE OVER UNBALANCED BASELINE")
print("=" * 65)

print("All changes are in percentage points.")

display(improvement_df.round(4))

improvement_df.to_csv(
    OUTPUT_DIR / "Balancing_Performance_Improvement.csv",
    index=False
)

# Notebook cell 34
short_names = [
    "Baseline",
    "Class Weighting",
    "Oversampling",
    "Undersampling",
    "SMOTENC"
]

plot_colors = [
    "#2878B5",
    "#7F8C8D",
    "#E07A28",
    "#29966F",
    "#9467BD"
]

metrics = {
    "Accuracy": "Accuracy",
    "Macro_Precision": "Macro Precision",
    "Macro_Recall": "Macro Recall",
    "Macro_F1": "Macro F1-Score",
    "Minority_Recall": "Minority-Class Recall"
}

for metric, label in metrics.items():

    fig, ax = plt.subplots(figsize=(9, 5))

    values = test_df[metric].to_numpy() * 100

    bars = ax.bar(
        short_names,
        values,
        color=plot_colors,
        edgecolor="black",
        linewidth=0.5,
        width=0.65
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4,
        fontsize=10
    )

    ax.set_ylabel(f"{label} (%)")
    ax.set_xlabel("Class Balancing Method")
    ax.set_title(f"Comparison of {label}")

    ax.set_ylim(0, 108)

    ax.tick_params(axis="x", rotation=15)

    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_figure(
        fig,
        f"Balancing_Comparison_{metric}"
    )


# Combined performance comparison
fig, ax = plt.subplots(figsize=(12, 6))

positions = np.arange(5)
width = 0.20

combined_metrics = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1"
]

colors = [
    "#2878B5",
    "#E07A28",
    "#29966F",
    "#9467BD"
]

for i, (metric, color) in enumerate(
    zip(combined_metrics, colors)
):

    ax.bar(
        positions + (i - 1.5) * width,
        test_df[metric] * 100,
        width=width,
        label=metrics[metric],
        color=color,
        edgecolor="black",
        linewidth=0.4
    )

ax.set_xticks(positions)
ax.set_xticklabels(short_names, rotation=15)

ax.set_ylabel("Performance (%)")
ax.set_xlabel("Class Balancing Method")
ax.set_title("Overall Classification Performance")

ax.set_ylim(0, 110)

ax.legend(
    frameon=False,
    ncol=2,
    loc="upper center"
)

ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Balancing_Combined_Performance")


# Training and prediction time
for dataframe, metric, title in [
    (validation_df, "Fit_Time", "Training Time"),
    (test_df, "Prediction_Time", "Prediction Time")
]:

    fig, ax = plt.subplots(figsize=(9, 5))

    values = dataframe[metric].to_numpy()

    bars = ax.bar(
        short_names,
        values,
        color=plot_colors,
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar_label(
        bars,
        fmt="%.2f s",
        padding=4
    )

    ax.set_ylabel("Time (seconds)")
    ax.set_xlabel("Class Balancing Method")
    ax.set_title(f"Comparison of {title}")

    ax.set_ylim(0, values.max() * 1.2)

    ax.tick_params(axis="x", rotation=15)

    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    save_figure(
        fig,
        f"Balancing_Comparison_{metric}"
    )

# Notebook cell 35
for name, predictions in test_predictions.items():

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(1, 8),
        normalize="true"
    ) * 100

    fig, ax = plt.subplots(figsize=(8, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        square=True,
        linewidths=0.4,
        linecolor="white",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={
            "label": "Classification Percentage (%)"
        },
        ax=ax
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_title(
        f"Normalized Confusion Matrix\n{name}"
    )

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    save_figure(
        fig,
        "Normalized_CM_" + name.replace(" ", "_")
    )

# Notebook cell 36
fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(5)
width = 0.30

bars1 = ax.bar(
    positions - width/2,
    test_df["Cottonwood_Recall"] * 100,
    width=width,
    label="Cottonwood/Willow",
    color="#2878B5",
    edgecolor="black",
    linewidth=0.5
)

bars2 = ax.bar(
    positions + width/2,
    test_df["Aspen_Recall"] * 100,
    width=width,
    label="Aspen",
    color="#E07A28",
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(
    bars1,
    fmt="%.2f",
    padding=3,
    fontsize=9
)

ax.bar_label(
    bars2,
    fmt="%.2f",
    padding=3,
    fontsize=9
)

ax.set_xticks(positions)
ax.set_xticklabels(short_names, rotation=15)

ax.set_xlabel("Class Balancing Method")
ax.set_ylabel("Recall (%)")
ax.set_title("Minority-Class Recall Comparison")

ax.set_ylim(0, 110)

ax.legend(
    frameon=False,
    loc="upper center",
    ncol=2
)

ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Minority_Class_Recall_Comparison")

# Notebook cell 37
recall_table = classwise_df.pivot(
    index="Forest_Type",
    columns="Method",
    values="Recall"
)

recall_table = recall_table.reindex(
    index=class_names,
    columns=list(configurations.keys())
)

recall_table = recall_table * 100

fig, ax = plt.subplots(figsize=(11, 6))

sns.heatmap(
    recall_table,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=75,
    vmax=100,
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label": "Recall (%)"
    },
    ax=ax
)

ax.set_xticklabels(
    short_names,
    rotation=25,
    ha="right"
)

ax.set_xlabel("Class Balancing Method")
ax.set_ylabel("Forest Cover Type")

ax.set_title(
    "Class-wise Recall Across Balancing Methods"
)

plt.yticks(rotation=0)

plt.tight_layout()

save_figure(fig, "Classwise_Recall_Heatmap")

display(recall_table.round(2))

recall_table.to_csv(
    OUTPUT_DIR / "Classwise_Recall_Comparison.csv"
)


# Notebook cell 38
fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(4)
width = 0.25

comparison = improvement_df.iloc[1:]

change_metrics = [
    "Accuracy_Change_pp",
    "Macro_F1_Change_pp",
    "Minority_Recall_Change_pp"
]

labels = [
    "Accuracy",
    "Macro F1",
    "Minority Recall"
]

colors = [
    "#2878B5",
    "#E07A28",
    "#29966F"
]

for i, (metric, label, color) in enumerate(
    zip(change_metrics, labels, colors)
):

    bars = ax.bar(
        positions + (i - 1) * width,
        comparison[metric],
        width=width,
        label=label,
        color=color,
        edgecolor="black",
        linewidth=0.4
    )

    ax.bar_label(
        bars,
        fmt="%+.2f",
        padding=3,
        fontsize=9
    )

ax.axhline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xticks(positions)
ax.set_xticklabels(short_names[1:], rotation=15)

ax.set_xlabel("Class Balancing Method")
ax.set_ylabel("Change in Performance (Percentage Points)")

ax.set_title(
    "Performance Improvement Over Unbalanced Baseline"
)

ax.set_ylim(-5, 9)

ax.legend(frameon=False, ncol=3)

ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Balancing_Performance_Improvement")

# ## 4. Geographical generalization (Feedback 3)

# Notebook cell 40
GEO_DIR = OUTPUT_DIR / "Geographical_Generalization"
GEO_DIR.mkdir(exist_ok=True)

area_names = [
    "Rawah",
    "Neota",
    "Comanche Peak",
    "Cache la Poudre"
]

wilderness_columns = [
    f"Wilderness_Area{i}"
    for i in range(1, 5)
]

wilderness_matrix = X[
    wilderness_columns
].to_numpy()

assert np.all(
    wilderness_matrix.sum(axis=1) == 1
)

regions = np.argmax(
    wilderness_matrix,
    axis=1
) + 1

print("=" * 60)
print("GEOGRAPHICAL REGION ANALYSIS")
print("=" * 60)

region_df = pd.DataFrame({
    "Region": regions,
    "Cover_Type": y
})

region_distribution = pd.crosstab(
    region_df["Region"],
    region_df["Cover_Type"]
).reindex(
    index=range(1, 5),
    columns=range(1, 8),
    fill_value=0
)

region_distribution.index = area_names
region_distribution.columns = class_names

print("\nFOREST COVER DISTRIBUTION BY REGION")

display(region_distribution)

region_distribution.to_csv(
    GEO_DIR / "Regional_Class_Distribution.csv"
)

region_summary = pd.DataFrame({
    "Region": area_names,
    "Samples": region_distribution.sum(axis=1).values,
    "Available_Classes": (
        region_distribution > 0
    ).sum(axis=1).values
})

display(region_summary)

region_summary.to_csv(
    GEO_DIR / "Regional_Summary.csv",
    index=False
)

# Regional distribution heatmap
fig, ax = plt.subplots(figsize=(12, 5))

sns.heatmap(
    region_distribution,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5,
    cbar_kws={"label": "Number of Samples"},
    ax=ax
)

ax.set_xlabel("Forest Cover Type")
ax.set_ylabel("Wilderness Area")
ax.set_title("Geographical Distribution of Forest Cover Types")

plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

save_figure(fig, "Geographical_Class_Distribution")

# Notebook cell 41
geo_feature_names = [
    name for name in feature_names
    if not name.startswith("Wilderness_Area")
]

geo_indices = [
    feature_names.index(name)
    for name in geo_feature_names
]

X_geo = X[geo_feature_names].to_numpy(
    dtype=np.float32
)

print("=" * 60)
print("GEOGRAPHICAL FEATURE PREPARATION")
print("=" * 60)

print("Original features:", len(feature_names))
print("Removed geographical indicators:", 4)
print("Remaining features:", len(geo_feature_names))

print("Dataset dimensions:", X_geo.shape)

print("\nREMOVED FEATURES")

for name in wilderness_columns:
    print(name)

print("\nREGIONAL TRAINING AND TESTING SPLITS")

geo_split_results = []

for region in range(1, 5):

    train_mask = regions != region
    test_mask = regions == region

    train_classes = np.unique(y[train_mask])
    test_classes = np.unique(y[test_mask])

    unseen_classes = np.setdiff1d(
        test_classes,
        train_classes
    )

    geo_split_results.append({
        "Test_Region": area_names[region-1],
        "Training_Samples": train_mask.sum(),
        "Testing_Samples": test_mask.sum(),
        "Training_Classes": len(train_classes),
        "Testing_Classes": len(test_classes),
        "Unseen_Classes": unseen_classes.tolist()
    })

geo_split_df = pd.DataFrame(
    geo_split_results
)

display(geo_split_df)

geo_split_df.to_csv(
    GEO_DIR / "Geographical_Splits.csv",
    index=False
)

# Notebook cell 42
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

geo_results = []
geo_predictions = {}
geo_model_paths = {}

total_start = time.time()

for region in range(1, 5):

    region_name = area_names[region - 1]

    print("\n" + "=" * 65)
    print("TEST REGION:", region_name)
    print("=" * 65)

    train_mask = regions != region
    test_mask = regions == region

    Xtr = X_geo[train_mask]
    ytr = y[train_mask]

    Xte = X_geo[test_mask]
    yte = y[test_mask]

    train_classes = np.unique(ytr)
    test_classes = np.unique(yte)

    unseen_classes = np.setdiff1d(
        test_classes, train_classes
    )

    print("Training samples:", len(ytr))
    print("Testing samples:", len(yte))
    print("Training classes:", train_classes)
    print("Testing classes:", test_classes)
    print("Unseen classes:", unseen_classes)

    # Train without wilderness-area indicators
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    start = time.time()

    model.fit(Xtr, ytr)

    fit_time = time.time() - start

    start = time.time()

    predictions = model.predict(Xte)

    prediction_time = time.time() - start

    # Evaluate all classes present in test region
    accuracy = accuracy_score(
        yte, predictions
    )

    macro_precision = precision_score(
        yte, predictions,
        labels=test_classes,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        yte, predictions,
        labels=test_classes,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        yte, predictions,
        labels=test_classes,
        average="macro",
        zero_division=0
    )

    # Separate known and unknown categories
    known_mask = np.isin(yte, train_classes)
    unknown_mask = ~known_mask

    known_accuracy = accuracy_score(
        yte[known_mask],
        predictions[known_mask]
    )

    result = {
        "Region": region_name,
        "Training_Samples": len(ytr),
        "Testing_Samples": len(yte),
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Known_Class_Accuracy": known_accuracy,
        "Unknown_Samples": unknown_mask.sum(),
        "Fit_Time": fit_time,
        "Prediction_Time": prediction_time
    }

    geo_results.append(result)

    geo_predictions[region_name] = {
        "Actual": yte,
        "Predicted": predictions
    }

    print("\nREGIONAL PERFORMANCE")

    print(f"Accuracy: {accuracy*100:.4f}%")
    print(f"Macro Precision: {macro_precision*100:.4f}%")
    print(f"Macro Recall: {macro_recall*100:.4f}%")
    print(f"Macro F1: {macro_f1*100:.4f}%")
    print(f"Known-class accuracy: {known_accuracy*100:.4f}%")
    print("Unknown samples:", unknown_mask.sum())
    print(f"Training time: {fit_time:.2f} seconds")

    safe_name = region_name.replace(" ", "_")

    # Save confusion matrix
    cm = confusion_matrix(
        yte,
        predictions,
        labels=np.arange(1, 8)
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ).to_csv(
        GEO_DIR / f"CM_{safe_name}.csv"
    )

    # Save predictions
    pd.DataFrame({
        "Actual": yte,
        "Predicted": predictions,
        "Unknown": unknown_mask
    }).to_csv(
        GEO_DIR / f"Predictions_{safe_name}.csv",
        index=False
    )

    # Save model
    model_path = GEO_DIR / f"RF_{safe_name}.joblib"

    joblib.dump(model, model_path, compress=3)

    geo_model_paths[region_name] = model_path

    # Save intermediate results
    pd.DataFrame(geo_results).to_csv(
        GEO_DIR / "Regional_Test_Results.csv",
        index=False
    )

    del model, Xtr, Xte
    gc.collect()


geo_results_df = pd.DataFrame(geo_results)

print("\n" + "=" * 65)
print("FINAL GEOGRAPHICAL GENERALIZATION RESULTS")
print("=" * 65)

display(geo_results_df.round(6))

print("\nREGIONAL MEAN AND STANDARD DEVIATION (%)")

geo_metrics = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Known_Class_Accuracy"
]

geo_summary = (
    geo_results_df[geo_metrics]
    .agg(["mean", "std"]) * 100
)

display(geo_summary.round(4))

geo_summary.to_csv(
    GEO_DIR / "Regional_Performance_Summary.csv"
)

print(
    f"\nTotal execution time: "
    f"{(time.time()-total_start)/60:.2f} minutes"
)

# Notebook cell 43
print("=" * 65)
print("RANDOM SPLIT BASELINE - 50 FEATURES")
print("=" * 65)

geo_baseline = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

start = time.time()

geo_baseline.fit(
    X_geo[idx_train],
    y_train
)

baseline_fit_time = time.time() - start

baseline_predictions = geo_baseline.predict(
    X_geo[idx_test]
)

geo_baseline_results = {
    "Method": "Random Stratified Split",
    "Features": 50,
    "Accuracy": accuracy_score(
        y_test, baseline_predictions
    ),
    "Macro_Precision": precision_score(
        y_test, baseline_predictions,
        average="macro",
        zero_division=0
    ),
    "Macro_Recall": recall_score(
        y_test, baseline_predictions,
        average="macro",
        zero_division=0
    ),
    "Macro_F1": f1_score(
        y_test, baseline_predictions,
        average="macro",
        zero_division=0
    ),
    "Fit_Time": baseline_fit_time
}

geo_baseline_df = pd.DataFrame([
    geo_baseline_results
])

display(geo_baseline_df.round(6))

geo_baseline_df.to_csv(
    GEO_DIR / "Random_Split_Baseline.csv",
    index=False
)

print("\nRANDOM VS GEOGRAPHICAL SPLIT")

comparison_df = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1"
    ]
})

comparison_df["Random_Split (%)"] = [
    geo_baseline_results[m] * 100
    for m in comparison_df["Metric"]
]

comparison_df["Geographical_Mean (%)"] = [
    geo_results_df[m].mean() * 100
    for m in comparison_df["Metric"]
]

comparison_df["Performance_Drop_pp"] = (
    comparison_df["Random_Split (%)"] -
    comparison_df["Geographical_Mean (%)"]
)

display(comparison_df.round(4))

comparison_df.to_csv(
    GEO_DIR / "Random_vs_Geographical.csv",
    index=False
)

del geo_baseline
gc.collect()

# Notebook cell 44
# Random vs geographical performance

fig, ax = plt.subplots(figsize=(10, 6))

positions = np.arange(4)
width = 0.32

bars1 = ax.bar(
    positions - width/2,
    comparison_df["Random_Split (%)"],
    width,
    label="Random Split",
    color="#2878B5",
    edgecolor="black",
    linewidth=0.5
)

bars2 = ax.bar(
    positions + width/2,
    comparison_df["Geographical_Mean (%)"],
    width,
    label="Geographical Split",
    color="#E07A28",
    edgecolor="black",
    linewidth=0.5
)

ax.bar_label(bars1, fmt="%.2f", padding=4)
ax.bar_label(bars2, fmt="%.2f", padding=4)

ax.set_xticks(positions)
ax.set_xticklabels([
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
])

ax.set_ylabel("Performance (%)")
ax.set_title("Random Split vs Geographical Generalization")
ax.set_ylim(0, 115)

ax.legend(frameon=False, ncol=2)
ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Random_vs_Geographical_Performance")


# Individual regional performance

fig, ax = plt.subplots(figsize=(11, 6))

positions = np.arange(4)
width = 0.25

for i, (metric, label, color) in enumerate([
    ("Accuracy", "Accuracy", "#2878B5"),
    ("Macro_F1", "Macro F1", "#E07A28"),
    ("Known_Class_Accuracy", "Known-Class Accuracy", "#29966F")
]):

    bars = ax.bar(
        positions + (i-1)*width,
        geo_results_df[metric]*100,
        width,
        label=label,
        color=color,
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar_label(
        bars, fmt="%.2f", padding=3, fontsize=9
    )

ax.set_xticks(positions)
ax.set_xticklabels(area_names)

ax.set_ylabel("Performance (%)")
ax.set_xlabel("Unseen Geographical Region")
ax.set_title("Leave-One-Wilderness-Area-Out Evaluation")

ax.set_ylim(0, 110)

ax.legend(frameon=False, ncol=3)
ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Regional_Performance_Comparison")

# Notebook cell 45
for region_name, result in geo_predictions.items():

    cm = confusion_matrix(
        result["Actual"],
        result["Predicted"],
        labels=np.arange(1, 8)
    )

    # Normalize only rows with actual samples
    row_sums = cm.sum(axis=1, keepdims=True)

    cm_normalized = np.divide(
        cm.astype(float),
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    ) * 100

    # Mask classes absent from the test region
    mask = np.broadcast_to(
        row_sums == 0,
        cm.shape
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        cm_normalized,
        mask=mask,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        square=True,
        linewidths=0.5,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Percentage (%)"},
        ax=ax
    )

    ax.set_xlabel("Predicted Forest Type")
    ax.set_ylabel("Actual Forest Type")

    ax.set_title(
        f"Geographical Confusion Matrix\n{region_name}"
    )

    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    plt.tight_layout()

    save_figure(
        fig,
        "Geographical_CM_" + region_name.replace(" ", "_")
    )

# ## 5. Confidence-based open-set recognition

# Notebook cell 47
OPEN_DIR = OUTPUT_DIR / "Open_Set_Recognition"
OPEN_DIR.mkdir(exist_ok=True)

UNKNOWN_CLASS = 4
UNKNOWN_LABEL = 0

source_indices = np.where(regions != 4)[0]
target_indices = np.where(regions == 4)[0]

# Split source regions into training and calibration sets

open_train_idx, open_cal_idx = train_test_split(
    source_indices,
    test_size=0.15,
    random_state=SEED,
    stratify=y[source_indices]
)

X_open_train = X_geo[open_train_idx]
y_open_train = y[open_train_idx]

X_open_cal = X_geo[open_cal_idx]
y_open_cal = y[open_cal_idx]

X_open_test = X_geo[target_indices]
y_open_test = y[target_indices]

assert UNKNOWN_CLASS not in y_open_train
assert UNKNOWN_CLASS not in y_open_cal
assert UNKNOWN_CLASS in y_open_test

print("=" * 65)
print("OPEN-SET RECOGNITION")
print("=" * 65)

print("Training samples:", len(y_open_train))
print("Calibration samples:", len(y_open_cal))
print("Testing samples:", len(y_open_test))

print("Known classes:", np.unique(y_open_train))
print("Unknown class:", class_names[UNKNOWN_CLASS-1])

print(
    "Unknown test samples:",
    np.sum(y_open_test == UNKNOWN_CLASS)
)

open_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1
)

start = time.time()

open_model.fit(
    X_open_train,
    y_open_train
)

print(
    f"\nTraining time: {time.time()-start:.2f} seconds"
)

# Probability estimates

cal_probabilities = open_model.predict_proba(
    X_open_cal
)

test_probabilities = open_model.predict_proba(
    X_open_test
)

cal_confidence = cal_probabilities.max(axis=1)
test_confidence = test_probabilities.max(axis=1)

open_predictions = open_model.classes_[
    test_probabilities.argmax(axis=1)
]

print("\nProbability calculation completed.")

print(
    "Mean calibration confidence:",
    cal_confidence.mean()
)

print(
    "Mean test confidence:",
    test_confidence.mean()
)

print(
    "Closed-set test accuracy:",
    accuracy_score(y_open_test, open_predictions)
)

# Notebook cell 48
print("=" * 65)
print("CONFIDENCE THRESHOLD CALIBRATION")
print("=" * 65)

TARGET_REJECTION = 0.05

threshold = np.quantile(
    cal_confidence,
    TARGET_REJECTION
)

cal_rejection = np.mean(
    cal_confidence < threshold
)

print(f"Selected threshold: {threshold:.4f}")

print(
    f"Calibration rejection rate: "
    f"{cal_rejection*100:.4f}%"
)

# Apply threshold to unseen region

rejected = test_confidence < threshold

open_set_predictions = open_predictions.copy()

open_set_predictions[rejected] = UNKNOWN_LABEL

# Convert actual unseen class into Unknown

y_open_actual = y_open_test.copy()

y_open_actual[
    y_open_actual == UNKNOWN_CLASS
] = UNKNOWN_LABEL

known_mask = y_open_test != UNKNOWN_CLASS
unknown_mask = ~known_mask

print("\nTEST SET INFORMATION")

print("Known samples:", known_mask.sum())
print("Unknown samples:", unknown_mask.sum())
print("Rejected samples:", rejected.sum())

print(
    "Accepted samples:",
    (~rejected).sum()
)

# Notebook cell 49
from sklearn.metrics import (
    roc_auc_score,
    roc_curve
)

unknown_detection_rate = np.mean(
    rejected[unknown_mask]
)

known_false_rejection = np.mean(
    rejected[known_mask]
)

known_accuracy_before = accuracy_score(
    y_open_test[known_mask],
    open_predictions[known_mask]
)

known_accuracy_after = accuracy_score(
    y_open_actual[known_mask],
    open_set_predictions[known_mask]
)

accepted_known = known_mask & ~rejected

accepted_known_accuracy = (
    accuracy_score(
        y_open_test[accepted_known],
        open_set_predictions[accepted_known]
    )
    if accepted_known.any()
    else np.nan
)

open_set_accuracy = accuracy_score(
    y_open_actual,
    open_set_predictions
)

unknown_auc = roc_auc_score(
    unknown_mask.astype(int),
    1 - test_confidence
)

unknown_precision = precision_score(
    unknown_mask,
    rejected,
    zero_division=0
)

unknown_f1 = f1_score(
    unknown_mask,
    rejected,
    zero_division=0
)

open_results = {
    "Confidence_Threshold": threshold,
    "Unknown_Detection_Rate": unknown_detection_rate,
    "Unknown_Precision": unknown_precision,
    "Unknown_F1": unknown_f1,
    "Known_False_Rejection": known_false_rejection,
    "Known_Accuracy_Before": known_accuracy_before,
    "Known_Accuracy_After": known_accuracy_after,
    "Accepted_Known_Accuracy": accepted_known_accuracy,
    "Open_Set_Accuracy": open_set_accuracy,
    "Coverage": np.mean(~rejected),
    "Unknown_AUROC": unknown_auc
}

print("=" * 65)
print("OPEN-SET RECOGNITION RESULTS")
print("=" * 65)

for metric, value in open_results.items():

    if metric == "Confidence_Threshold":
        print(f"{metric:30s}: {value:.4f}")
    else:
        print(f"{metric:30s}: {value*100:.4f}%")

open_results_df = pd.DataFrame([open_results])

display(open_results_df.round(6))

open_results_df.to_csv(
    OPEN_DIR / "Open_Set_Results.csv",
    index=False
)

pd.DataFrame({
    "Original_Class": y_open_test,
    "Actual_Open_Set_Class": y_open_actual,
    "Closed_Set_Prediction": open_predictions,
    "Open_Set_Prediction": open_set_predictions,
    "Confidence": test_confidence,
    "Rejected": rejected
}).to_csv(
    OPEN_DIR / "Open_Set_Predictions.csv",
    index=False
)

print("\nUNKNOWN CATEGORY DETECTION")

print(
    "Correctly detected unknown samples:",
    np.sum(rejected & unknown_mask)
)

print(
    "Missed unknown samples:",
    np.sum(~rejected & unknown_mask)
)

print(
    "Incorrectly rejected known samples:",
    np.sum(rejected & known_mask)
)

# Notebook cell 50
fig, ax = plt.subplots(figsize=(10, 5))

bins = np.linspace(0, 1, 41)

ax.hist(
    cal_confidence,
    bins=bins,
    density=True,
    alpha=0.45,
    color="#29966F",
    label="Source Calibration"
)

ax.hist(
    test_confidence[known_mask],
    bins=bins,
    density=True,
    alpha=0.55,
    color="#2878B5",
    label="Target Known Classes"
)

ax.hist(
    test_confidence[unknown_mask],
    bins=bins,
    density=True,
    alpha=0.55,
    color="#E07A28",
    label="Target Unknown Class"
)

ax.axvline(
    threshold,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label=f"Threshold = {threshold:.2f}"
)

ax.set_xlabel("Maximum Prediction Confidence")
ax.set_ylabel("Probability Density")
ax.set_title("Prediction Confidence Under Geographical Shift")

ax.set_xlim(0, 1.02)
ax.legend(frameon=False)
ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Open_Set_Confidence_Distribution")

# Notebook cell 51
fpr, tpr, roc_thresholds = roc_curve(
    unknown_mask.astype(int),
    1 - test_confidence
)

fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(
    fpr,
    tpr,
    color="#2878B5",
    linewidth=2,
    label=f"Random Forest (AUC = {unknown_auc:.4f})"
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Reference"
)

ax.scatter(
    known_false_rejection,
    unknown_detection_rate,
    color="#E07A28",
    s=65,
    zorder=5,
    label=f"Threshold = {threshold:.2f}"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve for Unknown-Category Detection")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(frameon=False, loc="lower right")
ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Unknown_Detection_ROC")

pd.DataFrame({
    "False_Positive_Rate": fpr,
    "True_Positive_Rate": tpr,
    "Threshold": roc_thresholds
}).to_csv(
    OPEN_DIR / "Unknown_Detection_ROC.csv",
    index=False
)

# Notebook cell 52
binary_cm = confusion_matrix(
    unknown_mask.astype(int),
    rejected.astype(int),
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    binary_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    square=True,
    linewidths=0.5,
    xticklabels=["Known", "Unknown"],
    yticklabels=["Known", "Unknown"],
    cbar_kws={"label": "Number of Samples"},
    ax=ax
)

ax.set_xlabel("Predicted Category")
ax.set_ylabel("Actual Category")
ax.set_title("Unknown-Category Detection Confusion Matrix")

plt.tight_layout()

save_figure(fig, "Unknown_Detection_Confusion_Matrix")

pd.DataFrame(
    binary_cm,
    index=["Known", "Unknown"],
    columns=["Known", "Unknown"]
).to_csv(
    OPEN_DIR / "Unknown_Detection_CM.csv"
)

# Notebook cell 53
labels = [
    "Closed-Set\nAccuracy",
    "Open-Set\nAccuracy",
    "Unknown\nDetection",
    "Known False\nRejection",
    "Coverage"
]

values = [
    accuracy_score(y_open_test, open_predictions)*100,
    open_set_accuracy*100,
    unknown_detection_rate*100,
    known_false_rejection*100,
    np.mean(~rejected)*100
]

colors = [
    "#2878B5",
    "#29966F",
    "#9467BD",
    "#E07A28",
    "#7F8C8D"
]

fig, ax = plt.subplots(figsize=(10, 5))

bars = ax.bar(
    labels,
    values,
    color=colors,
    edgecolor="black",
    linewidth=0.5,
    width=0.65
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_ylabel("Percentage (%)")
ax.set_title("Open-Set Recognition Performance")
ax.set_ylim(0, 100)

ax.grid(False)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_figure(fig, "Open_Set_Performance_Comparison")

# ## 6. CORAL domain adaptation
# Unlabelled target features are used for transductive alignment. No target labels are used for fitting.

# Notebook cell 55
from sklearn.preprocessing import StandardScaler
from scipy.linalg import eigh

ADAPT_DIR = OUTPUT_DIR / "Domain_Adaptation"
ADAPT_DIR.mkdir(exist_ok=True)

def matrix_power(matrix, power):

    eigenvalues, eigenvectors = eigh(matrix)

    eigenvalues = np.maximum(eigenvalues, 1e-8)

    return (
        eigenvectors
        @ np.diag(eigenvalues ** power)
        @ eigenvectors.T
    )


def coral_transform(X_source, X_target, reg=1e-3):

    Xs = np.asarray(X_source, dtype=np.float32).copy()
    Xt = np.asarray(X_target, dtype=np.float32).copy()

    # First 10 features are continuous
    scaler = StandardScaler()

    source = scaler.fit_transform(Xs[:, :10])
    target = scaler.transform(Xt[:, :10])

    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)

    source_centered = source - mu_s
    target_centered = target - mu_t

    Cs = np.cov(source_centered, rowvar=False)
    Ct = np.cov(target_centered, rowvar=False)

    Cs += reg * np.eye(10)
    Ct += reg * np.eye(10)

    A = matrix_power(Cs, -0.5) @ matrix_power(Ct, 0.5)

    source_aligned = source_centered @ A + mu_t

    Xs[:, :10] = source_aligned
    Xt[:, :10] = target

    covariance_before = np.linalg.norm(
        Cs - Ct, ord="fro"
    )

    covariance_after = np.linalg.norm(
        np.cov(source_aligned, rowvar=False)
        - np.cov(target, rowvar=False),
        ord="fro"
    )

    return Xs, Xt, covariance_before, covariance_after


print("CORAL transformation function ready.")
print("Continuous features:", 10)
print("Categorical features:", 40)
print("Regularization:", 1e-3)

# Notebook cell 56
import gc

coral_results = []
coral_predictions = {}

total_start = time.time()

for region in range(1, 5):

    region_name = area_names[region - 1]

    print("\n" + "=" * 65)
    print("CORAL DOMAIN ADAPTATION:", region_name)
    print("=" * 65)

    train_mask = regions != region
    test_mask = regions == region

    Xtr = X_geo[train_mask]
    ytr = y[train_mask]

    Xte = X_geo[test_mask]
    yte = y[test_mask]

    start = time.time()

    Xtr_coral, Xte_coral, cov_before, cov_after = (
        coral_transform(Xtr, Xte)
    )

    adaptation_time = time.time() - start

    print("Training samples:", len(ytr))
    print("Testing samples:", len(yte))

    print(f"Covariance distance before: {cov_before:.6f}")
    print(f"Covariance distance after : {cov_after:.6f}")

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )

    start = time.time()

    model.fit(Xtr_coral, ytr)

    fit_time = time.time() - start

    predictions = model.predict(Xte_coral)

    test_classes = np.unique(yte)

    known_mask = np.isin(
        yte, np.unique(ytr)
    )

    result = {
        "Region": region_name,

        "Accuracy": accuracy_score(
            yte, predictions
        ),

        "Macro_Precision": precision_score(
            yte, predictions,
            labels=test_classes,
            average="macro",
            zero_division=0
        ),

        "Macro_Recall": recall_score(
            yte, predictions,
            labels=test_classes,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            yte, predictions,
            labels=test_classes,
            average="macro",
            zero_division=0
        ),

        "Known_Class_Accuracy": accuracy_score(
            yte[known_mask],
            predictions[known_mask]
        ),

        "Covariance_Before": cov_before,
        "Covariance_After": cov_after,
        "Adaptation_Time": adaptation_time,
        "Fit_Time": fit_time
    }

    coral_results.append(result)

    coral_predictions[region_name] = {
        "Actual": yte,
        "Predicted": predictions
    }

    print("\nPERFORMANCE AFTER DOMAIN ADAPTATION")

    for metric in [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1",
        "Known_Class_Accuracy"
    ]:

        print(f"{metric:25s}: {result[metric]*100:.4f}%")

    print(f"Training time: {fit_time:.2f} seconds")

    safe_name = region_name.replace(" ", "_")

    pd.DataFrame({
        "Actual": yte,
        "Predicted": predictions
    }).to_csv(
        ADAPT_DIR / f"CORAL_Predictions_{safe_name}.csv",
        index=False
    )

    pd.DataFrame(coral_results).to_csv(
        ADAPT_DIR / "CORAL_Regional_Results.csv",
        index=False
    )

    del model, Xtr, Xte, Xtr_coral, Xte_coral
    gc.collect()


coral_df = pd.DataFrame(coral_results)

print("\n" + "=" * 65)
print("FINAL CORAL DOMAIN ADAPTATION RESULTS")
print("=" * 65)

display(coral_df.round(6))

metrics = [
    "Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "Known_Class_Accuracy"
]

coral_summary = coral_df[metrics].agg(
    ["mean", "std"]
) * 100

display(coral_summary.round(4))

coral_summary.to_csv(
    ADAPT_DIR / "CORAL_Performance_Summary.csv"
)

print(
    f"Total execution time: "
    f"{(time.time()-total_start)/60:.2f} minutes"
)

# Notebook cell 57
coral_comparison = geo_results_df[
    ["Region"]
].copy()

for metric in metrics:

    coral_comparison[metric + "_Before"] = (
        geo_results_df[metric] * 100
    )

    coral_comparison[metric + "_After"] = (
        coral_df[metric] * 100
    )

    coral_comparison[metric + "_Change_pp"] = (
        coral_df[metric] - geo_results_df[metric]
    ) * 100


print("=" * 65)
print("DOMAIN ADAPTATION PERFORMANCE COMPARISON")
print("=" * 65)

display(coral_comparison.round(4))

coral_comparison.to_csv(
    ADAPT_DIR / "CORAL_Performance_Comparison.csv",
    index=False
)

mean_comparison = pd.DataFrame({
    "Metric": metrics,

    "Before_CORAL": [
        geo_results_df[m].mean()*100
        for m in metrics
    ],

    "After_CORAL": [
        coral_df[m].mean()*100
        for m in metrics
    ]
})

mean_comparison["Improvement_pp"] = (
    mean_comparison["After_CORAL"]
    - mean_comparison["Before_CORAL"]
)

print("\nMEAN PERFORMANCE COMPARISON")

display(mean_comparison.round(4))

mean_comparison.to_csv(
    ADAPT_DIR / "CORAL_Mean_Comparison.csv",
    index=False
)

# ## 7. Mahalanobis distance-based open-set recognition

# Notebook cell 59
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve

# Use continuous environmental features
md_scaler = StandardScaler()

X_md_train = md_scaler.fit_transform(
    X_open_train[:, :10]
)

X_md_cal = md_scaler.transform(
    X_open_cal[:, :10]
)

X_md_test = md_scaler.transform(
    X_open_test[:, :10]
)

known_classes = np.unique(y_open_train)

class_statistics = {}

print("=" * 65)
print("MAHALANOBIS DISTANCE-BASED DETECTION")
print("=" * 65)

for cls in known_classes:

    X_class = X_md_train[y_open_train == cls]

    estimator = LedoitWolf().fit(X_class)

    class_statistics[cls] = {
        "Mean": estimator.location_,
        "Precision": estimator.precision_
    }

    print(
        f"Class {cls}: "
        f"{class_names[cls-1]} - "
        f"{len(X_class)} samples"
    )


def minimum_mahalanobis(X_data):

    distances = []

    for cls in known_classes:

        mu = class_statistics[cls]["Mean"]
        precision = class_statistics[cls]["Precision"]

        diff = X_data - mu

        squared_distance = np.einsum(
            "ij,jk,ik->i",
            diff,
            precision,
            diff
        )

        distance = np.sqrt(
            np.maximum(squared_distance, 0)
        )

        distances.append(distance)

    return np.min(
        np.column_stack(distances),
        axis=1
    )


md_cal_scores = minimum_mahalanobis(X_md_cal)

md_test_scores = minimum_mahalanobis(X_md_test)

# Threshold determined only from calibration data
md_threshold = np.quantile(
    md_cal_scores,
    0.95
)

md_rejected = md_test_scores > md_threshold

md_cal_rejection = np.mean(
    md_cal_scores > md_threshold
)

print("\nCALIBRATION RESULTS")

print(f"Distance threshold: {md_threshold:.6f}")

print(
    f"Calibration rejection rate: "
    f"{md_cal_rejection*100:.4f}%"
)

print("\nMean Mahalanobis distances")

print(
    "Calibration:",
    md_cal_scores.mean()
)

print(
    "Target known:",
    md_test_scores[known_mask].mean()
)

print(
    "Target unknown:",
    md_test_scores[unknown_mask].mean()
)

# Notebook cell 60
md_predictions = open_predictions.copy()

md_predictions[md_rejected] = UNKNOWN_LABEL

md_results = {
    "Method": "Mahalanobis Distance",

    "Unknown_Detection_Rate":
        np.mean(md_rejected[unknown_mask]),

    "Unknown_Precision":
        precision_score(
            unknown_mask,
            md_rejected,
            zero_division=0
        ),

    "Unknown_F1":
        f1_score(
            unknown_mask,
            md_rejected,
            zero_division=0
        ),

    "Known_False_Rejection":
        np.mean(md_rejected[known_mask]),

    "Open_Set_Accuracy":
        accuracy_score(
            y_open_actual,
            md_predictions
        ),

    "Coverage":
        np.mean(~md_rejected),

    "Unknown_AUROC":
        roc_auc_score(
            unknown_mask.astype(int),
            md_test_scores
        )
}

confidence_results = {
    "Method": "Confidence Threshold",

    **{
        metric: open_results[metric]
        for metric in md_results
        if metric != "Method"
    }
}

unknown_comparison_df = pd.DataFrame([
    confidence_results,
    md_results
])

print("=" * 65)
print("UNKNOWN DETECTION METHOD COMPARISON")
print("=" * 65)

display(unknown_comparison_df.round(6))

unknown_comparison_df.to_csv(
    OPEN_DIR / "Unknown_Method_Comparison.csv",
    index=False
)

pd.DataFrame({
    "Actual": y_open_actual,
    "Predicted": md_predictions,
    "Mahalanobis_Distance": md_test_scores,
    "Rejected": md_rejected
}).to_csv(
    OPEN_DIR / "Mahalanobis_Predictions.csv",
    index=False
)

print("\nMAHALANOBIS DETECTION RESULTS")

for metric, value in md_results.items():

    if metric != "Method":
        print(f"{metric:30s}: {value*100:.4f}%")

print(
    "\nCorrectly detected unknown:",
    np.sum(md_rejected & unknown_mask)
)

print(
    "Missed unknown:",
    np.sum(~md_rejected & unknown_mask)
)

print(
    "Incorrectly rejected known:",
    np.sum(md_rejected & known_mask)
)

# Notebook cell 61
def save_final_figure(fig, folder, name):

    fig.savefig(
        folder / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        folder / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(plt.gcf())
    plt.close(fig)


# ==========================================
# PLOT 1: CORAL REGIONAL COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(4)
width = 0.32

b1 = ax.bar(
    x-width/2,
    geo_results_df["Accuracy"]*100,
    width,
    label="Without CORAL",
    color="#2878B5"
)

b2 = ax.bar(
    x+width/2,
    coral_df["Accuracy"]*100,
    width,
    label="With CORAL",
    color="#E07A28"
)

ax.bar_label(b1, fmt="%.2f", padding=3)
ax.bar_label(b2, fmt="%.2f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(area_names)
ax.set_ylabel("Accuracy (%)")
ax.set_title("Geographical Classification with Domain Adaptation")
ax.set_ylim(0, 100)

ax.legend(frameon=False)
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_final_figure(
    fig, ADAPT_DIR, "CORAL_Regional_Comparison"
)


# ==========================================
# PLOT 2: COVARIANCE ALIGNMENT
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x-width/2,
    coral_df["Covariance_Before"],
    width,
    label="Before CORAL",
    color="#2878B5"
)

ax.bar(
    x+width/2,
    coral_df["Covariance_After"],
    width,
    label="After CORAL",
    color="#E07A28"
)

ax.set_yscale("log")

ax.set_xticks(x)
ax.set_xticklabels(area_names)

ax.set_ylabel("Covariance Distance (Log Scale)")
ax.set_title("Covariance Alignment Using CORAL")

ax.legend(frameon=False)
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_final_figure(
    fig, ADAPT_DIR, "CORAL_Covariance_Alignment"
)


# ==========================================
# PLOT 3: UNKNOWN DETECTION COMPARISON
# ==========================================

plot_metrics = [
    "Unknown_Detection_Rate",
    "Unknown_Precision",
    "Unknown_F1",
    "Known_False_Rejection",
    "Open_Set_Accuracy",
    "Unknown_AUROC"
]

plot_labels = [
    "Unknown\nDetection",
    "Unknown\nPrecision",
    "Unknown\nF1",
    "Known False\nRejection",
    "Open-Set\nAccuracy",
    "AUROC"
]

fig, ax = plt.subplots(figsize=(12, 5))

x = np.arange(len(plot_metrics))

b1 = ax.bar(
    x-width/2,
    unknown_comparison_df.iloc[0][plot_metrics]
    .astype(float).values*100,
    width,
    label="Confidence Threshold",
    color="#2878B5"
)

b2 = ax.bar(
    x+width/2,
    unknown_comparison_df.iloc[1][plot_metrics]
    .astype(float).values*100,
    width,
    label="Mahalanobis Distance",
    color="#29966F"
)

ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=9)
ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(plot_labels)

ax.set_ylabel("Performance (%)")
ax.set_title("Comparison of Unknown-Category Detection Methods")
ax.set_ylim(0, 100)

ax.legend(frameon=False, ncol=2)
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_final_figure(
    fig, OPEN_DIR, "Unknown_Detection_Method_Comparison"
)


# ==========================================
# PLOT 4: ROC COMPARISON
# ==========================================

fpr_conf, tpr_conf, _ = roc_curve(
    unknown_mask.astype(int),
    1-test_confidence
)

fpr_md, tpr_md, _ = roc_curve(
    unknown_mask.astype(int),
    md_test_scores
)

fig, ax = plt.subplots(figsize=(6, 6))

ax.plot(
    fpr_conf,
    tpr_conf,
    linewidth=2,
    color="#2878B5",
    label=f"Confidence (AUC={unknown_auc:.4f})"
)

ax.plot(
    fpr_md,
    tpr_md,
    linewidth=2,
    color="#29966F",
    label=(
        f"Mahalanobis "
        f"(AUC={md_results['Unknown_AUROC']:.4f})"
    )
)

ax.plot(
    [0, 1], [0, 1],
    "--",
    color="gray",
    label="Random Reference"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Comparison of Unknown Detection")

ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)

ax.legend(frameon=False, loc="lower right")
ax.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

save_final_figure(
    fig, OPEN_DIR, "Unknown_Detection_ROC_Comparison"
)


# ==========================================
# PLOT 5: MAHALANOBIS CONFUSION MATRIX
# ==========================================

md_cm = confusion_matrix(
    unknown_mask.astype(int),
    md_rejected.astype(int),
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    md_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    square=True,
    linewidths=0.5,
    xticklabels=["Known", "Unknown"],
    yticklabels=["Known", "Unknown"],
    cbar_kws={"label": "Number of Samples"},
    ax=ax
)

ax.set_xlabel("Predicted Category")
ax.set_ylabel("Actual Category")
ax.set_title("Mahalanobis Unknown Detection")

plt.tight_layout()

save_final_figure(
    fig, OPEN_DIR, "Mahalanobis_Confusion_Matrix"
)

pd.DataFrame(
    md_cm,
    index=["Known", "Unknown"],
    columns=["Known", "Unknown"]
).to_csv(
    OPEN_DIR / "Mahalanobis_CM.csv"
)

print("All final comparison plots saved successfully.")

# ## 8. Export all recomputed results

# Notebook cell 63
import shutil
archive_path = shutil.make_archive(str(ROOT / 'Complete_Project_Results'), 'zip', root_dir=RESULT_ROOT)
print('Complete results:', archive_path)
print('Size (MB):', round(Path(archive_path).stat().st_size/1024**2,2))
print("Downloadable archive:", archive_path)
print('ALL EXPERIMENTS COMPLETED')
print('Figures and CSV tables:', RESULT_ROOT.resolve())

