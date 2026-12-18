
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier
)

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "processed"
    / "mobile_banking_training_historical.csv"
)

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "AdoptedMobileBanking90Days"

RANDOM_STATE = 42
TOP_K = 500

VALIDATION_DATE = pd.Timestamp("2026-03-31")
TEST_DATE = pd.Timestamp("2026-06-30")

TRAIN_DATES = pd.to_datetime([
    "2025-03-31",
    "2025-06-30",
    "2025-09-30",
    "2025-12-31"
])


# ==========================================
# 2. FEATURES
# ==========================================

NUMERIC_FEATURES = [
    "AccountTenureMonths",
    "AverageBalance",
    "TransactionCount90Days",
    "TransactionAmount90Days",
    "AverageTransactionAmount90Days",
    "RemittanceCount90Days",
    "DebitCardActive",
    "FixedDepositActive",
    "RemittanceServiceActive"
]

CATEGORICAL_FEATURES = [
    "CustomerSegment",
    "AccountType"
]

FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


# ==========================================
# 3. LOAD DATA
# ==========================================

def load_data():

    print("\n[STEP 1] Loading historical dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = (
        ["CustomerID", "PredictionDate", TARGET]
        + FEATURE_COLUMNS
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df["PredictionDate"] = pd.to_datetime(
        df["PredictionDate"],
        errors="coerce"
    )

    if df["PredictionDate"].isna().any():
        raise ValueError(
            "Invalid PredictionDate values detected."
        )

    if df.duplicated(
        ["CustomerID", "PredictionDate"]
    ).any():
        raise ValueError(
            "Duplicate customer-date snapshots detected."
        )

    if df[TARGET].isna().any():
        raise ValueError("Missing target labels detected.")

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    df = df.sort_values(
        ["PredictionDate", "CustomerID"]
    ).reset_index(drop=True)

    print(f"Total Records: {len(df):,}")

    print(
        "Overall Adoption Rate:",
        f"{df[TARGET].mean():.2%}"
    )

    return df


# ==========================================
# 4. CHRONOLOGICAL SPLIT
# ==========================================

def prepare_data(df):

    print("\n[STEP 2] Preparing chronological datasets...")

    train_df = df[
        df["PredictionDate"].isin(TRAIN_DATES)
    ].copy()

    validation_df = df[
        df["PredictionDate"] == VALIDATION_DATE
    ].copy()

    test_df = df[
        df["PredictionDate"] == TEST_DATE
    ].copy()

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    if test_df.empty:
        raise ValueError("Testing dataset is empty.")

    # Check label-window separation.
    latest_train_label_date = (
        train_df["PredictionDate"].max()
        + pd.Timedelta(days=90)
    )

    if latest_train_label_date > VALIDATION_DATE:
        raise ValueError(
            "Training labels overlap the validation period."
        )

    print(f"Training: {len(train_df):,}")
    print(f"Validation: {len(validation_df):,}")
    print(f"Testing: {len(test_df):,}")

    print(
        "Training Adoption Rate:",
        f"{train_df[TARGET].mean():.2%}"
    )

    print(
        "Validation Adoption Rate:",
        f"{validation_df[TARGET].mean():.2%}"
    )

    print(
        "Test Adoption Rate:",
        f"{test_df[TARGET].mean():.2%}"
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET].astype(int)

    X_validation = validation_df[FEATURE_COLUMNS]
    y_validation = validation_df[TARGET].astype(int)

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
        validation_df
    )


# ==========================================
# 5. PREPROCESSING
# ==========================================

def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Support both older and newer sklearn versions.
    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    except TypeError:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                encoder
            )
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ]
    )


# ==========================================
# 6. DEFINE MODELS
# ==========================================

def get_models():

    models = {

        "Dummy": DummyClassifier(
            strategy="prior"
        ),

        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "GradientBoosting":
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=RANDOM_STATE
            )
    }

    return models


# ==========================================
# 7. TOP-K METRICS
# ==========================================

def calculate_top_k(
    y_true,
    probabilities,
    k=TOP_K
):

    results = pd.DataFrame({
        "Actual": np.asarray(y_true),
        "Probability": np.asarray(probabilities)
    })

    results = results.sort_values(
        "Probability",
        ascending=False
    )

    k = min(k, len(results))

    top_k = results.head(k)

    precision_at_k = top_k["Actual"].mean()

    baseline_rate = results["Actual"].mean()

    lift_at_k = (
        precision_at_k / baseline_rate
        if baseline_rate > 0
        else 0.0
    )

    return precision_at_k, lift_at_k


# ==========================================
# 8. EVALUATE MODEL
# ==========================================

def evaluate_model(
    model_name,
    pipeline,
    X_validation,
    y_validation
):

    probabilities = pipeline.predict_proba(
        X_validation
    )[:, 1]

    if not np.isfinite(probabilities).all():
        raise ValueError(
            f"Invalid probabilities from {model_name}"
        )

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    precision_at_500, lift_at_500 = (
        calculate_top_k(
            y_validation,
            probabilities,
            TOP_K
        )
    )

    metrics = {

        "Model": model_name,

        "Accuracy": accuracy_score(
            y_validation,
            predictions
        ),

        "Precision": precision_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "F1": f1_score(
            y_validation,
            predictions,
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_validation,
            probabilities
        ),

        "AveragePrecision": average_precision_score(
            y_validation,
            probabilities
        ),

        "BrierScore": brier_score_loss(
            y_validation,
            probabilities
        ),

        "PrecisionAt500": precision_at_500,

        "LiftAt500": lift_at_500
    }

    print(f"\nMODEL: {model_name}")
    print("-" * 55)

    for key, value in metrics.items():

        if key != "Model":
            print(f"{key}: {value:.4f}")

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        )
    )

    return metrics, probabilities


# ==========================================
# 9. SAVE VALIDATION PREDICTIONS
# ==========================================

def save_predictions(
    model_name,
    validation_df,
    probabilities
):

    prediction_df = validation_df[
        [
            "CustomerID",
            "PredictionDate",
            TARGET
        ]
    ].copy()

    prediction_df["AdoptionProbability"] = (
        probabilities
    )

    prediction_path = (
        REPORT_DIR
        / f"{model_name}_validation_predictions.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print(f"Saved predictions: {prediction_path}")


# ==========================================
# 10. SAVE MODEL
# ==========================================

def save_model(model_name, pipeline):

    if model_name == "Dummy":
        return

    model_path = (
        MODEL_DIR
        / f"mobile_banking_{model_name}.joblib"
    )

    joblib.dump(
        pipeline,
        model_path
    )

    print(f"Saved model: {model_path}")


# ==========================================
# 11. MODEL COMPARISON CHART
# ==========================================

def create_comparison_chart(results_df):

    metrics_to_plot = [
        "ROC_AUC",
        "AveragePrecision",
        "PrecisionAt500",
        "LiftAt500"
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    axes = axes.flatten()

    for ax, metric in zip(
        axes,
        metrics_to_plot
    ):

        ax.bar(
            results_df["Model"],
            results_df[metric],
            color=[
                "#999999",
                "#4472C4",
                "#70AD47",
                "#ED7D31"
            ]
        )

        ax.set_title(metric)
        ax.set_ylabel("Score")
        ax.tick_params(
            axis="x",
            rotation=20
        )

        ax.grid(
            axis="y",
            alpha=0.25
        )

    plt.tight_layout()

    chart_path = (
        REPORT_DIR
        / "model_comparison.png"
    )

    plt.savefig(
        chart_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved comparison chart: {chart_path}")


# ==========================================
# 12. TRAIN AND COMPARE
# ==========================================

def train_and_compare(
    X_train,
    X_validation,
    y_train,
    y_validation,
    validation_df
):

    print("\n[STEP 3] Training and comparing models...")

    models = get_models()

    results = []

    for model_name, classifier in models.items():

        print("\n" + "=" * 60)
        print(f"TRAINING: {model_name}")
        print("=" * 60)

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor()
                ),
                (
                    "classifier",
                    classifier
                )
            ]
        )

        pipeline.fit(
            X_train,
            y_train
        )

        metrics, probabilities = evaluate_model(
            model_name,
            pipeline,
            X_validation,
            y_validation
        )

        results.append(metrics)

        save_predictions(
            model_name,
            validation_df,
            probabilities
        )

        save_model(
            model_name,
            pipeline
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "AveragePrecision",
        ascending=False
    ).reset_index(drop=True)

    comparison_path = (
        REPORT_DIR / "model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(
        f"\nComparison saved to: {comparison_path}"
    )

    create_comparison_chart(results_df)

    return results_df


# ==========================================
# 13. MAIN
# ==========================================

def main():

    print("=" * 65)
    print("DAY 8: BANKING PRODUCT PROPENSITY")
    print("RANDOM FOREST & GRADIENT BOOSTING")
    print("=" * 65)

    df = load_data()

    (
        X_train,
        X_validation,
        y_train,
        y_validation,
        validation_df
    ) = prepare_data(df)

    results_df = train_and_compare(
        X_train,
        X_validation,
        y_train,
        y_validation,
        validation_df
    )

    best_model = results_df.iloc[0]["Model"]

    print("\n" + "=" * 65)
    print("DAY 8 MODEL SELECTION")
    print("=" * 65)

    print(
        "Best Model by Average Precision:",
        best_model
    )

    print(
        "\nIMPORTANT:"
        "\nModel selection uses validation data only."
        "\nThe final test period remains untouched."
    )

    print("\nDAY 8 COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
