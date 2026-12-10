from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


DATA_FOLDER = Path(__file__).resolve().parent
TARGET_COLUMN = "diagnosis"
ID_COLUMNS = ["participant_id", "session_id"]
CATEGORICAL_COLUMNS = ["sex", "marital_status", "ethnic_cat", "apoe4"]
RANDOM_SEED = 42
CLASS_NAMES = {0: "Class 0", 1: "Class 1", 2: "Class 2"}

NN_EXPERIMENTS = [
    {"hidden_layer_sizes": (32,), "alpha": 0.0001, "learning_rate_init": 0.001},
    {"hidden_layer_sizes": (64, 32), "alpha": 0.0001, "learning_rate_init": 0.001},
    {"hidden_layer_sizes": (64, 32), "alpha": 0.001, "learning_rate_init": 0.0005},
]

SVM_EXPERIMENTS = [
    {"kernel": "linear", "C": 0.1},
    {"kernel": "linear", "C": 1.0},
    {"kernel": "linear", "C": 10.0},
    {"kernel": "rbf", "C": 0.1},
    {"kernel": "rbf", "C": 1.0},
    {"kernel": "rbf", "C": 10.0},
    {"kernel": "poly", "C": 0.1},
    {"kernel": "poly", "C": 1.0},
    {"kernel": "poly", "C": 10.0},
]


def load_data():
    """Load each split and separate diagnosis labels from input features."""
    train = pd.read_csv(DATA_FOLDER / "Alzheimer_train.csv")
    validation = pd.read_csv(DATA_FOLDER / "Alzheimer_val.csv")
    test = pd.read_csv(DATA_FOLDER / "Alzheimer_test.csv")

    splits = []
    for data in (train, validation, test):
        x = data.drop(columns=[TARGET_COLUMN, *ID_COLUMNS])
        y = data[TARGET_COLUMN].astype(int)
        if data.isna().any().any():
            raise ValueError("A CSV contains missing values.")
        splits.append((x, y))

    x_train, y_train = splits[0]
    for x, _ in splits[1:]:
        if x.columns.tolist() != x_train.columns.tolist():
            raise ValueError("The data splits have different feature columns.")

    return (*splits[0], *splits[1], *splits[2])


def make_preprocessor(x_train):
    """Scale numeric inputs and encode each categorical value as a separate feature."""
    numeric_columns = [
        column for column in x_train.columns
        if column not in CATEGORICAL_COLUMNS
    ]
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categories",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )


def make_model(model_type, settings, preprocessor):
    """ preprocessing and classification pipeline."""
    if model_type == "Neural network":
        classifier = MLPClassifier(
            **settings,
            max_iter=500,
            early_stopping=True,
            n_iter_no_change=20,
            random_state=RANDOM_SEED,
        )
    else:
        classifier = SVC(**settings, class_weight="balanced")

    # Keeping preprocessing in the pipeline makes it fit only on each training fold.
    return Pipeline(
        [
            ("prepare_data", preprocessor),
            ("model", classifier),
        ]
    )


def choose_settings(
    model_type,
    experiments,
    preprocessor,
    x_train,
    y_train,
    x_validation,
    y_validation,
):
    """Choosing the configuration with the highest validation macro-F1 score."""
    best_settings = None
    best_score = -1

    print(f"\n{model_type}: validation results")
    for settings in experiments:
        model = make_model(model_type, settings, preprocessor)
        model.fit(x_train, y_train)
        predictions = model.predict(x_validation)
        # Macro-F1 gives each diagnosis class equal weight.
        score = f1_score(
            y_validation, predictions, average="macro", zero_division=0
        )
        print(f"  {settings} -> macro-F1: {score:.3f}")

        if score > best_score:
            best_settings = settings
            best_score = score

    if best_settings is None:
        raise ValueError(f"No experiment settings were provided for {model_type}.")

    print(f"  Best setting: {best_settings}")
    print(f"  Best validation macro-F1: {best_score:.3f}")
    return best_settings


def plot_learning_curve(model_type, settings, preprocessor, x_train, y_train, axis):
    """Compare training and 5-fold cross-validation scores as training data grows."""
    model = make_model(model_type, settings, preprocessor)

    #Stratification keeps the class proportions similar in each fold.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    sizes, train_scores, validation_scores = learning_curve(
        model,
        x_train,
        y_train,
        train_sizes=np.linspace(0.2, 1.0, 5),
        cv=folds,
        scoring="f1_macro",
        n_jobs=-1,
    )

    axis.plot(sizes, train_scores.mean(axis=1), marker="o", label="Training")
    axis.plot(sizes, validation_scores.mean(axis=1), marker="o", label="Cross-validation")
    axis.set_title(f"{model_type} learning curve")
    axis.set_xlabel("Training examples")
    axis.set_ylabel("Macro-F1")
    axis.set_ylim(0, 1.05)
    axis.grid(True, alpha=0.3)
    axis.legend()


def evaluate_model(model_type, model, x_test, y_test, labels, axis):
    """Print overall and per-class test scores, then draw a confusion matrix."""
    predictions = model.predict(x_test)
    scores = {

        #balanced accuracy averages recall by class, whereas macro-F1 averages F1 by class.
        "accuracy": accuracy_score(y_test, predictions),
        "balanced accuracy": balanced_accuracy_score(y_test, predictions),
        "macro-F1": f1_score(y_test, predictions, average="macro", zero_division=0),
    }

    print(f"\n{model_type}: test results")
    for name, value in scores.items():
        print(f"  {name}: {value:.3f}")
    print(
        classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=[CLASS_NAMES.get(label, f"Class {label}") for label in labels],
            zero_division=0,
        )
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=labels,
        display_labels=[CLASS_NAMES.get(label, f"Class {label}") for label in labels],
        cmap="Blues",
        colorbar=False,
        ax=axis,
    )
    axis.set_title(f"{model_type}: test predictions")

    return scores


def main():

    """Tune on validation data, then evaluate the selected models on test data."""
    x_train, y_train, x_validation, y_validation, x_test, y_test = load_data()
    labels = sorted(y_train.unique())
    if labels != sorted(y_validation.unique()) or labels != sorted(y_test.unique()):
        raise ValueError("The data splits must contain the same diagnosis labels.")

    preprocessor = make_preprocessor(x_train)
    experiments = {
        "Neural network": NN_EXPERIMENTS,
        "SVM": SVM_EXPERIMENTS,
    }
    chosen_settings = {}

    for model_type, settings_list in experiments.items():
        chosen_settings[model_type] = choose_settings(
            model_type,
            settings_list,
            preprocessor,
            x_train,
            y_train,
            x_validation,
            y_validation,
        )

    curve_figure, curve_axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, (model_type, settings) in zip(curve_axes, chosen_settings.items()):
        plot_learning_curve(
            model_type, settings, preprocessor, x_train, y_train, axis
        )
    curve_figure.tight_layout()
    curve_figure.savefig(DATA_FOLDER / "learning_curves.png", dpi=150)

    # After tuning, train on all development data and keep the test set untouched.
    x_development = pd.concat([x_train, x_validation], ignore_index=True)
    y_development = pd.concat([y_train, y_validation], ignore_index=True)
    confusion_figure, confusion_axes = plt.subplots(1, 2, figsize=(12, 5))

    for axis, (model_type, settings) in zip(confusion_axes, chosen_settings.items()):
        model = make_model(model_type, settings, preprocessor)
        model.fit(x_development, y_development)
        evaluate_model(model_type, model, x_test, y_test, labels, axis)

        if model_type == "Neural network":
            plt.figure(figsize=(7, 4))
            plt.plot(model.named_steps["model"].loss_curve_)
            plt.title("Neural network training loss")
            plt.xlabel("Training iteration")
            plt.ylabel("Loss")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(DATA_FOLDER / "nn_training_history.png", dpi=150)

    confusion_figure.tight_layout()
    confusion_figure.savefig(DATA_FOLDER / "confusion_matrices.png", dpi=150)
    print("\nPlots saved: learning_curves.png, confusion_matrices.png,")
    print("             nn_training_history.png")
    plt.show()


if __name__ == "__main__":
    main()
