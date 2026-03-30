import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

# CLASSIFIERS
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

# METRICS
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# ---------------------------------------------------
# LOAD DATA (FIXED)
# ---------------------------------------------------

def load_dataset():
    df = pd.read_csv("merged_dataset.csv")

    # Keep only numeric columns
    df = df.select_dtypes(include=[np.number])

    print("Initial shape:", df.shape)

    # Step 1: Drop columns with too many NaNs (>50%)
    threshold = len(df) * 0.5
    df = df.dropna(axis=1, thresh=threshold)

    # Step 2: Drop rows where target is NaN
    df = df.dropna(subset=[df.columns[-1]])

    # Step 3: Fill remaining NaNs with column median (more robust than mean)
    for col in df.columns[:-1]:
        df[col] = df[col].fillna(df[col].median())

    # Step 4: FINAL safety — drop any remaining NaNs (guarantee)
    df = df.dropna()

    print("After cleaning:", df.shape)

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Convert target to int
    y = y.astype(int)

    print("NaN in X after fix:", np.isnan(X).sum().sum())
    print("NaN in y after fix:", np.isnan(y).sum())

    # Detect if binary or multiclass
    n_classes = y.nunique()
    print(f"Number of classes: {n_classes} -> {'binary' if n_classes == 2 else 'multiclass'}")

    return X, y


# ---------------------------------------------------
# EVALUATION FUNCTION (FIXED for multiclass)
# ---------------------------------------------------

def evaluate_model(model, X_train, X_test, y_train, y_test):
    """
    Evaluates a classifier on train and test sets.
    Uses average='weighted' to support both binary and multiclass targets.
    """
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    avg = "weighted"   # <-- FIX: supports binary AND multiclass

    results = {
        "Train Accuracy":  accuracy_score(y_train, y_train_pred),
        "Test Accuracy":   accuracy_score(y_test,  y_test_pred),

        "Train Precision": precision_score(y_train, y_train_pred, average=avg, zero_division=0),
        "Test Precision":  precision_score(y_test,  y_test_pred,  average=avg, zero_division=0),

        "Train Recall":    recall_score(y_train, y_train_pred, average=avg, zero_division=0),
        "Test Recall":     recall_score(y_test,  y_test_pred,  average=avg, zero_division=0),

        "Train F1":        f1_score(y_train, y_train_pred, average=avg, zero_division=0),
        "Test F1":         f1_score(y_test,  y_test_pred,  average=avg, zero_division=0),
    }

    return results


# ---------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------

if __name__ == "__main__":

    # Load dataset
    X, y = load_dataset()

    # Debug check
    print("NaN in X:", np.isnan(X).sum().sum())
    print("NaN in y:", np.isnan(y).sum())

    # Normalize data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )

    # ---------------------------------------------------
    # A2 - RandomizedSearchCV (KNN Hyperparameter Tuning)
    # ---------------------------------------------------

    param_dist = {
        "n_neighbors": np.arange(1, 21)
    }

    knn = KNeighborsClassifier()

    random_search = RandomizedSearchCV(
        knn,
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring="f1_weighted",   # <-- FIX: was "f1" (binary only)
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    print("\nBest k (RandomizedSearchCV):", random_search.best_params_)
    print("Best CV F1 (weighted):", random_search.best_score_)

    # ---------------------------------------------------
    # A3 - MULTIPLE CLASSIFIERS
    # ---------------------------------------------------

    models = {
        "Perceptron":     Perceptron(),
        "SVM":            SVC(),
        "Decision Tree":  DecisionTreeClassifier(),
        "Random Forest":  RandomForestClassifier(),
        "AdaBoost":       AdaBoostClassifier(),
        "Naive Bayes":    GaussianNB(),
        "MLP":            MLPClassifier(max_iter=500),
    }

    results_table = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        results = evaluate_model(model, X_train, X_test, y_train, y_test)
        results["Model"] = name
        results_table.append(results)

    # Convert to DataFrame and reorder columns
    results_df = pd.DataFrame(results_table)
    col_order = ["Model",
                 "Train Accuracy", "Test Accuracy",
                 "Train Precision", "Test Precision",
                 "Train Recall", "Test Recall",
                 "Train F1", "Test F1"]
    results_df = results_df[col_order]

    print("\n================ MODEL COMPARISON ================")
    print(results_df.to_string(index=False))

    # Save results (for report)
    results_df.to_csv("model_results.csv", index=False)
    print("\nResults saved to model_results.csv")