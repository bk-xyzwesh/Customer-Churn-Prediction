
import sys
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
NOM_CSV = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def charger_donnees(chemin):
    """Charge et nettoie les données (repris du notebook, parties précédentes)."""
    df = pd.read_csv(chemin)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def decouper(df):
    """Découpage 70 % entraînement, 15 % validation, 15 % test (stratifié)."""
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
    )
    return X, X_train, X_val, X_test, y_train, y_val, y_test


def construire_pipeline(X):
    """Pipeline : mise à l'échelle des numériques, one-hot des textes, régression logistique."""
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    cat_cols = [c for c in X.columns if c not in num_cols]

    prepro = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    return Pipeline(
        [
            ("prep", prepro),
            # class_weight="balanced" : plus de poids à la classe la moins
            # fréquente (les clients qui partent)
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def main():
    dossier = Path(__file__).resolve().parent
    chemin = Path(sys.argv[1]) if len(sys.argv) > 1 else dossier / NOM_CSV

    df = charger_donnees(chemin)
    X, X_train, X_val, X_test, y_train, y_val, y_test = decouper(df)
    print("Tailles (entraînement, validation, test) :",
          X_train.shape[0], X_val.shape[0], X_test.shape[0])

    model = construire_pipeline(X)

    # Première version du modèle (C = 1 par défaut)
    model.fit(X_train, y_train)
    print("Score validation (avant réglage) :", round(model.score(X_val, y_val), 4))

    # Réglage de C : validation croisée à 5 plis, score F1
    params = {"clf__C": [0.01, 0.1, 1, 10]}
    grid = GridSearchCV(model, params, cv=5, scoring="f1")
    grid.fit(X_train, y_train)

    resultats = pd.DataFrame(grid.cv_results_)[
        ["param_clf__C", "mean_test_score", "std_test_score", "rank_test_score"]
    ]
    print("\nRésultats de la validation croisée (F1) :")
    print(resultats.to_string(index=False))

    print("\nMeilleur C :", grid.best_params_)
    print("Score validation (après réglage) :",
          round(grid.best_estimator_.score(X_val, y_val), 4))

    # Le modèle final est évalué sur le test et enregistré dans la partie
    # suivante (évaluation et sauvegarde).
    return grid.best_estimator_


if __name__ == "__main__":
    main()
