"""
Personne 1 — Dataset : chargement et nettoyage des données
Projet : Customer-Churn-Prediction

Le script cherche le fichier CSV Telco Customer Churn dans :
- data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
- ou à la racine du projet.

Il enregistre le fichier nettoyé dans data/processed/.
"""

from pathlib import Path
import pandas as pd


# Dossier dans lequel se trouve ce script (racine du projet, idéalement)
PROJECT_DIR = Path(__file__).resolve().parent

POSSIBLE_FILES = [
    PROJECT_DIR / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
    PROJECT_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

OUTPUT_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "telco_customer_churn_clean.csv"
)


def find_dataset():
    """Retrouve le fichier CSV source."""
    for file_path in POSSIBLE_FILES:
        if file_path.exists():
            return file_path

    raise FileNotFoundError(
        "Dataset introuvable. Place le fichier "
        "'WA_Fn-UseC_-Telco-Customer-Churn.csv' dans data/raw/ "
        "ou à la racine du projet."
    )


def load_and_clean_dataset():
    """Charge, vérifie et nettoie le dataset."""
    input_file = find_dataset()

    print(f"Chargement du fichier : {input_file}")
    df = pd.read_csv(input_file)

    # 1. Nettoyer les noms de colonnes et les espaces dans les textes
    df.columns = df.columns.str.strip()
    for column in df.select_dtypes(include=["object"]).columns:
        df[column] = df[column].str.strip()

    print("\nDimensions initiales :", df.shape)

    # 2. Supprimer les lignes entièrement vides et les doublons
    df = df.dropna(how="all")
    duplicate_count = df.duplicated().sum()
    df = df.drop_duplicates()

    # 3. Convertir TotalCharges en numérique.
    # Les chaînes vides deviennent des valeurs manquantes.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].replace("", pd.NA),
            errors="coerce"
        )

    # 4. Supprimer les lignes sans variable cible (Churn)
    if "Churn" in df.columns:
        df = df.dropna(subset=["Churn"])

    # 5. Traiter les valeurs manquantes restantes :
    # médiane pour les colonnes numériques, mode pour les colonnes texte.
    numeric_columns = df.select_dtypes(include="number").columns
    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    for column in numeric_columns:
        if df[column].isna().any():
            median_value = df[column].median()
            df[column] = df[column].fillna(median_value)

    for column in categorical_columns:
        if df[column].isna().any():
            modes = df[column].mode()
            if not modes.empty:
                df[column] = df[column].fillna(modes.iloc[0])

    # 6. Réinitialiser les index après nettoyage
    df = df.reset_index(drop=True)

    # 7. Créer le dossier de sortie et enregistrer le résultat
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print("\nNettoyage terminé.")
    print("Doublons supprimés :", duplicate_count)
    print("Dimensions finales :", df.shape)
    print("Valeurs manquantes restantes :", int(df.isna().sum().sum()))
    print(f"Fichier nettoyé enregistré dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    load_and_clean_dataset()
