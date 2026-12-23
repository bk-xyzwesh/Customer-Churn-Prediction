# Prédiction du départ client

Projet final Python Advanced AI Libraries, B3 IA & Data, ECE Paris.

L'application prédit si un client d'un opérateur télécom risque de partir, et affiche son pourcentage de risque.

## Groupe

- Imane Elissia Ouaza
- Salif Marico
- Balla Konate
- Amadou Dramane Sidibé
- Youssouf Madani Traoré

## Contenu du dépôt

| Fichier | Rôle |
|---|---|
| `churn.ipynb` | Notebook : nettoyage, entraînement et évaluation |
| `entrainement_modele.py` | Script : pipeline, entraînement et réglage du paramètre C (GridSearchCV) |
| `app.py` | Application Streamlit |
| `model.joblib` | Modèle entraîné, avec son prétraitement |
| `requirements.txt` | Bibliothèques et versions |
| `report.pdf` | Rapport |
| `presentation.pptx` | Présentation |

## Installer et lancer l'application

Il faut Python 3.13. Dans un terminal ouvert dans le dossier du projet :

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

L'application s'ouvre dans le navigateur, à l'adresse http://localhost:8501.

La version de scikit-learn doit rester la 1.6.1 : c'est celle qui a servi à enregistrer le modèle.

## Données

Jeu de données [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle) : 7 043 clients et 21 colonnes. Après suppression de 11 lignes incomplètes, il reste 7 032 clients.

Pour relancer le notebook, téléchargez le fichier CSV sur Kaggle et importez-le dans la première cellule (Google Colab).

Pour lancer le script d'entraînement, placez le fichier `WA_Fn-UseC_-Telco-Customer-Churn.csv` à côté de `entrainement_modele.py`, puis :

```
python entrainement_modele.py
```

## Modèle et résultats

Régression logistique dans un pipeline scikit-learn, avec `class_weight="balanced"`. Le paramètre C est réglé par validation croisée à 5 plis (score F1) : la valeur retenue est C = 1. Résultats sur les 1 055 clients de test :

| Mesure | Résultat |
|---|---|
| Accuracy | 0,72 |
| Précision (clients qui partent) | 0,49 |
| Rappel (clients qui partent) | 0,78 |
| Score F1 (clients qui partent) | 0,60 |

## Vidéo de démonstration

[Lien de la vidéo]
