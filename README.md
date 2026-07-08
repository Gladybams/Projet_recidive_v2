# Prévenir les cas de récidive grâce à la data science — v2

Version révisée du projet de fin d'études (2019). Objectif : identifier les facteurs
associés à la récidive et comparer plusieurs modèles de machine learning sur un jeu de
données public (Iowa Department of Corrections, 26 020 individus, sorties 2010-2015).

## Ce qui a changé par rapport à la v1

- **Correction d'une fuite de données** : la version originale utilisait une colonne
  (`Days to Recidivism`) qui n'existait que pour les personnes ayant récidivé, ce qui
  faussait complètement les scores (Random Forest à 100% d'accuracy). Cette colonne
  n'est plus utilisée.
- **Preprocessing propre** : one-hot encoding au lieu d'un mapping arbitraire de
  catégories vers des entiers.
- **Comparaison honnête de modèles** : Régression Logistique, Random Forest, Gradient
  Boosting, SVM — avec les mêmes métriques (accuracy, precision, recall, F1, ROC-AUC).
- **Ajout du test statistique manquant** : chi-carré d'indépendance pour répondre
  formellement à la deuxième problématique du projet.
- **Démo interactive** ajoutée (Streamlit).

## Résultats clés

- Modèle retenu : **Random Forest** (ROC-AUC ≈ 0.68)
- Association statistiquement significative confirmée entre type d'infraction et
  récidive (chi² = 247.20, p < 0.001)

## Structure du projet

```
recidivism_data.csv              # Dataset
Projet_recidive_v2.ipynb         # Notebook complet (exploration, tests, modélisation)
01_exploration.py                # Script d'exploration + test statistique
02_modeling.py                   # Script de modélisation (génère le modèle final)
app.py                           # Démo Streamlit
model_recidive.joblib            # Modèle entraîné (pipeline complet)
model_features.joblib            # Liste des features attendues par le modèle
options.json                     # Valeurs possibles pour chaque champ (utilisé par l'app)
feature_importances.csv          # Importance des variables du modèle final
requirements.txt                 # Dépendances
```

## Lancer la démo

```bash
pip install -r requirements.txt
streamlit run app.py
```

## ⚠️ Avertissement

Ce projet est à visée pédagogique et démonstrative. Le modèle reflète des corrélations
statistiques sur un échantillon historique et **ne doit pas** être utilisé pour une
décision individuelle réelle. L'utilisation de variables comme l'origine ethnique dans
des outils de scoring de récidive est un sujet éthique sensible et documenté (voir la
controverse autour de l'outil COMPAS aux États-Unis).
