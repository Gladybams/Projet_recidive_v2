"""
Modélisation propre - sans fuite de données, avec one-hot encoding,
comparaison honnête de plusieurs modèles.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

df = pd.read_csv("recidivism_data.csv")
df.columns = [c.strip() for c in df.columns]
target = "Recidivism - Return to Prison numeric"

categorical_features = [
    "Race - Ethnicity",
    "Age At Release",
    "Convicting Offense Classification",
    "Convicting Offense Type",
    "Main Supervising District",
    "Release type: Paroled to Detainer united",
    "Part of Target Population",
]
numeric_features = ["Fiscal Year Released"]

X = df[categorical_features + numeric_features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)],
    remainder="passthrough",
)

models = {
    "Régression Logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
    "SVM (RBF, échantillon)": SVC(kernel="rbf", class_weight="balanced", probability=True),
}

# Le noyau RBF de SVM est O(n^2) : trop lent sur 20k+ lignes, et probability=True
# ajoute une validation croisée interne (Platt scaling) qui multiplie encore le coût.
# On l'entraîne donc sur un sous-échantillon stratifié, sans CV externe supplémentaire.
SVM_SAMPLE_SIZE = 1500

results = []
fitted_pipelines = {}

for name, model in models.items():
    is_svm = "SVM" in name
    if is_svm:
        X_train_m, _, y_train_m, _ = train_test_split(
            X_train, y_train, train_size=SVM_SAMPLE_SIZE, random_state=42, stratify=y_train
        )
    else:
        X_train_m, y_train_m = X_train, y_train

    # clone() est indispensable ici : sans lui, tous les pipelines partageraient
    # la même instance de ColumnTransformer, et le dernier .fit() écraserait
    # l'encodage appris par les modèles précédents (bug détecté en le vérifiant).
    pipe = Pipeline([("prep", clone(preprocessor)), ("clf", model)])
    pipe.fit(X_train_m, y_train_m)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    cv_note = "n/a (échantillon SVM)"
    if not is_svm:
        cv_scores = cross_val_score(pipe, X_train_m, y_train_m, cv=3, scoring="accuracy", n_jobs=-1)
        cv_note = round(cv_scores.mean(), 4)

    results.append({
        "Modèle": name,
        "Accuracy (test)": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
        "ROC-AUC": round(auc, 4),
        "CV accuracy (3-fold)": cv_note,
    })
    fitted_pipelines[name] = pipe
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Pas de récidive", "Récidive"]))
    print("Matrice de confusion :\n", confusion_matrix(y_test, y_pred))

results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False)
print("\n" + "=" * 70)
print("TABLEAU COMPARATIF FINAL")
print("=" * 70)
print(results_df.to_string(index=False))
results_df.to_csv("resultats_comparaison_modeles.csv", index=False)

best_name = results_df.iloc[0]["Modèle"]
best_pipe = fitted_pipelines[best_name]
print(f"\nMeilleur modèle (ROC-AUC) : {best_name}")

joblib.dump(best_pipe, "model_recidive.joblib")
joblib.dump(categorical_features + numeric_features, "model_features.joblib")
print("Modèle sauvegardé : model_recidive.joblib")
