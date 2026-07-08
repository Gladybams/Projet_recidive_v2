"""
Démo Streamlit — Projet de fin d'études : Prévenir les cas de récidive
grâce à la data science.

Usage : streamlit run app.py
"""
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Analyse de la récidive — Projet de fin d'études", page_icon="📊", layout="centered")

# ---------- Chargement du modèle et des options ----------
@st.cache_resource
def load_model():
    pipe = joblib.load("model_recidive.joblib")
    features = joblib.load("model_features.joblib")
    return pipe, features

@st.cache_data
def load_options():
    with open("options.json", encoding="utf-8") as f:
        return json.load(f)

pipe, features = load_model()
options = load_options()

# ---------- En-tête ----------
st.title("📊 Analyse des facteurs de récidive")
st.caption("Projet de fin d'études — Data Science")

st.info(
    "**À visée pédagogique.** Ce modèle est entraîné sur un jeu de données public "
    "concernant des sorties de prison en Iowa (États-Unis, 2010-2015). Il illustre une "
    "démarche de machine learning et sert à explorer des tendances statistiques "
    "agrégées — ce n'est **pas** un outil de prédiction individuelle fiable, et il ne "
    "doit pas être utilisé pour une décision réelle concernant une personne."
)

with st.expander("ℹ️ À propos du modèle"):
    st.markdown(
        """
        - **Source des données** : Iowa Department of Corrections, jeu de données public
          de récidive à 3 ans (26 020 individus, sorties 2010-2015).
        - **Modèle** : Random Forest (choisi après comparaison honnête de 4 algorithmes
          sur les métriques accuracy / precision / recall / F1 / ROC-AUC).
        - **Performance test** : ROC-AUC ≈ 0.68, accuracy ≈ 0.61 — ce qui reflète un
          signal statistique réel mais modéré : ce type de prédiction reste
          intrinsèquement incertain avec ces seules variables.
        - **Limite connue** : le taux de récidive dépend de bien plus de facteurs que
          ceux disponibles ici (contexte social, accompagnement post-sortie, etc.).
        """
    )

st.divider()
st.subheader("Tester un profil")

col1, col2 = st.columns(2)
with col1:
    age = st.selectbox("Tranche d'âge à la sortie", options["Age At Release"])
    offense_type = st.selectbox("Type d'infraction", options["Convicting Offense Type"])
    offense_class = st.selectbox("Classe de l'infraction", options["Convicting Offense Classification"])
    year = st.slider("Année de sortie", 2010, 2015, 2013)
with col2:
    release_type = st.selectbox("Type de mise en liberté", options["Release type: Paroled to Detainer united"])
    district = st.selectbox("District de supervision", options["Main Supervising District"])
    target_pop = st.selectbox("Fait partie d'une population cible", options["Part of Target Population"])
    race = st.selectbox("Origine ethnique (variable statistique, cf. note ci-dessous)", options["Race - Ethnicity"])

st.caption(
    "⚠️ La variable d'origine ethnique est incluse ici uniquement pour rester fidèle "
    "aux données publiques d'origine et à l'analyse statistique du projet. Son usage "
    "dans un outil de scoring individuel réel est une pratique controversée et "
    "potentiellement discriminatoire (cf. les débats autour d'outils comme COMPAS aux "
    "États-Unis) — elle ne devrait jamais fonder une décision individuelle."
)

if st.button("Estimer", type="primary", use_container_width=True):
    sample = pd.DataFrame([{
        "Race - Ethnicity": race,
        "Age At Release": age,
        "Convicting Offense Classification": offense_class,
        "Convicting Offense Type": offense_type,
        "Main Supervising District": district,
        "Release type: Paroled to Detainer united": release_type,
        "Part of Target Population": target_pop,
        "Fiscal Year Released": year,
    }])[features]

    proba = pipe.predict_proba(sample)[0][1]

    st.metric("Probabilité de récidive estimée (à 3 ans)", f"{proba * 100:.1f} %")
    st.progress(min(max(proba, 0.0), 1.0))

    if proba >= 0.5:
        st.warning("Le modèle associe ce profil à une probabilité de récidive supérieure à la moyenne du jeu de données (33,6 %).")
    else:
        st.success("Le modèle associe ce profil à une probabilité de récidive inférieure ou proche de la moyenne du jeu de données (33,6 %).")

    st.caption(
        "Rappel : ce chiffre reflète des corrélations statistiques observées sur un "
        "échantillon historique, pas une prédiction certaine pour un individu donné."
    )

st.divider()
st.subheader("Ce que montrent les données")

tab1, tab2 = st.tabs(["Récidive par type d'infraction", "Facteurs les plus influents (modèle)"])

with tab1:
    st.markdown(
        "Un test du chi-carré confirme une association statistiquement significative "
        "entre le type d'infraction initiale et la récidive (p < 0.001)."
    )
    rates = pd.DataFrame({
        "Type d'infraction": ["Other", "Property", "Drug", "Public Order", "Violent"],
        "Taux de récidive (%)": [43.4, 36.0, 35.9, 29.3, 26.8],
    }).set_index("Type d'infraction")
    st.bar_chart(rates)

with tab2:
    try:
        imp = pd.read_csv("feature_importances.csv").head(10)
        imp["feature"] = imp["feature"].str.replace("cat__", "", regex=False).str.replace("remainder__", "", regex=False)
        st.bar_chart(imp.set_index("feature")["importance"])
    except FileNotFoundError:
        st.write("Fichier d'importances non trouvé.")

st.divider()
st.caption("Projet réalisé dans le cadre d'une soutenance de fin d'études. Données : Iowa DOC (domaine public).")
