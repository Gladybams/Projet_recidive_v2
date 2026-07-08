"""
Exploration + test statistique : y a-t-il une association significative
entre le type d'infraction initiale et la récidive ?
"""
import pandas as pd
from scipy.stats import chi2_contingency

df = pd.read_csv("recidivism_data.csv")
df.columns = [c.strip() for c in df.columns]
target = "Recidivism - Return to Prison numeric"

print("=" * 60)
print("APERÇU DU DATASET")
print("=" * 60)
print(df.shape)
print(df.dtypes)
print()
print("Taux de récidive global :", round(df[target].mean() * 100, 2), "%")
print()

print("=" * 60)
print("TAUX DE RÉCIDIVE PAR TYPE D'INFRACTION")
print("=" * 60)
print(df.groupby("Convicting Offense Type")[target].mean().sort_values(ascending=False) * 100)
print()

# ---- Test statistique : chi-carré d'indépendance ----
print("=" * 60)
print("TEST DU CHI-CARRÉ : Type d'infraction vs Récidive")
print("=" * 60)
contingency = pd.crosstab(df["Convicting Offense Type"], df[target])
chi2, p, dof, expected = chi2_contingency(contingency)
print(f"chi2 = {chi2:.2f}, ddl = {dof}, p-value = {p:.6f}")
if p < 0.05:
    print("=> On rejette H0 : il existe une association statistiquement significative")
    print("   entre le type d'infraction initiale et la récidive (p < 0.05).")
else:
    print("=> On ne peut pas rejeter H0 : pas d'association significative détectée.")
print()

# Même test sur la classe d'infraction
print("=" * 60)
print("TEST DU CHI-CARRÉ : Classe d'infraction vs Récidive")
print("=" * 60)
contingency2 = pd.crosstab(df["Convicting Offense Classification"], df[target])
chi2b, pb, dofb, _ = chi2_contingency(contingency2)
print(f"chi2 = {chi2b:.2f}, ddl = {dofb}, p-value = {pb:.6f}")
