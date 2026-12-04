"""Accueil de l'application Quant Lab B09 (DIA) — point d'entrée : streamlit run app.py.

Aucun calcul ici : les chiffres viennent de src/synthese.py (lecture des
livrables), via le cache de ui/cache.py.
"""

import pandas as pd
import streamlit as st

from ui import cache, theme
from ui import composants as C

theme.page("Quant Lab B09 — DIA", "📊",
           sous_titre="Trading Intelligent · projet intégrateur — Hamza Aghazzaf · Zakaria El Bidali "
                      "— argent fictif, aucun compte réel")

st.markdown("> **Notre question (variante B09).** Les modèles de machine learning et de deep learning "
            "justifient-ils leur complexité face à SARIMAX sur un ETF de grandes entreprises, une fois "
            "mesurés leur gain de précision, leur coût de calcul et la rotation de portefeuille qu'ils induisent ?")

# --------------------------------------------------------------------------- parcours
st.subheader("Le parcours, en six étapes")
descriptions = [
    "Données DIA et SPY : prix, qualité, provenance du snapshot.",
    "Modèles : baselines, SARIMAX, Ridge, forêt, boosting, MLP.",
    "Risque : volatilité EGARCH, VaR et ES, limites d'exposition.",
    "Décision : règle écrite, signal daté, motif, quantité cible.",
    "Simulation : capital net de frais, journal, buy-and-hold.",
    "Paper trading : ordres fictifs sur de nouvelles séances.",
]
colonnes = st.columns(6)
for n, (col, (chemin, libelle, icone), texte) in enumerate(zip(colonnes, theme.PAGES[1:], descriptions), 1):
    with col:
        C.etape_parcours(n, libelle.split("· ")[-1], chemin, icone)
        st.caption(texte)

# --------------------------------------------------------------------------- synthèse
st.subheader("En bref")
cartes = cache.cartes_accueil()
m, rq, sh = cartes["modele_d05"], cartes["risque"], cartes["sharpe"]
c1, c2, c3, c4 = st.columns(4)
with c1:
    C.carte_metrique(f"R²_oos test — {m['modele']}", m["r2_oos_test_pct"], "%",
                     aide=f"Meilleur modèle ML/DL de D05, choisi sur la validation ({m['critere']}). "
                          "R²_oos > 0 : meilleur que la moyenne historique sur le test.")
with c2:
    C.carte_metrique(f"VaR 95 % — séance du {rq['date_cible'].date().isoformat()}", rq["var95_usd"], "$",
                     aide=f"Perte à 95 % sur une séance, sur un capital de "
                          f"{C.texte_valeur(rq['capital'], '$')}, modèle gelé {rq['modele']}, "
                          f"prévision faite le {rq['date_prevision'].date().isoformat()}.")
with c3:
    C.carte_metrique(f"Sharpe net test — {sh['source']} / buy-and-hold",
                     f"{C.texte_valeur(sh['sharpe_strategie'])} / {C.texte_valeur(sh['sharpe_buy_and_hold'])}",
                     aide="Stratégie retenue sur la validation contre buy-and-hold, fenêtre de test "
                          "2025-2026, nets de 0,10 % de coûts par côté (reports/d06/resultats_nets.csv).")
with c4:
    C.carte_metrique("Tests automatisés", cartes["n_tests"], "",
                     aide="Fonctions de test de tests/ (cas paramétrés compris) : anti-fuite, unités, "
                          "backtest, modèles gelés. Lancer : python -m pytest -q")

# --------------------------------------------------------------------------- état du système
st.subheader("État du système")
etat = cache.etat_systeme()
gauche, droite = st.columns([2, 3])
with gauche:
    st.dataframe(pd.DataFrame({
        "Élément": ["Snapshot", "Date d'acquisition", "Séances (DIA et SPY)", "Période", "PyTorch (MLP)", "Mode"],
        "Valeur": [etat["snapshot"], etat["date_snapshot"].isoformat(), C.texte_valeur(etat["seances"]),
                   f"{etat['premiere_seance'].isoformat()} → {etat['derniere_seance'].isoformat()}",
                   "disponible" if etat["pytorch"] else "absent (MLP non ré-entraînable)",
                   "démonstration (hors ligne)" if theme.mode_demo() else "réseau"],
    }), hide_index=True, width="stretch")
with droite:
    C.tableau(etat["modeles"], {"modele": "Modèle gelé", "fichier": "Fichier", "present": "Présent",
                                "date_gel": "Gelé le"})
