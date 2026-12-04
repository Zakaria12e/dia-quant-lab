"""Vue 03 · Risk Management : volatilité conditionnelle, VaR, ES, vérification, contraintes d'exposition.

Aucun calcul ici : risque prévu (risk.risk_today / risk_series, modèle gelé),
violations, plafonds de position et exposition viennent de src/ via ui/cache.py.
"""

import pandas as pd
import streamlit as st

from src import controle_risque as CR
from src import marche as M
from ui import cache, theme
from ui import composants as C
from ui import graphiques as G

theme.page("03 · Risk Management", "🛡️",
           sous_titre="Modèle de risque gelé de D04 : EGARCH, paramètres estimés sur 2018-2022 et appliqués sans "
                      "ré-estimation. VaR et ES sont des pertes positives sur une séance.")

modele = cache.modele_risque()
rq = cache.risque_demain()
pv = lambda x, u: C.texte_valeur(x, u)  # noqa: E731  (mise en forme seulement)

# --------------------------------------------------------------------------- risque de la prochaine séance
st.subheader(f"Risque de la prochaine séance — {rq['date_cible'].date().isoformat()}")
c1, c2, c3, c4 = st.columns(4)
with c1:
    C.carte_metrique("Volatilité prévue σ", f"{pv(rq['sigma_pct'], '%')} par jour",
                     aide=f"Annualisée (σ × √252) : {pv(rq['sigma_annuelle_pct'], '%')} par an.")
    st.caption(f"soit {pv(rq['sigma_annuelle_pct'], '%')} par an")
with c2:
    C.carte_metrique("VaR 95 %", f"{pv(rq['var95_pct'], '%')} · {pv(rq['var95_usd'], '$')}",
                     aide=f"Perte dépassée une séance sur vingt, sur un capital de {pv(rq['capital'], '$')}.")
with c3:
    C.carte_metrique("Expected Shortfall 95 %", f"{pv(rq['es95_pct'], '%')} · {pv(rq['es95_usd'], '$')}",
                     aide="Perte moyenne les jours où la VaR 95 % est dépassée.")
with c4:
    C.carte_metrique("Prévision faite le → séance prévue",
                     f"{rq['date_prevision'].date().isoformat()} → {rq['date_cible'].date().isoformat()}",
                     aide="La prévision n'utilise que l'information connue à la clôture de la date de prévision.")

# --------------------------------------------------------------------------- graphiques
etat = cache.etat_systeme()
fenetres = M.fenetres()
debut, fin = st.slider("Période (séances prévues)", min_value=etat["premiere_seance"],
                       max_value=etat["derniere_seance"],
                       value=(pd.Timestamp("2023-01-03").date(), etat["derniere_seance"]), format="YYYY-MM-DD")
df = cache.serie_risque(debut, fin)
st.plotly_chart(G.volatilite_vs_realise(df, fenetres), width="stretch")

niveau = st.radio("Niveau de la VaR et de l'ES", [95, 99], horizontal=True, format_func=lambda n: f"{n} %")
st.plotly_chart(G.var_es_violations(df, niveau, fenetres), width="stretch")
rv = CR.resume_violations(df, niveau)
st.caption(f"Sur la période : {rv['violations']} violation(s) sur {C.texte_valeur(rv['jours'])} séances, soit "
           f"{pv(rv['taux_pct'], '%')} (attendu : {pv(rv['attendu_pct'], '%')}).")

# --------------------------------------------------------------------------- vérification
st.subheader("La VaR est-elle juste ? Vérification de D04")
st.markdown("p > 0,05 : test réussi. **Kupiec** : le nombre de violations est-il correct ? **Christoffersen** : "
            "les violations sont-elles dispersées ? **Acerbi-Székely** : l'ES n'est-il pas trop optimiste ?")
fen = st.radio("Fenêtre", ["validation", "test"], horizontal=True, format_func=str.capitalize, key="fenetre_verif")
verif = CR.verification()
C.tableau(verif[verif["fenetre"] == fen],
          {"modele": "Méthode", "niveau": "Niveau (%)", "violations": "Violations", "taux_observe_pct": "Taux observé (%)",
           "kupiec_p": "Kupiec p", "christoffersen_ind_p": "Christoffersen p", "z2_p": "ES p (Acerbi-Székely)",
           "conclusion": "Conclusion"})

# --------------------------------------------------------------------------- contraintes d'exposition
st.subheader("Contraintes de position et exposition")
params = cache.parametres_strategie()
source = params["source_retenue"]
cx = CR.contraintes_exposition(rq, params["parametres"][source], params["budget_var95_usd"])
ex = CR.exposition_actuelle(cache.courbes_d06(), source)
k1, k2, k3, k4 = st.columns(4)
with k1:
    C.carte_metrique("Budget de VaR 95 %", cx["budget_var95_usd"], "$",
                     aide="Plafond fixé dans configs/frozen.yaml : w ≤ budget / VaR 95 % prévue (en USD sur le capital).")
with k2:
    C.carte_metrique(f"VaR 95 % prévue — {cx['date_cible'].date().isoformat()}", cx["var95_usd"], "$")
with k3:
    C.carte_metrique("Poids maximal autorisé", 100 * cx["poids_max"], "%", decimales=0,
                     aide="min(1, budget / VaR 95 %)" + ("" if cx["vol_cible_pct"] is None
                                                       else ", puis min(1, vol cible / σ)")
                          + f". Plafond VaR : {pv(100 * cx['poids_max_var'], '%')}.")
with k4:
    C.carte_metrique(f"Exposition actuelle — {source}", 100 * ex["w"], "%", decimales=0,
                     aide=f"Part investie à la clôture du {ex['date'].date().isoformat()}, dernière séance du "
                          f"backtest de test (D06) ; valeur du portefeuille {pv(ex['valeur_usd'], '$')}.")
st.caption("Long ou cash uniquement : fraction investie dans [0, 100 %], ni levier, ni vente à découvert. "
           + ("Source retenue sans ciblage de volatilité : seul le plafond de VaR s'applique."
              if cx["vol_cible_pct"] is None else ""))

# --------------------------------------------------------------------------- modèle gelé
st.subheader("Modèle retenu et paramètres gelés")
st.markdown(f"**{modele['nom']}** — estimé le {modele['date_estimation'].replace('T', ' à ')} sur "
            f"{modele['periode_apprentissage'][0]} → {modele['periode_apprentissage'][1]} "
            f"(plus petit AIC d'apprentissage), relu depuis `models/risk_params.json` sans ré-estimation.")
C.tableau(CR.modele_gele(modele), {"parametre": "Paramètre", "valeur": "Valeur", "role": "Rôle"})
