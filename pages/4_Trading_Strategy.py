"""Vue 04 · Trading Strategy : règle écrite, signal daté, motif, quantité cible, rester liquide.

Aucun calcul ici : la décision vient de strategy.decision_today (même fonction
que le notebook D06 et que le paper trading), via ui/cache.py.
"""

import streamlit as st

from src import strategy as S
from ui import cache, theme
from ui import composants as C

theme.page("04 · Trading Strategy", "🎯",
           sous_titre="Décision après la clôture t, exécution à l'ouverture de la séance suivante t+1. "
                      "Long ou cash, fraction investie entre 0 et 100 % ; rester liquide est toujours légitime.")

params = cache.parametres_strategie()
retenue = params["source_retenue"]
SENS = {"acheter": "Acheter", "vendre": "Vendre", "rien": "Aucun ordre — position maintenue"}

# --------------------------------------------------------------------------- règle écrite
st.subheader("La règle écrite")
st.markdown(f"Source de prévision retenue : **{retenue}** — meilleur Sharpe net de la validation "
            f"({params['regle_choix']}), paramètres gelés le {params['date_gel'][:10]} "
            "(`models/strategy_params.json`).")
C.tableau(S.regle_ecrite(params["parametres"][retenue]),
          {"etape": "Étape", "regle": "Règle", "parametre_gele": f"Paramètres gelés ({retenue})"})

# --------------------------------------------------------------------------- signal du jour
st.subheader("Signal du jour")
source = st.selectbox("Source de prévision", list(params["parametres"]), index=list(params["parametres"]).index(retenue),
                      format_func=lambda s: f"{s} (retenue)" if s == retenue else s)
d = cache.decision(source)
execution = d["date_execution"].date().isoformat()
if d["rester_liquide"]:
    st.success(f"**Rester en liquidités** à l'ouverture du {execution} — option légitime : la règle ne justifie "
               "aucune position.", icon="💵")
elif d["sens"] == "rien":
    st.info(f"**{SENS['rien']}** à l'ouverture du {execution} : {C.texte_valeur(100 * d['w_execute'], '%', 0)} "
            "du portefeuille reste investi.", icon="⏸️")
else:
    st.warning(f"**{SENS[d['sens']]}** à l'ouverture du {execution} : passer de "
               f"{C.texte_valeur(100 * d['w_avant'], '%', 0)} à {C.texte_valeur(100 * d['w_execute'], '%', 0)} "
               "investi.", icon="📣")

c1, c2, c3, c4 = st.columns(4)
with c1:
    C.carte_metrique("Décision → exécution", f"{d['date_decision'].date().isoformat()} → {execution}",
                     aide="Décision après la clôture t ; ordre exécuté à l'ouverture de la séance suivante réelle.")
with c2:
    C.carte_metrique("Prévision du rendement", d["prevision_pct"], "% par jour", decimales=3,
                     aide=f"Prévision de {source} pour la séance du {execution} (rendement log).")
with c3:
    C.carte_metrique("Risque prévu (D04)", f"σ {C.texte_valeur(d['sigma_pct'], '%')} · VaR 95 % "
                     f"{C.texte_valeur(d['var95_usd'], '$')}",
                     aide="Volatilité et VaR 95 % prévues pour la séance d'exécution, modèle gelé.")
with c4:
    C.carte_metrique("Poids cible → quantité cible",
                     f"{C.texte_valeur(100 * d['w_cible'], '%', 0)} → {C.texte_valeur(d['quantite_cible'], decimales=2)} parts",
                     aide=f"Poids exécuté : {C.texte_valeur(100 * d['w_execute'], '%', 0)} (après la bande). "
                          f"Quantité = poids exécuté × {C.texte_valeur(d['valeur_portefeuille'], '$')} / clôture de t "
                          f"({C.texte_valeur(d['prix_reference'], '$', 2)}) ; l'ouverture de t+1 est encore inconnue.")
st.info(f"**Motif :** {d['motif']}", icon="🧾")
st.caption(f"La dernière prévision enregistrée (D03, D05) vise la séance du {execution} : c'est la dernière décision "
           "possible avec ces rapports. Le paper trading (D08) produira la décision des nouvelles séances.")

# --------------------------------------------------------------------------- comparaison des sources
st.subheader("Décision du jour selon chaque source")
C.tableau(cache.decisions_du_jour(),
          {"source": "Source", "retenue": "Retenue", "prevision_pct": "Prévision (% par jour)",
           "w_cible": "Poids cible", "w_execute": "Poids exécuté", "sens": "Ordre", "quantite_cible": "Quantité cible",
           "motif": "Motif"})

# --------------------------------------------------------------------------- historique
st.subheader(f"Les 20 dernières décisions — {source}")
C.tableau(cache.historique(source, 20),
          {"date_decision": "Décision (clôture)", "date_execution": "Exécution (ouverture)",
           "prevision_pct": "Prévision (% par jour)", "w_cible": "Poids cible", "w_execute": "Poids exécuté",
           "ordre": "Ordre", "motif": "Motif"})
