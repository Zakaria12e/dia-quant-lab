"""Vue 06 · Paper Trading : état du portefeuille fictif, signal de la prochaine séance, journal exportable.

Le moteur de paper trading est le livrable D08 ; cette vue ne fait que LIRE son
journal (reports/d08/journal_paper_trading.csv, via src/paper_trading.py). Elle
n'invente aucune séance : sans journal, elle le dit et montre la décision du jour.
"""

import streamlit as st

from src import paper_trading as PT
from src import strategy as S
from ui import cache, theme
from ui import composants as C

theme.page("06 · Paper Trading", "📝",
           sous_titre="Argent fictif — 100 000 $ virtuels, aucun compte de courtage réel. Suivi de la stratégie gelée "
                      "sur des séances réelles NOUVELLES, postérieures à l'entraînement des modèles.")

cfg = S.strategy_config()
journal = cache.journal_paper()
d = cache.decision()
SENS = {"acheter": "Acheter", "vendre": "Vendre", "rien": "Aucun ordre"}

# --------------------------------------------------------------------------- état du portefeuille
st.subheader("État du portefeuille fictif")
if journal is None:
    st.info("**Le paper trading (D08) n'a pas encore démarré** : aucune séance nouvelle n'a encore été suivie, "
            f"aucun journal n'existe dans `{PT.JOURNAL.relative_to(PT.RACINE).as_posix()}`. Le portefeuille fictif "
            f"part de {C.texte_valeur(cfg['capital'], '$')} en cash.", icon="⏳")
else:
    e = PT.etat_portefeuille(journal, cfg["capital"])
    k = st.columns(4)
    with k[0]:
        C.carte_metrique(f"Valeur — {e['date'].date().isoformat()}", e["valeur"], "$",
                         aide=f"Performance depuis le départ : {C.texte_valeur(e['performance_pct'], '%')}.")
    with k[1]:
        C.carte_metrique("Cash", e["cash"], "$")
    with k[2]:
        C.carte_metrique("Quantité détenue", e["quantite"], "parts", decimales=2)
    with k[3]:
        C.carte_metrique("Part investie", 100 * e["w"], "%", decimales=0,
                         aide=f"{e['n_seances']} séances suivies, {e['n_ordres']} ordre(s) fictif(s).")

# --------------------------------------------------------------------------- signal de la prochaine séance
st.subheader("Signal et ordre fictif")
st.markdown(f"Source **{d['source']}** (paramètres gelés) — décision du **{d['date_decision'].date()}**, "
            f"exécution fictive à l'ouverture du **{d['date_execution'].date()}**.")
c1, c2, c3 = st.columns(3)
with c1:
    C.carte_metrique("Ordre fictif", "Rester en liquidités" if d["rester_liquide"] else SENS[d["sens"]],
                     aide="Argent fictif : aucun ordre n'est transmis à un courtier.")
with c2:
    C.carte_metrique("Prévision du rendement", d["prevision_pct"], "% par jour", decimales=3)
with c3:
    C.carte_metrique("Poids cible → quantité cible",
                     f"{C.texte_valeur(100 * d['w_execute'], '%', 0)} → "
                     f"{C.texte_valeur(d['quantite_cible'], decimales=2)} parts")
st.info(f"**Motif :** {d['motif']}", icon="🧾")
if journal is None:
    st.caption("Aperçu seulement : c'est la dernière décision possible avec les prévisions enregistrées de D03/D05. "
               "En D08, chaque nouvelle séance réelle recevra sa prévision, sa décision et, le cas échéant, son "
               "ordre fictif.")

# --------------------------------------------------------------------------- journal
st.subheader("Journal des séances")
if journal is None:
    st.caption("Le journal apparaîtra ici dès la première séance suivie (date, signal, ordre, prix, état du "
               "capital, motif), avec un bouton d'export CSV.")
else:
    C.tableau(journal, {"date_seance": "Séance", "date_decision": "Décision", "prevision_pct": "Prévision (% par jour)",
                        "sens": "Ordre", "quantite_echangee": "Quantité échangée", "prix_execute": "Prix exécuté ($)",
                        "frais_usd": "Frais ($)", "cash": "Cash ($)", "valeur": "Valeur ($)", "w": "Part investie",
                        "motif": "Motif"}, hauteur=380)
    st.download_button("Télécharger le journal (CSV)", data=journal.to_csv(index=False).encode("utf-8"),
                       file_name="journal_paper_trading.csv", mime="text/csv")
