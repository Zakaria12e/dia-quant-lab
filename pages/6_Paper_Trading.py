"""Vue 06 · Paper Trading : état du portefeuille fictif, signal de la prochaine séance, journal exportable.

Le moteur de paper trading est le livrable D08 ; cette vue ne fait que LIRE son
registre de décisions et son journal (reports/d08/, via src/paper_trading.py). Elle
n'invente aucune séance : sans journal, elle le dit ; sans registre, elle montre
l'aperçu de la décision du jour calculée avec les prévisions de D03/D05.
"""

import streamlit as st

from src import paper_trading as PT
from src import strategy as S
from ui import cache, theme
from ui import composants as C

theme.page("06 · Paper Trading",
           sous_titre="Argent fictif — 100 000 $ virtuels, aucun compte de courtage réel. Suivi de la stratégie gelée "
                      "sur des séances réelles NOUVELLES, postérieures à l'entraînement des modèles.")

cfg = S.strategy_config()
journal = cache.journal_paper()
registre = cache.registre_paper()
en_attente = PT.ordre_en_attente(registre, journal)
d = cache.decision()
SENS = {"acheter": "Acheter", "vendre": "Vendre", "rien": "Aucun ordre"}

# --------------------------------------------------------------------------- état du portefeuille
st.subheader("État du portefeuille fictif")
if journal is None and en_attente is not None:
    st.info(f"**Le paper trading a démarré** : la première décision est enregistrée pour la séance du "
            f"**{en_attente['date_execution'].date()}**. Le portefeuille fictif part de "
            f"{C.texte_valeur(cfg['capital'], '$')} en cash ; son état apparaîtra dès que cette séance sera close.")
elif journal is None:
    st.info("**Le paper trading (D08) n'a pas encore démarré** : aucune décision n'est enregistrée, "
            f"aucun journal n'existe dans `{PT.JOURNAL.relative_to(PT.RACINE).as_posix()}`. Le portefeuille fictif "
            f"part de {C.texte_valeur(cfg['capital'], '$')} en cash. Pour démarrer : "
            "`python -m src.paper_trading jour`.")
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
    directes = PT.n_seances_directes(journal)
    st.caption(f"Séances suivies **en direct** (décision enregistrée avant l'ouverture) : **{directes}** sur "
               f"{PT.SEANCES_DIRECT_MINIMUM} minimum exigées par le cahier. Les séances « rattrapage » "
               "n'y comptent pas.")

# --------------------------------------------------------------------------- signal de la prochaine séance
st.subheader("Signal et ordre fictif")
if en_attente is not None:
    st.markdown(f"Source **{en_attente['source']}** (paramètres gelés) — décision du "
                f"**{en_attente['date_decision'].date()}** (mode **{en_attente['mode']}**), exécution fictive à "
                f"l'ouverture du **{en_attente['date_execution'].date()}**.")
    c1, c2, c3 = st.columns(3)
    with c1:
        C.carte_metrique("Ordre fictif", "Rester en liquidités" if en_attente["rester_liquide"]
                         else SENS[en_attente["sens"]],
                         aide="Argent fictif : aucun ordre n'est transmis à un courtier.")
    with c2:
        C.carte_metrique("Prévision du rendement", en_attente["prevision_pct"], "% par jour", decimales=3)
    with c3:
        C.carte_metrique("Part investie visée", 100 * en_attente["w_execute"], "%", decimales=0)
    st.info(f"**Motif :** {en_attente['motif']}")
    date_cours, cours = cache.dernier_cours_dia()
    o = PT.ordre_propose(en_attente, journal, cfg["capital"], cours)
    if o["sens"] == "rien":
        st.success(f"**Ordre proposé : aucun.** On garde la position actuelle ({100 * o['poids_vise']:.0f} % investi, "
                   f"{C.texte_valeur(o['cash_apres_usd'], '$')} en liquidités sur "
                   f"{C.texte_valeur(o['valeur_portefeuille'], '$')}).")
    else:
        st.success(f"**Ordre proposé : {SENS[o['sens']].lower()} environ {o['parts']:,.2f} parts de {o['ticker']}**, "
                   f"soit {C.texte_valeur(o['montant_usd'], '$')} (de {100 * o['poids_avant']:.0f} % à "
                   f"{100 * o['poids_vise']:.0f} % du portefeuille de {C.texte_valeur(o['valeur_portefeuille'], '$')}). "
                   f"Liquidités après l'ordre : {C.texte_valeur(o['cash_apres_usd'], '$')}.")
    st.caption(f"Estimation au dernier cours connu ({date_cours.date()}, {cours:,.2f} $). L'exécution fictive a lieu "
               "à l'ouverture de la séance, avec 0,05 % de frais et 0,05 % de glissement : les chiffres réels du "
               "journal peuvent légèrement différer. Seul le DIA est négocié ; le SPY n'est qu'une variable explicative.")
    st.caption("Décision enregistrée dans reports/d08/decisions_paper.csv, avant la séance qu'elle commande : "
               "ce fichier ne s'écrit qu'en ajoutant des lignes.")
else:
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
    st.info(f"**Motif :** {d['motif']}")
    st.caption("Aperçu seulement : c'est la dernière décision possible avec les prévisions enregistrées de D03/D05. "
               "Le paper trading réel (D08) calcule chaque nouvelle prévision avec le modèle gelé et l'enregistre "
               "avant la séance : `python -m src.paper_trading jour`.")

# --------------------------------------------------------------------------- journal
st.subheader("Journal des séances")
if journal is None:
    st.caption("Le journal apparaîtra ici dès la première séance suivie (date, signal, ordre, prix, état du "
               "capital, motif), avec un bouton d'export CSV.")
else:
    colonnes = {"date_seance": "Séance", "date_decision": "Décision", "prevision_pct": "Prévision (% par jour)",
                "sens": "Ordre", "quantite_echangee": "Quantité échangée", "prix_execute": "Prix exécuté ($)",
                "frais_usd": "Frais ($)", "cash": "Cash ($)", "valeur": "Valeur ($)", "w": "Part investie",
                "mode": "Mode", "motif": "Motif"}
    C.tableau(journal, {k: v for k, v in colonnes.items() if k in journal.columns}, hauteur=380)
    st.download_button("Télécharger le journal (CSV)", data=journal.to_csv(index=False).encode("utf-8"),
                       file_name="journal_paper_trading.csv", mime="text/csv")
