"""Vue 01 · Market Data : sélection et période, graphiques, qualité, provenance, mise à jour contrôlée.

Aucun calcul ici : séries, audit, jours extrêmes et téléchargement viennent de
src/ (marche.py, quality.py, data.py), via le cache de ui/cache.py.
"""

import streamlit as st

from src import marche as M
from ui import cache, theme
from ui import composants as C
from ui import graphiques as G

theme.page("01 · Market Data", "📈",
           sous_titre="DIA (actif étudié) et SPY (référence du marché) — prix ajustés des dividendes et splits, "
                      "snapshot daté lu sur disque.")

ohlcv = cache.ohlcv()
etat = cache.etat_systeme()
fenetres = M.fenetres()

# --------------------------------------------------------------------------- sélection
c1, c2, c3 = st.columns([1.2, 1.6, 2.2])
with c1:
    choix = st.radio("Actif", ["DIA", "SPY", "DIA et SPY"], horizontal=True)
    tickers = ["DIA", "SPY"] if choix == "DIA et SPY" else [choix]
with c2:
    mode = st.radio("Affichage", list(M.MODES), format_func=M.MODES.get, horizontal=True)
with c3:
    debut, fin = st.slider("Période", min_value=etat["premiere_seance"], max_value=etat["derniere_seance"],
                           value=(etat["premiere_seance"], etat["derniere_seance"]), format="YYYY-MM-DD")

onglets = st.tabs(["Graphiques", "Qualité", "Provenance", "Mise à jour"])

# --------------------------------------------------------------------------- graphiques
with onglets[0]:
    serie = M.serie_affichage(ohlcv, tickers, debut, fin, mode)
    titres = {"prix": "Prix de clôture ajustés", "base100": f"Base 100 au {serie.index.min().date()}",
              "rendements": "Rendements journaliers (log)"}
    if mode == "prix" and len(tickers) == 1 and st.toggle("Chandeliers (ouverture, haut, bas, clôture)"):
        st.plotly_chart(G.chandeliers(M.ohlcv_ticker(ohlcv, tickers[0], debut, fin), tickers[0], fenetres),
                        width="stretch")
    else:
        st.plotly_chart(G.lignes(serie, titres[mode], M.MODES[mode], fenetres,
                                 format_y=".3f" if mode == "rendements" else ",.2f"), width="stretch")
    st.plotly_chart(G.volume({t: M.ohlcv_ticker(ohlcv, t, debut, fin)["volume"] for t in tickers}),
                    width="stretch")
    if mode != "rendements":
        r = M.serie_affichage(ohlcv, tickers, debut, fin, "rendements")
        st.plotly_chart(G.lignes(r, "Rendements journaliers (log)", M.MODES["rendements"], fenetres,
                                 format_y=".3f", hauteur=320), width="stretch")
    st.caption(f"{C.texte_valeur(len(serie))} séances affichées, du {serie.index.min().date()} au "
               f"{serie.index.max().date()}. En fond : fenêtres gelées d'apprentissage, de validation et de test.")

# --------------------------------------------------------------------------- qualité
with onglets[1]:
    rapport = cache.audit_qualite()
    n_anomalies = int((rapport["nb_anomalies"] > 0).sum())
    k1, k2, k3 = st.columns(3)
    with k1:
        C.carte_metrique("Contrôles effectués", len(rapport), aide="src/quality.py : audit(), comme le notebook D02.")
    with k2:
        C.carte_metrique("Contrôles avec anomalies", n_anomalies)
    with k3:
        C.carte_metrique("Séances communes DIA et SPY", etat["seances"])
    seulement = st.toggle("Afficher seulement les contrôles avec anomalies", value=True)
    vue = rapport[rapport["nb_anomalies"] > 0] if seulement else rapport
    C.tableau(vue, {"contrôle": "Contrôle", "ticker": "Ticker", "nb_anomalies": "Anomalies", "détail": "Détail"})
    st.markdown("**Jours extrêmes** — |rendement| supérieur à 5 écarts-types : à expliquer, jamais supprimés.")
    C.tableau(cache.jours_extremes(), {"ticker": "Ticker", "date": "Séance", "rendement_pct": "Rendement (%)",
                                       "seuil_pct": "Seuil 5 σ (%)"})
    rq = M.resume_qualite(rapport, cache.jours_extremes())
    C.a_retenir(f"{rq['n_avec_anomalies']} contrôle(s) sur {rq['n_controles']} signalent des anomalies — "
                + " ; ".join(rq["anomalies"]) + f". Les {rq['n_jours_extremes']} séances extrêmes tombent en "
                + ", ".join(rq["mois_extremes"]) + " : ce sont des chocs de marché réels, conservés tels quels.")

# --------------------------------------------------------------------------- provenance
with onglets[2]:
    C.tableau(cache.provenance(), {"champ": "Champ", "valeur": "Valeur"})
    st.markdown(f"**Snapshot utilisé :** `data/{etat['snapshot']}`  \n"
                f"**Séances :** {etat['premiere_seance']} → {etat['derniere_seance']}")
    st.markdown("**Snapshots présents dans `data/`** (le plus récent est utilisé ; aucun n'est jamais écrasé)")
    C.tableau(M.snapshots_disponibles(), {"fichier": "Fichier", "taille_mo": "Taille (Mo)"})

# --------------------------------------------------------------------------- mise à jour contrôlée
with onglets[3]:
    st.markdown("Télécharge depuis Yahoo Finance un **nouveau snapshot daté** "
                "(`data/dia_spy_AAAA-MM-JJ.parquet`), puis l'audite aussitôt.")
    st.warning("Les modèles gelés de `models/` ne sont **pas** ré-entraînés automatiquement : un nouveau "
               "snapshot sert au suivi (paper trading), pas à refaire la sélection.", icon="⚠️")
    if theme.mode_demo():
        st.button("Télécharger un nouveau snapshot", disabled=True, key="telecharger_demo")
        st.caption("Désactivé en mode démonstration : aucune requête réseau. "
                   "Désactiver le mode dans la barre latérale (si DEMO_MODE n'est pas positionné).")
    else:
        confirme = st.checkbox("Je confirme le téléchargement (connexion réseau requise, quelques secondes).")
        if st.button("Télécharger un nouveau snapshot", type="primary", disabled=not confirme):
            try:
                with st.spinner("Téléchargement et audit du nouveau snapshot…"):
                    res = M.mettre_a_jour_snapshot()
            except FileExistsError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Téléchargement impossible : {exc}")
            else:
                st.success(f"Nouveau snapshot écrit : `{res['chemin'].name}` — {C.texte_valeur(res['lignes'])} "
                           f"lignes, du {res['premiere_seance']} au {res['derniere_seance']}. "
                           f"Audit immédiat : {res['anomalies']} contrôle(s) avec anomalies.")
                C.tableau(res["audit"][res["audit"]["nb_anomalies"] > 0],
                          {"contrôle": "Contrôle", "ticker": "Ticker", "nb_anomalies": "Anomalies",
                           "détail": "Détail"})
