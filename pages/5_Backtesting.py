"""Vue 05 · Backtesting : courbe de capital, drawdown, statistiques nettes, journal, expérience B09.

Aucun calcul ici : le backtest vient de backtest.executer_backtest (mêmes
fonctions que le notebook D06, paramètres gelés), via ui/cache.py.
"""

import streamlit as st

from src import backtest as B
from src import strategy as S
from ui import cache, theme
from ui import composants as C
from ui import graphiques as G

theme.page("05 · Backtesting", "🔁",
           sous_titre="Ordres simulés : décision à la clôture t, exécution à l'ouverture t+1, frais 0,05 % + "
                      "glissement 0,05 % par côté, capital fictif de 100 000 $ au départ de chaque fenêtre.")

params = cache.parametres_strategie()
retenue = params["source_retenue"]
sources = list(params["parametres"])
cfg = S.strategy_config()

onglets = st.tabs(["Backtest", "Expérience B09"])

# --------------------------------------------------------------------------- backtest
with onglets[0]:
    c1, c2, c3, c4 = st.columns([2, 1.4, 1.2, 1.2])
    with c1:
        source = st.selectbox("Source de prévision", sources, index=sources.index(retenue),
                              format_func=lambda s: f"{s} (retenue)" if s == retenue else s)
    with c2:
        fenetre = st.radio("Fenêtre", ["test", "validation"], horizontal=True, format_func=str.capitalize)
    with c3:
        couts_x = st.radio("Coûts", [1, cfg["multiplicateur_couts_sensibilite"]], horizontal=True,
                           format_func=lambda m: f"×{m}")
    with c4:
        st.write("")
        if st.button("Lancer le backtest", type="primary"):
            st.session_state["backtest_demande"] = (source, fenetre, couts_x)

    demande = st.session_state.get("backtest_demande")
    if demande is None:
        st.info("Choisir une source, une fenêtre et un niveau de coûts, puis « Lancer le backtest ». "
                "Les paramètres de chaque source sont ceux gelés sur la validation (models/strategy_params.json).")
    else:
        source, fenetre, couts_x = demande
        res = cache.backtest(source, fenetre, couts_x)
        strat_res, refs = res["strategie"], res["references"]
        st.markdown(f"**{source}** — fenêtre **{fenetre}** ({res['debut'].date()} → {res['fin'].date()}), "
                    f"coûts **×{couts_x}** ({C.texte_valeur(couts_x * (cfg['frais_pct'] + cfg['glissement_pct']), '%')}"
                    " par côté).")
        st.plotly_chart(G.courbes_capital({source: strat_res["courbe"],
                                           B.NOM_BUY_AND_HOLD: refs[B.NOM_BUY_AND_HOLD]["courbe"],
                                           B.NOM_CASH: refs[B.NOM_CASH]["courbe"]},
                                          f"Courbe de capital — {fenetre}, coûts ×{couts_x}"), width="stretch")
        st.plotly_chart(G.drawdowns(res["drawdowns"], f"Drawdown — {fenetre}"), width="stretch")

        m, mb = strat_res["metriques"], refs[B.NOM_BUY_AND_HOLD]["metriques"]
        k = st.columns(4)
        with k[0]:
            C.carte_metrique("Rendement annualisé net", m["rendement_annuel_pct"], "%",
                             aide=f"Buy-and-hold : {C.texte_valeur(mb['rendement_annuel_pct'], '%')}.")
        with k[1]:
            C.carte_metrique("Sharpe net", m["sharpe"], decimales=3,
                             aide=f"Taux sans risque : {C.texte_valeur(100 * cfg['taux_sans_risque_annuel'], '%')} "
                                  f"par an (cash non rémunéré). Buy-and-hold : {C.texte_valeur(mb['sharpe'], decimales=3)}.")
        with k[2]:
            C.carte_metrique("Drawdown maximal", m["drawdown_max_pct"], "%",
                             aide=f"Buy-and-hold : {C.texte_valeur(mb['drawdown_max_pct'], '%')}.")
        with k[3]:
            C.carte_metrique("Frais + glissement", m["couts_usd"], "$",
                             aide=f"{m['n_transactions']} trades, turnover {C.texte_valeur(m['turnover'], decimales=2)}.")
        st.markdown(f"**Statistiques nettes** — taux sans risque du Sharpe : "
                    f"{C.texte_valeur(100 * cfg['taux_sans_risque_annuel'], '%')} par an")
        C.tableau(res["tableau"], {
            "strategie": "Stratégie", "rendement_annuel_pct": "Rendement annuel (%)",
            "volatilite_annuelle_pct": "Volatilité annuelle (%)", "sharpe": "Sharpe", "drawdown_max_pct": "Drawdown max (%)",
            "turnover": "Turnover", "couts_usd": "Frais + glissement ($)", "n_transactions": "Trades",
            "pire_seance_pct": "Pire séance (%)", "var95_pct": "VaR 95 % hist. (%)", "es95_pct": "ES 95 % hist. (%)",
            "temps_investi_pct": "Temps investi (%)"})

        st.markdown("**Journal des trades**")
        journal = strat_res["journal"]
        sens = st.multiselect("Sens", ["achat", "vente"], default=["achat", "vente"])
        vue = journal[journal["sens"].isin(sens)]
        C.tableau(vue, {"date_decision": "Décision (clôture)", "date_execution": "Exécution (ouverture)", "sens": "Sens",
                        "quantite": "Quantité", "prix_ouverture": "Ouverture ($)", "prix_execute": "Prix exécuté ($)",
                        "frais_usd": "Frais ($)", "glissement_usd": "Glissement ($)", "w_avant": "Poids avant",
                        "w_apres": "Poids après", "motif": "Motif"}, hauteur=360)
        st.download_button("Télécharger le journal (CSV)", data=journal.to_csv(index=False).encode("utf-8"),
                           file_name=f"journal_trades_{source}_{fenetre}_couts_x{couts_x}.csv", mime="text/csv")

# --------------------------------------------------------------------------- B09
with onglets[1]:
    st.markdown("Une ligne par source, sur le **test** et aux coûts de référence : la précision gagnée "
                "vaut-elle le calcul et la rotation qu'elle coûte ? (reports/d06/efficience_b09.csv)")
    eff = cache.csv_rapport("d06/efficience_b09.csv")
    rb = B.resume_b09(eff, cache.csv_rapport("d06/resultats_nets.csv"))
    C.a_retenir(f"une fois les coûts payés, aucune des {rb['n_sources']} sources n'atteint le buy-and-hold (Sharpe "
                f"{C.texte_valeur(rb['sharpe_buy_and_hold'], decimales=3)}) ; la meilleure est {rb['meilleure']} "
                f"({C.texte_valeur(rb['sharpe_meilleure'], decimales=3)}). La plus forte rotation ({rb['plus_forte_rotation']}, "
                f"turnover {C.texte_valeur(rb['turnover_max'], decimales=2)}, "
                f"{C.texte_valeur(rb['couts_max_usd'], '$')} de frais) finit à "
                f"{C.texte_valeur(rb['sharpe_rotation_max'], decimales=3)}, alors que le meilleur gain de précision ne "
                f"dépasse pas {C.texte_valeur(rb['r2_oos_max_pct'], '%')} de R²_oos ({rb['source_r2_max']}).")
    st.plotly_chart(G.sharpe_contre_turnover(eff, rb["sharpe_buy_and_hold"], retenue), width="stretch")
    C.tableau(B.efficience_affichage(eff),
              {"source": "Source", "sharpe": "Sharpe net", "rendement_annuel_pct": "Rendement annuel (%)",
               "turnover": "Turnover", "couts_usd": "Frais + glissement ($)", "n_transactions": "Trades",
               "temps_calcul_s": "Temps de calcul (s)", "rmse": "RMSE test (% par jour)", "r2_oos_pct": "R²_oos (%)"})
