"""Vue 02 · Model Laboratory : comparatifs D03 et D05, prévisions datées, résidus, ré-entraînement, B09.

Aucun calcul ici : comparatifs, prévisions, ré-entraînement et comparaison aux
rapports viennent de src/laboratoire.py (via ui/cache.py pour les lectures).
"""

import streamlit as st

from src import laboratoire as L
from ui import cache, theme
from ui import composants as C
from ui import graphiques as G

theme.page("02 · Model Laboratory", "🧪",
           sous_titre="Cible : rendement log du DIA de la séance suivante. Paramètres estimés sur l'apprentissage "
                      "(2018-2022), choix sur la validation (2023-2024), test (2025-2026) lu une seule fois.")

t_b09, resume = cache.precision_cout()
C.a_retenir(f"sur le test, aucun des {resume['n_modeles']} modèles ne bat la moyenne historique de façon "
            f"significative ({resume['n_significatifs']} avec un R²_oos positif et un test de Diebold-Mariano "
            f"significatif à 5 %). Le meilleur, {resume['meilleur']}, n'atteint qu'un R²_oos de "
            f"{C.texte_valeur(resume['r2_oos_meilleur_pct'], '%')} (p = "
            f"{C.texte_valeur(resume['dm_pval_meilleur'], decimales=3)}).")

COLONNES_COMPARATIF = {
    "modele": "Modèle", "famille": "Famille", "rmse": "RMSE (% par jour)", "mae": "MAE (% par jour)",
    "dir_acc_pct": "Bon signe (%)", "r2_oos_pct": "R²_oos (%)", "dm_stat": "DM stat", "dm_pvalue": "DM p-value",
    "n": "Séances",
}
DEFAUT = {"D03": "SARIMAX(0,0,3)+SPY(t-1)", "D05": "Forêt(500, prof=8)"}


def vue_livrable(livrable: str) -> None:
    """Comparatif, prévision datée, résidus, hyperparamètres, temps et ré-entraînement d'un livrable."""
    fenetre = st.radio("Fenêtre", ["validation", "test"], horizontal=True, key=f"fenetre_{livrable}",
                       format_func=str.capitalize)
    st.markdown(f"**Comparatif — {fenetre}** (Diebold-Mariano contre la moyenne historique : "
                "stat < 0 = modèle moins bon ; R²_oos > 0 = meilleur que la moyenne historique)")
    C.tableau(cache.comparatif_affichage(livrable, fenetre), COLONNES_COMPARATIF)

    liste = cache.modeles(livrable)
    modele = st.selectbox("Modèle à examiner", liste, key=f"modele_{livrable}",
                          index=liste.index(DEFAUT[livrable]) if DEFAUT[livrable] in liste else 0)
    p = cache.previsions_modele(livrable, modele)
    p = p[p["fenetre"] == fenetre]
    st.plotly_chart(G.prevision_vs_realise(p, modele), width="stretch")
    st.plotly_chart(G.residus(p, modele), width="stretch")

    gauche, droite = st.columns(2)
    with gauche:
        if livrable == "D05":
            st.markdown("**Hyperparamètres retenus (choisis sur la validation)**")
            C.tableau(L.hyperparametres("D05"), {"modele": "Modèle", "hyperparametre": "Hyperparamètre",
                                                 "valeur": "Valeur"})
        else:
            st.markdown("**Spécifications** — ordre ARIMA(p, 0, q) choisi par AIC sur l'apprentissage "
                        "(p, q ≤ 3) ; SARIMA de période 5 ; SARIMAX avec le rendement du SPY de la veille.")
    with droite:
        st.markdown("**Temps de calcul (axe coût de B09)**")
        C.tableau(cache.temps_calcul(livrable), {"modele": "Modèle", "estimation_s": "Estimation (s)",
                                                 "prevision_s": "Prévision (s)", "total_s": "Total (s)"})

    st.markdown("---")
    pytorch = cache.etat_systeme()["pytorch"]
    aide = "Rejoue la chaîne de src/ avec les fenêtres gelées et la graine de frozen.yaml, sans réseau ni " \
           "écriture de rapport, puis compare les métriques aux rapports enregistrés."
    if livrable == "D05" and not pytorch:
        st.caption("PyTorch est absent : le MLP ne sera pas ré-entraîné (les autres modèles le seront).")
    if st.button(f"Relancer l'entraînement {livrable}", key=f"relancer_{livrable}", help=aide):
        barre = st.progress(0.0, text="Démarrage…")
        progression = lambda f, texte: barre.progress(min(max(f, 0.0), 1.0), text=texte)  # noqa: E731
        if livrable == "D03":
            res = L.executer_d03(progression=progression)
        else:
            res = L.executer_d05(avec_mlp=pytorch, progression=progression)
        st.markdown(f"Durée : **{C.texte_valeur(res['duree_s'], 's', decimales=1)}**")
        for fen in ("validation", "test"):
            enregistre = L.comparatif(livrable, fen)
            if livrable == "D05" and not pytorch:
                enregistre = enregistre[~enregistre["modele"].str.startswith("MLP")]
            comp = L.comparer_aux_rapports(res["comparatifs"][fen], enregistre)
            if comp["identique"].all():
                st.success(f"{fen.capitalize()} : chiffres identiques aux rapports enregistrés pour les "
                           f"{len(comp)} modèles.")
            else:
                st.error(f"{fen.capitalize()} : écart avec les rapports enregistrés.")
            C.tableau(comp, {"modele": "Modèle", "ecart_max": "Écart maximal", "identique": "Identique"})


onglets = st.tabs(["Économétrie (D03)", "Machine Learning et Deep Learning (D05)", "Expérience B09"])
with onglets[0]:
    vue_livrable("D03")
with onglets[1]:
    vue_livrable("D05")
with onglets[2]:
    st.markdown("Le gain de précision se paie-t-il en temps de calcul ? Un point par modèle, sur le test "
                "(RMSE : plus bas = meilleur ; coût : estimation + prévision).")
    reference = t_b09.loc[t_b09["modele"] == L.BASELINE, "rmse"].iloc[0]
    st.plotly_chart(G.precision_contre_cout(t_b09, reference), width="stretch")
    C.tableau(t_b09, {"modele": "Modèle", "livrable": "Livrable", "famille": "Famille",
                      "rmse": "RMSE test (% par jour)", "r2_oos_pct": "R²_oos (%)", "dm_pvalue": "DM p-value",
                      "total_s": "Coût de calcul (s)"})
    st.caption("Le troisième axe de B09, le turnover et les frais qu'il coûte, est mesuré dans la vue Backtesting.")
