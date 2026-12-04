"""Composants d'affichage réutilisables : cartes, tableaux formatés, encadrés.

Aucun calcul : les nombres arrivent déjà calculés par src/ et sont seulement
mis en forme par src/affichage.py (virgule décimale, pas d'écriture
scientifique, p-values « < 0,001 »).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.affichage import formater_nombre, formater_tableau


def _nom_unite(unite: str) -> str:
    """Nom de colonne fictif qui donne à ``formater_nombre`` le bon nombre de décimales."""
    if "%" in unite:
        return "_pct"
    if "$" in unite or "USD" in unite.upper():
        return "usd"
    return ""


def texte_valeur(valeur, unite: str = "", decimales: int | None = None) -> str:
    """Valeur lisible suivie de son unité (« 1 495 $ », « 0,72 % par jour »)."""
    if isinstance(valeur, str):
        texte = valeur
    elif decimales is not None:            # décimales imposées : priment sur la règle de l'unité
        texte = formater_nombre(valeur, decimales=decimales)
    else:
        texte = formater_nombre(valeur, _nom_unite(unite))
    return f"{texte} {unite}".strip()


def carte_metrique(titre: str, valeur, unite: str = "", aide: str | None = None,
                   decimales: int | None = None) -> None:
    """Carte métrique : titre, valeur formatée avec son unité, infobulle d'aide."""
    st.metric(titre, texte_valeur(valeur, unite, decimales), help=aide, border=True)


def tableau(df: pd.DataFrame, colonnes: dict | None = None, hauteur: int | None = None) -> None:
    """Tableau formaté (nombres lisibles), index masqué.

    ``colonnes`` : {nom d'origine: libellé affiché} — sélectionne et renomme.
    Le formatage se fait sur les noms d'origine (ils portent l'unité : _pct, _usd…).
    """
    if colonnes:
        df = df[list(colonnes)]
    vue = formater_tableau(df)
    if colonnes:
        vue = vue.rename(columns=colonnes)
    kwargs = {"height": hauteur} if hauteur else {}
    st.dataframe(vue, hide_index=True, width="stretch", **kwargs)


def a_retenir(texte: str) -> None:
    """Encadré « À retenir » (chiffres lus dans les sorties de src/)."""
    st.info(f"**À retenir :** {texte}", icon="💡")


def etape_parcours(n: int, texte: str, page: str, icone: str = "➡️") -> None:
    """Étape cliquable du parcours (lien vers la vue)."""
    st.page_link(page, label=f"{n}. {texte}", icon=icone)
