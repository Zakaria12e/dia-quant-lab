"""Mise en page commune : configuration de la page, barre latérale, bandeau DEMO.

Chaque page commence par ``page(titre, icone)``, qui appelle dans l'ordre
``configurer_page`` (toujours le premier appel streamlit), ``barre_laterale``
et ``bandeau_demo``.

Mode démonstration
------------------
- ``DEMO_MODE=1`` dans l'environnement : mode forcé, interrupteur grisé.
- Sinon, l'interrupteur de la barre latérale décide (démonstration par défaut).
- En démonstration, aucune action réseau n'est proposée : l'application ne lit
  que le snapshot daté de data/ et les modèles gelés de models/. La variable
  d'environnement n'est jamais modifiée par l'interface (elle est commune à
  tout le processus).
"""

from __future__ import annotations

import os

import streamlit as st

from . import cache

PAGES = [
    ("app.py", "Accueil", "🏠"),
    ("pages/1_Market_Data.py", "01 · Market Data", "📈"),
    ("pages/2_Model_Laboratory.py", "02 · Model Laboratory", "🧪"),
    ("pages/3_Risk_Management.py", "03 · Risk Management", "🛡️"),
    ("pages/4_Trading_Strategy.py", "04 · Trading Strategy", "🎯"),
    ("pages/5_Backtesting.py", "05 · Backtesting", "🔁"),
    ("pages/6_Paper_Trading.py", "06 · Paper Trading", "📝"),
]

_CLE_MODE = "demo"
_CLE_INTERRUPTEUR = "_interrupteur_demo"


def configurer_page(titre: str, icone: str = "📊") -> None:
    """Configuration de la page (mise en page large). Premier appel streamlit de chaque page."""
    st.set_page_config(page_title=f"{titre} · Quant Lab B09", page_icon=icone, layout="wide")


def demo_forcee() -> bool:
    """Vrai si ``DEMO_MODE=1`` est positionné dans l'environnement."""
    return os.environ.get("DEMO_MODE", "0") == "1"


def mode_demo() -> bool:
    """Mode démonstration actif (variable d'environnement ou interrupteur ; activé par défaut)."""
    return demo_forcee() or bool(st.session_state.get(_CLE_MODE, True))


def _basculer() -> None:
    st.session_state[_CLE_MODE] = st.session_state[_CLE_INTERRUPTEUR]


def barre_laterale() -> None:
    """Barre latérale commune : projet, snapshot, mode, interrupteur DEMO, parcours."""
    etat = cache.etat_systeme()
    with st.sidebar:
        st.markdown("### Quant Lab B09")
        st.caption("Variante B09 · DIA — efficience prédictive et opérationnelle")
        st.markdown(f"**Snapshot :** {etat['date_snapshot'].isoformat()}  \n"
                    f"Dernière séance : {etat['derniere_seance'].isoformat()}")
        st.toggle("Mode démonstration", value=mode_demo(), key=_CLE_INTERRUPTEUR,
                  on_change=_basculer, disabled=demo_forcee(),
                  help="Aucune requête réseau : lecture du snapshot daté et des modèles gelés uniquement."
                       + (" Forcé par DEMO_MODE=1." if demo_forcee() else ""))
        st.caption("Mode actuel : **démonstration** (hors ligne)" if mode_demo()
                   else "Mode actuel : **réseau** (téléchargement permis sur Market Data)")
        st.divider()
        st.markdown("**Parcours**")
        for chemin, libelle, icone in PAGES:
            st.page_link(chemin, label=libelle, icon=icone)
        st.divider()
        st.caption("Argent fictif : 100 000 $ virtuels, aucun compte réel.")


def bandeau_demo() -> None:
    """Bandeau en haut de page : mode démonstration (date du snapshot) ou mode réseau."""
    etat = cache.etat_systeme()
    if mode_demo():
        st.info(f"Mode démonstration — données gelées du {etat['date_snapshot'].isoformat()} "
                f"(dernière séance : {etat['derniere_seance'].isoformat()})", icon="🧊")
    else:
        st.warning("Mode réseau — un nouveau snapshot peut être téléchargé depuis Market Data, après "
                   "confirmation. Les modèles gelés ne sont jamais ré-entraînés automatiquement.", icon="🌐")


def page(titre: str, icone: str = "📊", sous_titre: str | None = None) -> None:
    """En-tête standard d'une page : configuration, barre latérale, bandeau, titre."""
    configurer_page(titre, icone)
    barre_laterale()
    bandeau_demo()
    st.title(f"{icone} {titre}")
    if sous_titre:
        st.caption(sous_titre)
