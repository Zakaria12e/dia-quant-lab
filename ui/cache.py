"""Chargements mis en cache autour de src/ (aucun calcul ici).

Chaque chargement est indexé par la SIGNATURE (chemin, date de modification)
des fichiers qu'il lit : snapshot de data/, modèles gelés de models/, CSV de
reports/. Un nouveau snapshot ou un notebook ré-exécuté invalide donc le cache
sans redémarrer l'application.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src import data as D
from src import ml_pipeline as P
from src import risk as R
from src import strategy as S
from src import synthese as SY

RACINE = Path(__file__).resolve().parent.parent


def _signature(*chemins: str | Path) -> tuple:
    """(chemin, date de modification) de chaque fichier ; 0 s'il est absent."""
    out = []
    for c in chemins:
        p = Path(c)
        p = p if p.is_absolute() else RACINE / p
        out.append((str(p), p.stat().st_mtime if p.exists() else 0.0))
    return tuple(out)


def signature_snapshot() -> tuple:
    return _signature(D.latest_snapshot())


def signature_modeles() -> tuple:
    return _signature(*sorted((RACINE / "models").glob("*")))


# --------------------------------------------------------------------------- données

@st.cache_data(show_spinner="Lecture du snapshot…")
def _ohlcv(sig: tuple) -> pd.DataFrame:
    return D.load_ohlcv(sig[0][0])


def ohlcv() -> pd.DataFrame:
    """Snapshot OHLCV en format long (``data.load_ohlcv``)."""
    return _ohlcv(signature_snapshot())


@st.cache_data(show_spinner="Lecture du snapshot…")
def _closes(sig: tuple) -> pd.DataFrame:
    return D.load_closes(sig[0][0])


def closes() -> pd.DataFrame:
    """Clôtures ajustées DIA et SPY, séances communes (``data.load_closes``)."""
    return _closes(signature_snapshot())


@st.cache_data(show_spinner="Prix de l'actif…")
def _ohlc_actif(sig: tuple) -> pd.DataFrame:
    return S.charger_ohlc(sig[0][0])


def ohlc_actif() -> pd.DataFrame:
    """OHLCV du DIA indexé par séance (``strategy.charger_ohlc``)."""
    return _ohlc_actif(signature_snapshot())


# --------------------------------------------------------------------------- risque

@st.cache_data(show_spinner="Risque prévu (modèle gelé D04)…")
def _risque_serie(sig_snap: tuple, sig_modele: tuple) -> pd.DataFrame:
    return R.risk_series(R.rendements_pct(D.load_closes(sig_snap[0][0])), sig_modele[0][0])


def risque_serie() -> pd.DataFrame:
    """``risk.risk_series`` sur tout le snapshot, avec models/risk_params.json."""
    return _risque_serie(signature_snapshot(), _signature("models/risk_params.json"))


@st.cache_data(show_spinner=False)
def _modele_risque(sig: tuple) -> dict:
    return R.load_risk_model(sig[0][0])


def modele_risque() -> dict:
    """Modèle de risque gelé (``risk.load_risk_model``)."""
    return _modele_risque(_signature("models/risk_params.json"))


# --------------------------------------------------------------------------- stratégie

@st.cache_data(show_spinner="Prévisions datées (D03, D05)…")
def _signaux(sig: tuple) -> pd.DataFrame:
    return S.charger_signaux()


def signaux() -> pd.DataFrame:
    """Prévisions de chaque source en % par jour (``strategy.charger_signaux``)."""
    return _signaux(_signature("reports/d03/previsions_datees.csv",
                               "reports/d05/previsions_datees_validation.csv",
                               "reports/d05/previsions_datees_test.csv"))


@st.cache_data(show_spinner=False)
def _parametres_strategie(sig: tuple) -> dict:
    import json
    with open(sig[0][0], encoding="utf-8") as fh:
        return json.load(fh)


def parametres_strategie() -> dict:
    """Contenu de models/strategy_params.json (source retenue, paramètres gelés)."""
    return _parametres_strategie(_signature(S.PARAMS_PATH))


@st.cache_resource(show_spinner="Chargement du modèle de prévision gelé…")
def _modele_prevision(sig: tuple) -> dict:
    return P.charger_modele(sig[0][0])


def modele_prevision() -> dict:
    """Modèle de prévision gelé de la source retenue (``ml_pipeline.charger_modele``)."""
    return _modele_prevision(_signature(SY.fichier_modele_prevision()))


# --------------------------------------------------------------------------- rapports

@st.cache_data(show_spinner=False)
def _csv(sig: tuple) -> pd.DataFrame:
    return pd.read_csv(sig[0][0])


def csv_rapport(chemin_relatif: str) -> pd.DataFrame:
    """Un CSV de reports/ (ex. ``"d06/resultats_nets.csv"``), tel quel."""
    return _csv(_signature(Path("reports") / chemin_relatif))


# --------------------------------------------------------------------------- synthèse

@st.cache_data(show_spinner="État du système…")
def _etat_systeme(sig_snap: tuple, sig_modeles: tuple) -> dict:
    return SY.etat_systeme()


def etat_systeme() -> dict:
    """``synthese.etat_systeme`` (snapshot, séances, modèles gelés, PyTorch)."""
    return _etat_systeme(signature_snapshot(), signature_modeles())


@st.cache_data(show_spinner="Synthèse des résultats…")
def _cartes_accueil(sig_snap: tuple, sig_modeles: tuple, sig_rapports: tuple) -> dict:
    return SY.cartes_accueil()


def cartes_accueil() -> dict:
    """``synthese.cartes_accueil`` (modèle D05, risque de demain, Sharpe test, tests)."""
    rapports = _signature("reports/d05/comparatif_validation.csv", "reports/d05/comparatif_test.csv",
                          "reports/d06/resultats_nets.csv", *sorted((RACINE / "tests").glob("test_*.py")))
    return _cartes_accueil(signature_snapshot(), signature_modeles(), rapports)


# --------------------------------------------------------------------------- Market Data

@st.cache_data(show_spinner="Audit qualité du snapshot…")
def _audit(sig: tuple) -> pd.DataFrame:
    from src.quality import audit
    return audit(D.load_ohlcv(sig[0][0]))


def audit_qualite() -> pd.DataFrame:
    """``quality.audit`` sur le snapshot courant (même fonction que le notebook D02)."""
    return _audit(signature_snapshot())


@st.cache_data(show_spinner=False)
def _jours_extremes(sig: tuple) -> pd.DataFrame:
    from src import marche as M
    return M.jours_extremes(D.load_ohlcv(sig[0][0]))


def jours_extremes() -> pd.DataFrame:
    """``marche.jours_extremes`` (|r| > 5 σ, même règle que l'audit)."""
    return _jours_extremes(signature_snapshot())


@st.cache_data(show_spinner=False)
def _provenance(sig: tuple) -> pd.DataFrame:
    from src import marche as M
    return M.provenance(sig[0][0])


def provenance() -> pd.DataFrame:
    """Tableau « Provenance » de data/README.md."""
    return _provenance(_signature("data/README.md"))


# --------------------------------------------------------------------------- Model Laboratory

def _signature_rapports(livrable: str) -> tuple:
    return _signature(*sorted((RACINE / "reports" / livrable.lower()).glob("*.csv")))


@st.cache_data(show_spinner=False)
def _comparatif_affichage(livrable: str, fenetre: str, sig: tuple) -> pd.DataFrame:
    from src import laboratoire as L
    return L.comparatif_affichage(livrable, fenetre)


def comparatif_affichage(livrable: str, fenetre: str) -> pd.DataFrame:
    """``laboratoire.comparatif_affichage`` (comparatif enregistré, unités d'affichage)."""
    return _comparatif_affichage(livrable, fenetre, _signature_rapports(livrable))


@st.cache_data(show_spinner=False)
def _modeles(livrable: str, sig: tuple) -> list:
    from src import laboratoire as L
    return L.modeles(livrable)


def modeles(livrable: str) -> list:
    return _modeles(livrable, _signature_rapports(livrable))


@st.cache_data(show_spinner=False)
def _previsions_modele(livrable: str, modele: str, sig: tuple, sig_snap: tuple) -> pd.DataFrame:
    from src import laboratoire as L
    return L.previsions_modele(livrable, modele, D.load_closes(sig_snap[0][0]).index)


def previsions_modele(livrable: str, modele: str) -> pd.DataFrame:
    """``laboratoire.previsions_modele`` (prévision datée, réalisé, résidu)."""
    return _previsions_modele(livrable, modele, _signature_rapports(livrable), signature_snapshot())


@st.cache_data(show_spinner=False)
def _temps_calcul(livrable: str, sig: tuple) -> pd.DataFrame:
    from src import laboratoire as L
    return L.temps_calcul(livrable)


def temps_calcul(livrable: str) -> pd.DataFrame:
    return _temps_calcul(livrable, _signature_rapports(livrable))


@st.cache_data(show_spinner=False)
def _precision_cout(sig: tuple) -> tuple:
    from src import laboratoire as L
    return L.precision_cout(), L.resume_test()


def precision_cout() -> tuple:
    """(``laboratoire.precision_cout()``, ``laboratoire.resume_test()``)."""
    return _precision_cout(_signature_rapports("D03") + _signature_rapports("D05"))


# --------------------------------------------------------------------------- Risk Management

@st.cache_data(show_spinner=False)
def _rendements(sig: tuple) -> pd.Series:
    return R.rendements_pct(D.load_closes(sig[0][0]))


def rendements() -> pd.Series:
    """Rendements du DIA en % par jour (``risk.rendements_pct``)."""
    return _rendements(signature_snapshot())


@st.cache_data(show_spinner="Risque de la prochaine séance…")
def _risque_demain(sig_snap: tuple, sig_modele: tuple) -> dict:
    return R.risk_today(R.rendements_pct(D.load_closes(sig_snap[0][0])), sig_modele[0][0])


def risque_demain() -> dict:
    """``risk.risk_today`` : risque de la séance qui suit la dernière clôture (comme le notebook D04)."""
    return _risque_demain(signature_snapshot(), _signature("models/risk_params.json"))


@st.cache_data(show_spinner=False)
def _serie_risque(sig_snap: tuple, sig_modele: tuple, debut, fin) -> pd.DataFrame:
    from src import controle_risque as CR
    return CR.serie_risque_affichage(_rendements(sig_snap), _risque_serie(sig_snap, sig_modele), debut, fin)


def serie_risque(debut=None, fin=None) -> pd.DataFrame:
    """``controle_risque.serie_risque_affichage`` sur la période demandée."""
    return _serie_risque(signature_snapshot(), _signature("models/risk_params.json"), debut, fin)


# --------------------------------------------------------------------------- Trading Strategy

def _signature_strategie() -> tuple:
    return (signature_snapshot() + _signature("models/risk_params.json", S.PARAMS_PATH,
                                              "reports/d03/previsions_datees.csv",
                                              "reports/d05/previsions_datees_validation.csv",
                                              "reports/d05/previsions_datees_test.csv"))


@st.cache_data(show_spinner="Décisions du jour…")
def _decisions_du_jour(sig: tuple) -> pd.DataFrame:
    p = parametres_strategie()
    return S.decisions_du_jour(p["parametres"], p["source_retenue"], signaux(), ohlc_actif(), risque_serie())


def decisions_du_jour() -> pd.DataFrame:
    """``strategy.decisions_du_jour`` pour toutes les sources (paramètres gelés de chacune)."""
    return _decisions_du_jour(_signature_strategie())


@st.cache_data(show_spinner=False)
def _decision(source: str, sig: tuple) -> dict:
    p = parametres_strategie()
    return S.decision_today(source, p["parametres"][source], signaux(), ohlc_actif(), risque_serie())


def decision(source: str | None = None) -> dict:
    """``strategy.decision_today`` d'une source (défaut : la source retenue)."""
    return _decision(source or parametres_strategie()["source_retenue"], _signature_strategie())


@st.cache_data(show_spinner=False)
def _historique(source: str, n: int, sig: tuple) -> pd.DataFrame:
    p = parametres_strategie()
    return S.historique_decisions(source, p["parametres"][source], signaux(), ohlc_actif(), risque_serie(), n)


def historique(source: str, n: int = 20) -> pd.DataFrame:
    """``strategy.historique_decisions`` : les n dernières décisions d'une source."""
    return _historique(source, n, _signature_strategie())


@st.cache_data(show_spinner=False)
def _courbes_d06(sig: tuple) -> pd.DataFrame:
    return pd.read_csv(sig[0][0], parse_dates=["date"])


def courbes_d06() -> pd.DataFrame:
    """reports/d06/courbe_capital.csv (courbes de capital du backtest D06)."""
    return _courbes_d06(_signature("reports/d06/courbe_capital.csv"))


# --------------------------------------------------------------------------- Backtesting

@st.cache_data(show_spinner="Backtest en cours (paramètres gelés)…")
def _backtest(source: str, fenetre: str, couts_x: float, sig: tuple) -> dict:
    from src import backtest as B
    p = parametres_strategie()
    return B.executer_backtest(source, p["parametres"][source], fenetre, couts_x,
                               signaux(), ohlc_actif(), risque_serie())


def backtest(source: str, fenetre: str, couts_x: float) -> dict:
    """``backtest.executer_backtest`` (stratégie, buy-and-hold, cash), mis en cache."""
    return _backtest(source, fenetre, couts_x, _signature_strategie())


# --------------------------------------------------------------------------- Paper Trading

@st.cache_data(show_spinner=False)
def _journal_paper(sig: tuple):
    from src import paper_trading as PT
    return PT.charger_journal(sig[0][0])


def journal_paper():
    """Journal de paper trading de D08 (reports/d08/), ou None s'il n'existe pas encore."""
    from src import paper_trading as PT
    return _journal_paper(_signature(PT.JOURNAL))


@st.cache_data(show_spinner=False)
def _registre_paper(sig: tuple):
    from src import paper_trading as PT
    return PT.lire_registre(sig[0][0])


def registre_paper():
    """Registre des décisions de paper trading (reports/d08/), vide s'il n'existe pas encore."""
    from src import paper_trading as PT
    return _registre_paper(_signature(PT.REGISTRE))


@st.cache_data(show_spinner=False)
def _dernier_cours_dia(sig: tuple):
    from src import paper_trading as PT
    barres = PT.charger_barres()
    dia = barres[barres["ticker"] == "DIA"].sort_values("date")
    return pd.Timestamp(dia["date"].iloc[-1]), float(dia["close"].iloc[-1])


def dernier_cours_dia():
    """(date, cours de clôture ajusté) de la dernière séance connue du DIA, snapshot et paper trading compris."""
    from src import data as data_mod
    from src import paper_trading as PT
    return _dernier_cours_dia(_signature(data_mod.latest_snapshot(), PT.BARRES))
