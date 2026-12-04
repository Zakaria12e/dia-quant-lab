"""Tests de src/synthese.py : les chiffres de l'accueil de l'application sont
ceux des livrables (CSV de reports/, modèles gelés, fonctions de src/)."""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import risk as R
from src import strategy as S
from src import synthese as SY

RACINE = Path(__file__).resolve().parent.parent


def test_date_snapshot_lue_dans_le_nom():
    assert SY.date_snapshot("data/dia_spy_2026-11-19.parquet") == date(2026, 11, 19)
    assert SY.date_snapshot() == date.fromisoformat(D.latest_snapshot().stem.split("_")[-1])
    with pytest.raises(ValueError):
        SY.date_snapshot("data/autre_fichier.parquet")


def test_meilleur_modele_choisi_sur_la_validation():
    m = SY.meilleur_modele_d05()
    val = pd.read_csv(RACINE / "reports" / "d05" / "comparatif_validation.csv")
    test = pd.read_csv(RACINE / "reports" / "d05" / "comparatif_test.csv")
    ml = val[val["famille"] != "référence"]
    assert m["modele"] == ml.loc[ml["RMSE (%)"].idxmin(), "modele"]
    assert m["r2_oos_test"] == test.loc[test["modele"] == m["modele"], "R2_oos"].iloc[0]
    assert m["r2_oos_test_pct"] == pytest.approx(100 * m["r2_oos_test"])


def test_risque_demain_egal_risk_today():
    attendu = R.risk_today(R.rendements_pct(D.load_closes()))
    obtenu = SY.risque_demain()
    assert obtenu["date_cible"] == attendu["date_cible"]
    assert obtenu["var95_usd"] == attendu["var95_usd"]


def test_sharpe_test_lu_dans_resultats_nets():
    s = SY.sharpe_test()
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        assert s["source"] == json.load(fh)["source_retenue"]
    res = pd.read_csv(RACINE / "reports" / "d06" / "resultats_nets.csv")
    test = res[(res["fenetre"] == "test") & (res["couts_x"] == 1)].set_index("strategie")
    assert s["sharpe_strategie"] == test.at[s["source"], "sharpe"]
    assert s["sharpe_buy_and_hold"] == test.at["Buy-and-hold", "sharpe"]


def test_etat_systeme_modeles_presents():
    etat = SY.etat_systeme()
    assert etat["seances"] == len(D.load_closes())
    assert etat["modeles"]["present"].all()
    assert set(etat["tickers"]) == {"DIA", "SPY"}


def test_compter_tests_egal_collecte_pytest():
    """Le comptage statique (paramétrages compris) égale la collecte de pytest."""
    sortie = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(RACINE / "tests")],
                            capture_output=True, text=True, cwd=RACINE, check=True).stdout
    collectes = sum(1 for ligne in sortie.splitlines() if "::" in ligne)
    assert SY.compter_tests() == collectes
