"""Tests des fonctions de vue Backtesting (src/backtest.py) et Paper Trading (src/paper_trading.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import backtest as B
from src import data as D
from src import paper_trading as PT
from src import risk as R
from src import strategy as S

RACINE = Path(__file__).resolve().parent.parent
D06 = RACINE / "reports" / "d06"


@pytest.fixture(scope="module")
def contexte():
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        params = json.load(fh)
    return {"params": params, "signaux": S.charger_signaux(), "ohlc": S.charger_ohlc(),
            "risque": R.risk_series(R.rendements_pct(D.load_closes()))}


@pytest.mark.parametrize("fenetre,couts_x", [("test", 1), ("validation", 2)])
def test_backtest_de_la_vue_egal_resultats_nets(contexte, fenetre, couts_x):
    """Le backtest lancé depuis l'application redonne les métriques de reports/d06/resultats_nets.csv."""
    p = contexte["params"]
    source = p["source_retenue"]
    res = B.executer_backtest(source, p["parametres"][source], fenetre, couts_x,
                              contexte["signaux"], contexte["ohlc"], contexte["risque"])
    nets = pd.read_csv(D06 / "resultats_nets.csv")
    nets = nets[(nets["fenetre"] == fenetre) & (nets["couts_x"] == couts_x)].set_index("strategie")
    tableau = res["tableau"].set_index("strategie")
    # Tolérance 1e-9 (D09) : les rapports ont été écrits sur une autre machine ; numpy/pandas ne
    # somment pas les flottants dans le même ordre d'une version à l'autre (écarts mesurés ~5e-11).
    for strategie in (source, B.NOM_BUY_AND_HOLD, B.NOM_CASH):
        for col in ("rendement_annuel_pct", "volatilite_annuelle_pct", "drawdown_max_pct", "turnover",
                    "couts_usd", "n_transactions", "var95_pct", "es95_pct", "pire_seance_pct"):
            assert tableau.at[strategie, col] == pytest.approx(nets.at[strategie, col], rel=1e-9, abs=1e-9)
        a, b = tableau.at[strategie, "sharpe"], nets.at[strategie, "sharpe"]
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, rel=1e-9)
    assert set(res["drawdowns"]) == {source, B.NOM_BUY_AND_HOLD}


def test_resume_b09_lu_dans_les_rapports():
    eff = pd.read_csv(D06 / "efficience_b09.csv")
    nets = pd.read_csv(D06 / "resultats_nets.csv")
    r = B.resume_b09(eff, nets)
    assert r["sharpe_meilleure"] == eff["sharpe"].max()
    assert r["turnover_max"] == eff["turnover"].max()
    bh = nets[(nets["strategie"] == "Buy-and-hold") & (nets["fenetre"] == "test") & (nets["couts_x"] == 1)]
    assert r["sharpe_buy_and_hold"] == bh["sharpe"].iloc[0]
    assert r["n_sous_buy_and_hold"] == int((eff["sharpe"] < r["sharpe_buy_and_hold"]).sum())


def test_journal_paper_trading_absent_renvoie_none(tmp_path):
    assert PT.charger_journal(tmp_path / "absent.csv") is None


def test_journal_paper_trading_lu_et_etat(tmp_path):
    chemin = tmp_path / "journal.csv"
    j = pd.DataFrame([
        {"date_seance": "2026-11-02", "date_decision": "2026-10-30", "source": "Foret", "prevision_pct": 0.02,
         "sens": "acheter", "quantite_echangee": 190.0, "prix_execute": 525.0, "frais_usd": 49.9,
         "glissement_usd": 49.9, "cash": 0.0, "quantite": 190.0, "valeur": 99_800.0, "w": 1.0, "motif": "m"},
        {"date_seance": "2026-11-03", "date_decision": "2026-11-02", "source": "Foret", "prevision_pct": 0.01,
         "sens": "rien", "quantite_echangee": 0.0, "prix_execute": np.nan, "frais_usd": 0.0,
         "glissement_usd": 0.0, "cash": 0.0, "quantite": 190.0, "valeur": 100_500.0, "w": 1.0, "motif": "m"},
    ])
    j.to_csv(chemin, index=False)
    lu = PT.charger_journal(chemin)
    e = PT.etat_portefeuille(lu, 100_000)
    assert e["n_seances"] == 2 and e["n_ordres"] == 1
    assert e["valeur"] == 100_500.0 and e["performance_pct"] == pytest.approx(0.5)
    j.drop(columns=["motif"]).to_csv(chemin, index=False)
    with pytest.raises(ValueError):
        PT.charger_journal(chemin)


def test_efficience_affichage_memes_valeurs():
    eff = pd.read_csv(D06 / "efficience_b09.csv")
    vue = B.efficience_affichage(eff)
    np.testing.assert_allclose(vue["r2_oos_pct"], 100 * eff["r2_oos"])
    np.testing.assert_array_equal(vue["rmse"], eff["rmse_pct"])
    np.testing.assert_array_equal(vue["sharpe"], eff["sharpe"])
