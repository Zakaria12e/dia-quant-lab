"""Tests de src/controle_risque.py et des fonctions de vue de src/strategy.py
(vues Risk Management et Trading Strategy de l'application)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import controle_risque as CR
from src import data as D
from src import risk as R
from src import strategy as S

RACINE = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def contexte():
    r = R.rendements_pct(D.load_closes())
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        params = json.load(fh)
    return {"r": r, "serie": R.risk_series(r), "params": params, "signaux": S.charger_signaux(),
            "ohlc": S.charger_ohlc()}


def test_serie_risque_et_violations_comme_d04(contexte):
    """Les violations recomptées sur le test égalent celles du tableau de vérification de D04."""
    df = CR.serie_risque_affichage(contexte["r"], contexte["serie"], "2025-01-01", "2026-10-30")
    assert (df["date_prevision"] < df["date_cible"]).all()
    np.testing.assert_allclose(df["abs_rendement_pct"], df["rendement_pct"].abs())
    verif = CR.verification()
    ligne = verif[(verif["fenetre"] == "test") & (verif["modele"] == "EGARCH-skewt")].set_index("niveau")
    assert df["violation95"].sum() == ligne.at[95, "violations"]
    assert df["violation99"].sum() == ligne.at[99, "violations"]
    assert len(df) == ligne.at[95, "jours"]


def test_contraintes_exposition_meme_regle_que_d06(contexte):
    rt = R.risk_today(contexte["r"])
    p = contexte["params"]["parametres"][contexte["params"]["source_retenue"]]
    c = CR.contraintes_exposition(rt, p, 2000)
    assert c["poids_max_var"] == pytest.approx(min(1.0, 2000 / rt["var95_usd"]))
    assert c["poids_max"] == S.poids_risque(rt["sigma_pct"], rt["var95_usd"], p["vol_cible_pct"], 2000)
    # un risque élevé réduit bien le plafond
    eleve = {**rt, "var95_usd": 4000.0}
    assert CR.contraintes_exposition(eleve, p, 2000)["poids_max"] == pytest.approx(0.5)


def test_exposition_actuelle_derniere_ligne_du_backtest():
    courbes = pd.read_csv(RACINE / "reports" / "d06" / "courbe_capital.csv", parse_dates=["date"])
    e = CR.exposition_actuelle(courbes, "Foret")
    derniere = courbes[(courbes["strategie"] == "Foret") & (courbes["fenetre"] == "test")].iloc[-1]
    assert e["date"] == derniere["date"] and e["w"] == derniere["w"]
    with pytest.raises(KeyError):
        CR.exposition_actuelle(courbes, "inconnue")


def test_modele_gele_parametres():
    m = R.load_risk_model()
    t = CR.modele_gele(m)
    assert list(t["parametre"]) == list(m["params"].index)
    assert (t["role"] != "").all()


def test_decision_today_sens_de_l_ordre(contexte):
    for source, params in contexte["params"]["parametres"].items():
        d = S.decision_today(source, params, contexte["signaux"], contexte["ohlc"], contexte["serie"])
        attendu = "rien" if not d["ordre"] else ("acheter" if d["w_execute"] > d["w_avant"] else "vendre")
        assert d["sens"] == attendu
        assert d["rester_liquide"] == (d["w_execute"] == 0)


def test_decisions_du_jour_et_historique_coherents(contexte):
    p, c = contexte["params"], contexte
    tab = S.decisions_du_jour(p["parametres"], p["source_retenue"], c["signaux"], c["ohlc"], c["serie"])
    assert list(tab["source"]) == list(p["parametres"]) and tab["retenue"].sum() == 1
    for source in ("Foret", "SARIMAX"):
        d = S.decision_today(source, p["parametres"][source], c["signaux"], c["ohlc"], c["serie"])
        ligne = tab.set_index("source").loc[source]
        assert ligne["w_execute"] == d["w_execute"] and ligne["motif"] == d["motif"]
        h = S.historique_decisions(source, p["parametres"][source], c["signaux"], c["ohlc"], c["serie"], n=20)
        assert len(h) == 20
        assert h.iloc[-1]["date_decision"] == d["date_decision"] and h.iloc[-1]["motif"] == d["motif"]


def test_regle_ecrite_porte_les_parametres_geles(contexte):
    p = contexte["params"]["parametres"]["Foret"]
    t = S.regle_ecrite(p)
    assert len(t) == 4
    assert "0,00 %" in t.loc[0, "parametre_gele"] and "-0,05 %" in t.loc[0, "parametre_gele"]
    assert "2 000 $" in t.loc[1, "parametre_gele"]     # milliers : espace fine insécable


def test_resume_violations(contexte):
    df = CR.serie_risque_affichage(contexte["r"], contexte["serie"], "2025-01-01", "2026-10-30")
    verif = CR.verification()
    ligne = verif[(verif["fenetre"] == "test") & (verif["modele"] == "EGARCH-skewt") & (verif["niveau"] == 95)].iloc[0]
    r = CR.resume_violations(df, 95)
    assert r["violations"] == ligne["violations"] and r["attendu_pct"] == 5.0
    assert r["taux_pct"] == pytest.approx(ligne["taux_observe_pct"])
