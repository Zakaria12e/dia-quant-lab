"""Tests de src/marche.py et src/laboratoire.py (vues Market Data et Model Laboratory)."""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import laboratoire as L
from src import marche as M
from src.quality import audit

RACINE = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def ohlcv():
    return D.load_ohlcv()


# ---------------------------------------------------------------------------
# Market Data
# ---------------------------------------------------------------------------

def test_serie_affichage_prix_base100_rendements(ohlcv):
    debut, fin = "2024-01-02", "2024-06-28"
    prix = M.serie_affichage(ohlcv, ["DIA", "SPY"], debut, fin, "prix")
    assert list(prix.columns) == ["DIA", "SPY"]
    assert prix.index.min() == pd.Timestamp(debut) and prix.index.max() == pd.Timestamp(fin)
    closes = D.load_closes()
    np.testing.assert_allclose(prix["DIA"].to_numpy(), closes.loc[debut:fin, "DIA"].to_numpy())

    b100 = M.serie_affichage(ohlcv, ["DIA"], debut, fin, "base100")
    assert b100["DIA"].iloc[0] == pytest.approx(100.0)
    np.testing.assert_allclose(b100["DIA"].to_numpy(), 100 * prix["DIA"].to_numpy() / prix["DIA"].iloc[0])

    r = M.serie_affichage(ohlcv, ["DIA"], debut, fin, "rendements")
    attendu = 100 * np.log(closes["DIA"] / closes["DIA"].shift(1)).loc[debut:fin]
    np.testing.assert_allclose(r["DIA"].to_numpy(), attendu.to_numpy())
    assert r["DIA"].notna().all()                     # la 1re séance utilise la clôture de la veille
    with pytest.raises(ValueError):
        M.serie_affichage(ohlcv, ["DIA"], mode="inconnu")


def test_jours_extremes_meme_regle_que_audit(ohlcv):
    ext = M.jours_extremes(ohlcv)
    rapport = audit(ohlcv).set_index(["contrôle", "ticker"])
    for ticker in ("DIA", "SPY"):
        attendu = rapport.loc[("rendement_extreme_5sigma", ticker), "nb_anomalies"]
        assert (ext["ticker"] == ticker).sum() == attendu
    assert (ext["rendement_pct"].abs() > ext["seuil_pct"]).all()


def test_provenance_lue_dans_le_readme_des_donnees():
    p = M.provenance().set_index("champ")["valeur"]
    assert "Source" in p.index and "Date d'acquisition" in p.index
    assert p["Date d'acquisition"] == "2026-11-19"
    assert "dia_spy_2026-11-19.parquet" in p["Fichier snapshot"]


def test_mise_a_jour_refusee_en_demo_et_sans_ecrasement(monkeypatch, tmp_path):
    """DEMO : aucune requête. Hors DEMO : un snapshot existant n'est jamais écrasé, sans requête."""
    appels = []
    monkeypatch.setattr(D.yf, "download", lambda *a, **k: appels.append(1) or pd.DataFrame())

    monkeypatch.setenv("DEMO_MODE", "1")
    with pytest.raises(RuntimeError):
        M.mettre_a_jour_snapshot()

    monkeypatch.setenv("DEMO_MODE", "0")
    monkeypatch.setattr(D, "_DATA_DIR", tmp_path)
    existant = tmp_path / f"dia_spy_{date.today().isoformat()}.parquet"
    existant.write_bytes(b"contenu original")
    with pytest.raises(FileExistsError):
        M.mettre_a_jour_snapshot()
    assert existant.read_bytes() == b"contenu original"
    assert appels == []


# ---------------------------------------------------------------------------
# Model Laboratory
# ---------------------------------------------------------------------------

def test_previsions_modele_datees_et_residus():
    cal = D.load_closes().index
    precedente = pd.Series(cal[:-1], index=cal[1:])
    d03 = pd.read_csv(RACINE / "reports" / "d03" / "previsions_datees.csv", parse_dates=["date_cible", "date_prevision"])
    p = L.previsions_modele("D03", "SARIMAX(0,0,3)+SPY(t-1)")
    np.testing.assert_allclose(p["prevu_pct"], 100 * d03["SARIMAX(0,0,3)+SPY(t-1)"])
    assert (p["date_prevision"].to_numpy() == d03["date_prevision"].to_numpy()).all()
    np.testing.assert_allclose(p["residu_pct"], p["realise_pct"] - p["prevu_pct"])

    f = L.previsions_modele("D05", "Forêt(500, prof=8)")
    assert len(f) == 960 and set(f["fenetre"]) == {"validation", "test"}
    assert (f["date_prevision"].to_numpy() == precedente.reindex(f["date_cible"]).to_numpy()).all()
    assert (f["date_prevision"] < f["date_cible"]).all()
    with pytest.raises(KeyError):
        L.previsions_modele("D05", "inconnu")


def test_precision_cout_et_resume():
    t = L.precision_cout()
    assert not t["modele"].duplicated().any()
    assert {"SARIMAX(0,0,3)+SPY(t-1)", "Forêt(500, prof=8)", "MLP(16,8)", "historical_mean"} <= set(t["modele"])
    r = L.resume_test()
    autres = t[t["modele"] != "historical_mean"]
    assert r["r2_oos_meilleur"] == autres["r2_oos"].max()
    assert r["n_significatifs"] == int(((autres["r2_oos"] > 0) & (autres["dm_pvalue"] < 0.05)).sum())


def test_comparatif_affichage_memes_valeurs_que_le_csv():
    for livrable in ("D03", "D05"):
        brut = L.comparatif(livrable, "test")
        vue = L.comparatif_affichage(livrable, "test")
        np.testing.assert_array_equal(vue["rmse"], brut["RMSE (%)"])
        np.testing.assert_allclose(vue["r2_oos_pct"], 100 * brut["R2_oos"])
        np.testing.assert_array_equal(vue["dm_pvalue"].fillna(-1), brut["DM p-value"].fillna(-1))
        assert vue.loc[vue["modele"] == "historical_mean", "famille"].iloc[0] == "référence"


def test_comparer_aux_rapports_detecte_un_ecart():
    ref = L.comparatif("D05", "test")
    assert L.comparer_aux_rapports(ref.copy(), ref)["identique"].all()
    modifie = ref.copy()
    modifie.loc[0, "RMSE (%)"] += 1e-3
    res = L.comparer_aux_rapports(modifie, ref).set_index("modele")
    assert not res.loc[ref.loc[0, "modele"], "identique"]
    assert res.drop(index=ref.loc[0, "modele"])["identique"].all()


def test_reentrainement_d03_redonne_les_rapports():
    """Le pipeline D03 de src/ redonne les comparatifs du notebook D03 (tolérance 1e-3, cf. D09).

    Les optimiseurs de statsmodels ne convergent pas au bit près d'une machine à l'autre, même
    avec les mêmes versions de paquets : sur la ligne SARIMAX, des écarts de 1e-6 à 3,5e-5 ont été
    mesurés (Python 3.13 et 3.14, Linux) et davantage sur l'intégration continue GitHub. 1e-3
    reste très en deçà de la précision des rapports et ne cache aucun changement de modèle :
    le modèle retenu, la liste des modèles et leur classement par RMSE sont, eux, comparés exactement.
    """
    r = L.executer_d03()
    assert r["ordre"] == (0, 0, 3)
    for fen in ("validation", "test"):
        nouveau, enregistre = r["comparatifs"][fen], L.comparatif("D03", fen)
        assert list(nouveau["modele"]) == list(enregistre["modele"]), "classement par RMSE différent"
        res = L.comparer_aux_rapports(nouveau, enregistre, tolerance=1e-3)
        assert res["identique"].all(), "\n" + res.to_string(index=False)


def test_resume_qualite_lu_dans_l_audit(ohlcv):
    rapport, ext = audit(ohlcv), M.jours_extremes(ohlcv)
    r = M.resume_qualite(rapport, ext)
    assert r["n_avec_anomalies"] == int((rapport["nb_anomalies"] > 0).sum()) == len(r["anomalies"])
    assert r["n_jours_extremes"] == ext["date"].nunique()
    assert all(m in r["mois_extremes"] for m in ext["date"].dt.strftime("%Y-%m"))
