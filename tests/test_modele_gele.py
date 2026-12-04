"""Tests du modèle de prévision gelé (models/prevision_foret.joblib).

Le paper trading (D08) prévoit le rendement du lendemain avec ce modèle,
sans le ré-ajuster. On vérifie qu'il est bien celui de la stratégie retenue,
qu'il redonne exactement les prévisions de D05 utilisées par le backtest D06,
et qu'une prévision ne dépend d'aucune donnée postérieure à sa date.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data as D
from src import features as F
from src import ml_features as MF
from src import ml_pipeline as P
from src import risk as R
from src import strategy as S

RACINE = Path(__file__).resolve().parent.parent
CHEMIN = RACINE / "models" / "prevision_foret.joblib"

pytestmark = pytest.mark.skipif(not CHEMIN.exists(), reason="modèle gelé absent : exécuter le notebook D06")


@pytest.fixture(scope="module")
def modele():
    return P.charger_modele(CHEMIN)


@pytest.fixture(scope="module")
def variables():
    closes = D.load_closes()
    return MF.build_features(F.build_frame(closes), MF.charger_sigma())


def test_modele_gele_est_la_source_retenue(modele):
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        retenue = json.load(fh)["source_retenue"]
    assert P._cle(modele["source"]) == P._cle(retenue)


def test_modele_gele_redonne_les_previsions_d05(modele, variables):
    """Rechargé sans ré-ajustement, le modèle redonne les prévisions du backtest."""
    for fenetre in ("validation", "test"):
        csv = pd.read_csv(RACINE / "reports" / "d05" / f"previsions_datees_{fenetre}.csv",
                          index_col="date", parse_dates=True)
        colonne = [c for c in csv.columns if P._cle(c) == P._cle(modele["source"])][0]
        obtenu = P.prevoir(modele, variables.reindex(csv.index))
        np.testing.assert_allclose(obtenu.to_numpy(), csv[colonne].to_numpy(), rtol=0, atol=1e-15)


def test_scaler_gele_vient_de_l_apprentissage(modele):
    """Le scaler enregistré est celui de l'apprentissage, pas ré-estimé ailleurs."""
    closes = D.load_closes()
    donnees = MF.preparer(F.build_frame(closes), MF.charger_sigma())
    attendu = donnees.scaler.en_dict()
    assert modele["colonnes"] == donnees.colonnes
    for k in ("moyennes", "ecarts_types"):
        np.testing.assert_allclose(pd.Series(modele["scaler"][k]).to_numpy(),
                                   pd.Series(attendu[k]).to_numpy(), rtol=1e-12, atol=1e-15)


def test_prevision_sans_fuite(modele):
    """Prix falsifiés à partir de cut : les prévisions des séances ≤ cut ne bougent pas."""
    closes = D.load_closes()
    cut = pd.Timestamp("2025-06-13")
    faux = closes.copy()
    rng = np.random.default_rng(0)
    futur = faux.index >= cut
    faux.loc[futur] = faux.loc[futur].to_numpy() * rng.uniform(0.8, 1.2, (futur.sum(), 1))

    def previsions(c):
        sigma = R.risk_series(R.rendements_pct(c))["sigma_pct"]
        X = MF.build_features(F.build_frame(c), sigma).dropna()
        return P.prevoir(modele, X)

    vrai, falsifie = previsions(closes), previsions(faux)
    pd.testing.assert_series_equal(vrai.loc[:cut], falsifie.loc[:cut])
    assert not np.allclose(vrai.loc[cut:].iloc[1:].to_numpy(), falsifie.loc[cut:].iloc[1:].to_numpy())


def test_geler_refuse_les_sources_non_prises_en_charge():
    for source in ("MLP", "SARIMAX"):
        with pytest.raises(ValueError):
            P.geler_modele(source, path=RACINE / "models" / "_ne_doit_pas_exister.joblib")
    assert not (RACINE / "models" / "_ne_doit_pas_exister.joblib").exists()
