"""Garde-fous du livrable D05 : variables, normalisation, protocole, coût.

Le test central est ``test_aucune_variable_ne_voit_la_seance_courante`` : on
perturbe le rendement de la séance t et on vérifie qu'AUCUNE variable des
lignes ≤ t ne bouge. Si ce test échoue un jour, c'est qu'une variable a été
construite sans décalage et que tous les résultats du livrable sont à
refaire.

Les tests qui ont besoin du snapshot sont ignorés proprement s'il est
absent, afin que ``pytest`` reste exécutable sur un dépôt fraîchement cloné.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import features as F
from src import ml_features as MF
from src.models import ml as ML

RACINE = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _snapshot_absent() -> bool:
    return not list((RACINE / "data").glob("*.parquet"))


def _torch_disponible() -> tuple[bool, str]:
    """PyTorch est-il réellement utilisable ?

    ``pytest.importorskip`` n'intercepte que ``ImportError``. Or sur Windows
    une installation CUDA de PyTorch sur une machine sans les DLL requises
    lève une ``OSError`` (WinError 1114) : les tests échoueraient au lieu
    d'être ignorés. On intercepte donc toute exception.
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, (f"PyTorch indisponible ({type(exc).__name__}). "
                       "Installer la version CPU : pip install "
                       "--index-url https://download.pytorch.org/whl/cpu torch")
    return True, ""


TORCH_OK, TORCH_RAISON = _torch_disponible()

besoin_torch = pytest.mark.skipif(not TORCH_OK, reason=TORCH_RAISON)


besoin_snapshot = pytest.mark.skipif(
    _snapshot_absent(),
    reason="Aucun snapshot dans data/ : lancer la collecte du D02.",
)


@pytest.fixture
def frame_synthetique():
    """Deux séries de rendements, sans réseau ni snapshot."""
    rng = np.random.default_rng(7)
    # Assez long pour couvrir les trois fenêtres gelées, jusqu'en 2026.
    dates = pd.bdate_range("2018-01-02", periods=2300)
    dia = rng.normal(0.0004, 0.010, len(dates))
    spy = 0.8 * dia + rng.normal(0, 0.004, len(dates))
    cadre = pd.DataFrame(
        {"dia_ret": dia, "spy_ret": spy, "target": np.roll(dia, -1)},
        index=dates,
    )
    cadre.index.name = "date"
    return cadre.iloc[:-1]


@pytest.fixture
def donnees(frame_synthetique):
    return MF.preparer(frame_synthetique, sigma=None)


# ---------------------------------------------------------------------------
# LE test anti-fuite
# ---------------------------------------------------------------------------

def test_aucune_variable_ne_voit_la_seance_courante(frame_synthetique):
    """Perturber r(t) ne doit modifier aucune variable des lignes ≤ t."""
    X_ref = MF.build_features(frame_synthetique, sigma=None)

    position = 900
    date_t = frame_synthetique.index[position]
    perturbe = frame_synthetique.copy()
    perturbe.loc[date_t, "dia_ret"] += 0.05
    perturbe.loc[date_t, "spy_ret"] += 0.05
    X_mod = MF.build_features(perturbe, sigma=None)

    jusqua_t = X_ref.index[X_ref.index <= date_t]
    pd.testing.assert_frame_equal(
        X_ref.loc[jusqua_t], X_mod.loc[jusqua_t],
        obj="variables des lignes <= t",
    )
    # La ligne suivante DOIT bouger : sinon les retards ne servent à rien.
    date_suivante = X_ref.index[X_ref.index > date_t][0]
    assert not np.allclose(X_ref.loc[date_suivante].values,
                           X_mod.loc[date_suivante].values), (
        "Aucune variable ne réagit en t+1 : les retards sont inopérants."
    )


def test_les_retards_sont_bien_des_retards(frame_synthetique):
    X = MF.build_features(frame_synthetique, sigma=None)
    attendu = frame_synthetique["dia_ret"].shift(1)
    pd.testing.assert_series_equal(
        X["dia_lag1"].dropna(),
        attendu.loc[X["dia_lag1"].dropna().index],
        check_names=False,
    )


def test_les_agregats_se_terminent_la_veille(frame_synthetique):
    """dia_mean5 en t doit être la moyenne de r(t-5) … r(t-1)."""
    X = MF.build_features(frame_synthetique, sigma=None)
    r = frame_synthetique["dia_ret"]
    position = 500
    date_t = X.index[position]
    pos_frame = frame_synthetique.index.get_loc(date_t)
    attendu = r.iloc[pos_frame - 5:pos_frame].mean()
    assert X.loc[date_t, "dia_mean5"] == pytest.approx(attendu)


def test_la_cible_est_le_rendement_de_la_seance(frame_synthetique):
    """D05 prévoit dia_ret(t), comme D03 — et non target(t) = r(t+1)."""
    X, y = MF.build_xy(frame_synthetique, sigma=None)
    pd.testing.assert_series_equal(
        y, frame_synthetique.loc[y.index, "dia_ret"], check_names=False
    )


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def test_le_scaler_est_ajuste_sur_l_apprentissage_seul(donnees):
    """Train centré-réduit, validation NON centrée : la preuve du protocole."""
    train = donnees.Xn["train"]
    assert train.mean().abs().max() < 1e-10
    assert np.allclose(train.std(ddof=0).values, 1.0)

    validation = donnees.Xn["validation"]
    assert validation.mean().abs().max() > 1e-6, (
        "La validation est centrée : le scaler a vu autre chose que "
        "l'apprentissage — fuite."
    )


def test_le_scaler_refuse_de_transformer_sans_ajustement():
    with pytest.raises(RuntimeError, match="non ajusté"):
        MF.Scaler().transform(pd.DataFrame({"a": [1.0, 2.0]}))


def test_le_scaler_refuse_une_colonne_absente(donnees):
    with pytest.raises(KeyError):
        donnees.scaler.transform(pd.DataFrame({"inconnue": [1.0]}))


def test_le_scaler_survit_a_une_colonne_constante():
    X = pd.DataFrame({"constante": [3.0] * 10, "variable": range(10)})
    sortie = MF.Scaler().fit_transform(X)
    assert np.isfinite(sortie.values).all(), "Division par zéro non gérée."


def test_les_fenetres_ne_se_chevauchent_pas(donnees):
    t = donnees.X["train"].index
    v = donnees.X["validation"].index
    s = donnees.X["test"].index
    assert t.max() < v.min()
    assert v.max() < s.min()


# ---------------------------------------------------------------------------
# Protocole de sélection
# ---------------------------------------------------------------------------

def test_la_selection_sur_le_test_est_interdite(donnees):
    """Garde-fou du critère d'acceptation du cahier."""
    with pytest.raises(ValueError, match="interdite sur le test"):
        ML.selectionner(donnees, ML.fit_ridge, ML.GRILLE_RIDGE,
                        critere="test")


def test_la_selection_retourne_le_meilleur_de_validation(donnees):
    meilleurs, tableau = ML.selectionner(donnees, ML.fit_ridge,
                                         ML.GRILLE_RIDGE)
    assert "alpha" in meilleurs
    assert tableau["rmse_validation"].is_monotonic_increasing
    assert tableau.loc[0, "alpha"] == meilleurs["alpha"]
    assert len(tableau) == len(ML.GRILLE_RIDGE)


# ---------------------------------------------------------------------------
# Les trois modèles du cahier
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fabrique", [ML.fit_ridge, ML.fit_foret,
                                      ML.fit_boosting])
def test_chaque_modele_couvre_les_trois_fenetres(donnees, fabrique):
    res = fabrique(donnees)
    for fen in ("train", "validation", "test"):
        idx = donnees.X[fen].index
        prev = res.previsions(idx)
        assert prev.notna().all(), f"Prévisions manquantes sur {fen}."
        assert len(prev) == len(idx)


@pytest.mark.parametrize("fabrique", [ML.fit_ridge, ML.fit_foret,
                                      ML.fit_boosting])
def test_le_cout_est_mesure(donnees, fabrique):
    res = fabrique(donnees)
    assert res.fit_seconds > 0
    assert res.predict_seconds > 0
    assert res.total_seconds == pytest.approx(
        res.fit_seconds + res.predict_seconds)


def test_ridge_expose_ses_coefficients(donnees):
    res = ML.fit_ridge(donnees, alpha=1.0)
    assert res.importances is not None
    assert len(res.importances) == len(donnees.colonnes)
    assert set(res.importances.index) == set(donnees.colonnes)


def test_la_penalite_ridge_reduit_les_coefficients(donnees):
    faible = ML.fit_ridge(donnees, alpha=0.1)
    forte = ML.fit_ridge(donnees, alpha=1000.0)
    assert forte.importances.abs().sum() < faible.importances.abs().sum(), (
        "Une pénalité plus forte doit rétrécir les coefficients."
    )


def test_la_foret_expose_des_importances_normalisees(donnees):
    res = ML.fit_foret(donnees, n_estimators=50)
    assert res.importances is not None
    assert res.importances.sum() == pytest.approx(1.0, abs=1e-6)
    assert (res.importances >= 0).all()


def test_les_modeles_arborescents_sont_reproductibles(donnees):
    a = ML.fit_foret(donnees, n_estimators=50, seed=42)
    b = ML.fit_foret(donnees, n_estimators=50, seed=42)
    pd.testing.assert_series_equal(a.predictions, b.predictions)


def test_une_graine_differente_change_la_foret(donnees):
    a = ML.fit_foret(donnees, n_estimators=50, seed=1)
    b = ML.fit_foret(donnees, n_estimators=50, seed=2)
    assert not a.predictions.equals(b.predictions)


# ---------------------------------------------------------------------------
# MLP — ignoré si PyTorch est absent
# ---------------------------------------------------------------------------

@besoin_torch
def test_le_mlp_est_reproductible(donnees):
    from src.models import deep as DL

    a, _ = DL.fit_mlp(donnees, epoques_max=20, patience=20, seed=42)
    b, _ = DL.fit_mlp(donnees, epoques_max=20, patience=20, seed=42)
    pd.testing.assert_series_equal(a.predictions, b.predictions)


@besoin_torch
def test_le_mlp_surveille_la_validation(donnees):
    """L'arrêt anticipé doit se faire sur la validation, pas l'apprentissage."""
    from src.models import deep as DL

    res, hist = DL.fit_mlp(donnees, epoques_max=60, patience=10, seed=42)
    assert len(hist.validation) == len(hist.train)
    assert 1 <= hist.meilleure_epoque <= len(hist.validation)
    assert hist.validation[hist.meilleure_epoque - 1] == pytest.approx(
        min(hist.validation))


@besoin_torch
def test_le_mlp_reste_compact(donnees):
    from src.models import deep as DL

    res, _ = DL.fit_mlp(donnees, couches=(16, 8), epoques_max=10,
                        patience=10, seed=42)
    assert res.n_parametres < len(donnees.y["train"]), (
        "Plus de paramètres que d'observations d'apprentissage : "
        "le réseau n'est plus compact."
    )


# ---------------------------------------------------------------------------
# Chaîne complète — avec le vrai snapshot
# ---------------------------------------------------------------------------

@besoin_snapshot
def test_la_volatilite_du_d04_est_causale():
    """sigma de la ligne t doit provenir d'une prévision faite en t-1."""
    from src import risk as R

    sigma_series = MF.charger_sigma()
    if sigma_series is None:
        pytest.skip("Modèle de risque du D04 indisponible.")

    from src import data as D

    closes = D.load_closes()
    r_pct = R.rendements_pct(closes, "DIA")
    complet = R.risk_series(r_pct)
    # date_prevision doit toujours précéder strictement la date cible.
    assert (pd.to_datetime(complet["date_prevision"]) < complet.index).all()


@besoin_snapshot
def test_les_baselines_sont_celles_du_d03():
    """Critère d'acceptation : « baselines communes »."""
    from src import data as D
    from src import ml_pipeline as P
    from src.models import econometrics as E

    frame = F.build_frame(D.load_closes())
    refs = P.baselines(frame)

    assert set(refs) == {"naive_zero", "naive_last", "historical_mean"}
    pd.testing.assert_series_equal(
        refs["historical_mean"], E.historical_mean(frame).predictions)


@besoin_snapshot
def test_la_chaine_complete_produit_les_comparatifs():
    from src import ml_pipeline as P

    out = P.executer(avec_mlp=False)
    assert set(out.comparatifs) == {"validation", "test"}
    for cadre in out.comparatifs.values():
        for colonne in ("modele", "famille", "RMSE (%)", "R2_oos",
                        "DM stat", "total_s"):
            assert colonne in cadre.columns
        assert cadre["RMSE (%)"].is_monotonic_increasing
        assert (cadre["modele"] == P.BASELINE).sum() == 1
    assert isinstance(P.synthese(out), str)
