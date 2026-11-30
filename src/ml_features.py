"""Matrice de variables explicatives pour le livrable D05.

Toutes les variables de la ligne ``t`` n'utilisent que de l'information datée
``t-1`` au plus tard, afin de rester strictement comparables au protocole de
D03 : les modèles prévoient ``dia_ret`` de la séance ``t`` à partir de ce qui
était connu à la clôture de ``t-1``.

Trois familles de variables
---------------------------
1. Rendements retardés du DIA     — ``dia_lag1`` … ``dia_lag5``
2. Rendements retardés du SPY     — ``spy_lag1`` … ``spy_lag3``
3. Agrégats et régime             — moyennes et écart-type glissants,
   plus la volatilité prévue par le modèle de risque du D04.

La volatilité du D04 mérite une note. ``risk.risk_series`` est indexée par
``date_cible`` : la ligne ``t`` contient la prévision faite à la clôture de
``t-1`` pour la séance ``t``. Elle s'aligne donc directement sur notre
matrice, sans décalage supplémentaire, et sans fuite.

Normalisation
-------------
``StandardScaler`` est ajusté sur l'APPRENTISSAGE SEUL, puis appliqué aux
autres fenêtres. L'ajuster sur l'ensemble des données ferait entrer la
moyenne et l'écart-type du futur dans le passé : c'est la fuite la plus
discrète de ce livrable, parce qu'elle ne provoque jamais d'erreur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "frozen.yaml"

CIBLE = "dia_ret"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ml_config(config: dict | None = None) -> dict:
    cfg = config or _load_config()
    defauts = {
        "dia_lags": [1, 2, 3, 4, 5],
        "spy_lags": [1, 2, 3],
        "fenetres_moyenne": [5, 20],
        "fenetre_ecart_type": 20,
        "utiliser_volatilite_d04": True,
    }
    return {**defauts, **cfg.get("ml", {})}


# ---------------------------------------------------------------------------
# Construction de la matrice
# ---------------------------------------------------------------------------

def build_features(
    frame: pd.DataFrame,
    sigma: pd.Series | None = None,
    config: dict | None = None,
) -> pd.DataFrame:
    """Construit la matrice de variables alignée sur l'index de ``frame``.

    Paramètres
    ----------
    frame : sortie de ``features.build_frame`` (colonnes dia_ret, spy_ret,
            target).
    sigma : volatilité prévue, indexée par date cible — typiquement
            ``risk.risk_series(...)["sigma_pct"]``. Si None, la variable de
            régime est omise.
    config : configuration complète ; ``ml`` en est extrait.

    Retourne un DataFrame de variables, index identique à ``frame`` moins les
    lignes initiales incomplètes. La cible n'y figure pas : utiliser
    ``build_xy``.
    """
    mlcfg = ml_config(config)
    r_dia = frame["dia_ret"]
    r_spy = frame["spy_ret"]

    X = pd.DataFrame(index=frame.index)

    for k in mlcfg["dia_lags"]:
        X[f"dia_lag{k}"] = r_dia.shift(k)
    for k in mlcfg["spy_lags"]:
        X[f"spy_lag{k}"] = r_spy.shift(k)

    # Agrégats : la fenêtre se termine en t-1, jamais en t.
    passe = r_dia.shift(1)
    for w in mlcfg["fenetres_moyenne"]:
        X[f"dia_mean{w}"] = passe.rolling(w, min_periods=w).mean()
    w = mlcfg["fenetre_ecart_type"]
    X[f"dia_std{w}"] = passe.rolling(w, min_periods=w).std()

    if sigma is not None and mlcfg["utiliser_volatilite_d04"]:
        X["sigma_d04"] = sigma.reindex(X.index)

    return X


def build_xy(
    frame: pd.DataFrame,
    sigma: pd.Series | None = None,
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Matrice de variables et cible, lignes incomplètes retirées.

    La cible est ``dia_ret`` de la séance t — la même que celle évaluée en
    D03, afin que les RMSE soient directement comparables.
    """
    X = build_features(frame, sigma, config)
    y = frame[CIBLE]
    valides = X.notna().all(axis=1) & y.notna()
    return X.loc[valides], y.loc[valides]


def decouper_xy(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict | None = None,
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Découpe (X, y) selon les fenêtres gelées de frozen.yaml."""
    cfg = config or _load_config()
    sortie = {}
    for nom, (debut, fin) in cfg["windows"].items():
        masque = (X.index >= pd.Timestamp(debut)) & (X.index <= pd.Timestamp(fin))
        sortie[nom] = (X.loc[masque], y.loc[masque])
    return sortie


# ---------------------------------------------------------------------------
# Normalisation — ajustée sur l'apprentissage seul
# ---------------------------------------------------------------------------

@dataclass
class Scaler:
    """Centrage-réduction dont les statistiques viennent de l'apprentissage.

    Implémenté ici plutôt qu'importé de scikit-learn pour que l'ajustement
    sur l'apprentissage seul soit visible dans le dépôt, et testable.
    """

    moyennes: pd.Series | None = None
    ecarts_types: pd.Series | None = None
    colonnes: list[str] = field(default_factory=list)

    def fit(self, X_train: pd.DataFrame) -> "Scaler":
        self.colonnes = list(X_train.columns)
        self.moyennes = X_train.mean()
        ecarts = X_train.std(ddof=0)
        # Une colonne constante ne doit pas produire de division par zéro.
        self.ecarts_types = ecarts.replace(0.0, 1.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.moyennes is None:
            raise RuntimeError("Scaler non ajusté : appeler fit sur l'apprentissage.")
        manquantes = [c for c in self.colonnes if c not in X.columns]
        if manquantes:
            raise KeyError(f"Colonnes absentes : {manquantes}")
        return (X[self.colonnes] - self.moyennes) / self.ecarts_types

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X_train).transform(X_train)

    def en_dict(self) -> dict:
        return {
            "colonnes": self.colonnes,
            "moyennes": {k: float(v) for k, v in self.moyennes.items()},
            "ecarts_types": {k: float(v) for k, v in self.ecarts_types.items()},
        }


# ---------------------------------------------------------------------------
# Préparation complète
# ---------------------------------------------------------------------------

@dataclass
class Donnees:
    """Jeu de données prêt pour l'entraînement, déjà normalisé."""

    X: dict[str, pd.DataFrame]       # brut, par fenêtre
    y: dict[str, pd.Series]
    Xn: dict[str, pd.DataFrame]      # normalisé, par fenêtre
    scaler: Scaler
    colonnes: list[str]

    def __repr__(self) -> str:
        tailles = ", ".join(f"{k}={len(v)}" for k, v in self.y.items())
        return f"<Donnees {len(self.colonnes)} variables | {tailles}>"


def preparer(
    frame: pd.DataFrame,
    sigma: pd.Series | None = None,
    config: dict | None = None,
) -> Donnees:
    """Chaîne complète : variables, découpage, normalisation sur train seul."""
    cfg = config or _load_config()
    X, y = build_xy(frame, sigma, cfg)
    parts = decouper_xy(X, y, cfg)

    scaler = Scaler().fit(parts["train"][0])

    return Donnees(
        X={k: v[0] for k, v in parts.items()},
        y={k: v[1] for k, v in parts.items()},
        Xn={k: scaler.transform(v[0]) for k, v in parts.items()},
        scaler=scaler,
        colonnes=list(X.columns),
    )


def charger_sigma(config: dict | None = None) -> pd.Series | None:
    """Volatilité prévue du D04, ou None si le modèle n'est pas disponible.

    Permet à D05 de fonctionner même sans ``models/risk_params.json``, en
    perdant seulement la variable de régime.
    """
    try:
        from . import data as data_mod
        from . import risk as risk_mod

        closes = data_mod.load_closes()
        cfg = config or _load_config()
        r_pct = risk_mod.rendements_pct(closes, cfg["tickers"]["asset"])
        return risk_mod.risk_series(r_pct)["sigma_pct"]
    except Exception:
        return None
