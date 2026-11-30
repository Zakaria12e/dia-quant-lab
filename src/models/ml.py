"""Machine learning pour le livrable D05 : Ridge, forêt aléatoire, boosting.

Cible : ``dia_ret`` de la séance t, prévue à partir de l'information connue à
la clôture de t-1 — identique à la cible évaluée en D03, pour que les RMSE
soient directement comparables.

Protocole (critère d'acceptation)
---------------------------------
1. Ajustement sur l'APPRENTISSAGE seul.
2. Hyperparamètres choisis sur la VALIDATION seule, par ``selectionner``.
3. Paramètres gelés, puis prévision sur les trois fenêtres sans
   ré-estimation — le modèle qui prédit le test est celui ajusté sur
   l'apprentissage.
4. Aucune sélection, aucun réglage, aucune lecture du TEST avant que la
   spécification soit arrêtée.

Le point 3 mérite une justification. Ré-ajuster sur apprentissage +
validation avant de prédire le test serait courant, et donnerait sans doute
de meilleurs chiffres. Nous ne le faisons pas, parce que D03 et D04 gèlent
leurs paramètres sur l'apprentissage seul : changer de règle ici rendrait la
comparaison de la variante B09 bancale.

Coût de calcul
--------------
Chaque ajustement et chaque inférence sont chronométrés par ``_entrainer``,
donc aucun modèle ne peut y échapper. C'est l'axe « coût » de la variante
B09, mesuré à l'exécution et non reconstitué au moment du rapport.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from ..ml_features import Donnees

FENETRES = ("train", "validation", "test")


# ---------------------------------------------------------------------------
# Résultat
# ---------------------------------------------------------------------------

@dataclass
class MLResult:
    """Sortie d'un modèle d'apprentissage, compatible avec ``econometrics``.

    ``predictions`` est une Series indexée par date couvrant les trois
    fenêtres, exactement comme les prévisions de D03. Elle se passe donc
    telle quelle à ``econometrics.metrics`` et ``diebold_mariano``.
    """

    nom: str
    famille: str
    predictions: pd.Series
    hyperparams: dict = field(default_factory=dict)
    fit_seconds: float = np.nan
    predict_seconds: float = np.nan
    importances: pd.Series | None = None
    n_parametres: int | None = None
    estimateur: object = None

    @property
    def total_seconds(self) -> float:
        return float(self.fit_seconds + self.predict_seconds)

    def previsions(self, index) -> pd.Series:
        """Prévisions restreintes à un index de dates."""
        return self.predictions.reindex(index)


# ---------------------------------------------------------------------------
# Entraînement générique
# ---------------------------------------------------------------------------

def _entrainer(estimateur, donnees: Donnees, nom: str, famille: str,
               hyperparams: dict) -> MLResult:
    """Ajuste sur l'apprentissage, puis prévoit les trois fenêtres.

    Les deux chronomètres sont posés ici : aucune sous-classe ni aucun
    appelant ne peut les contourner.
    """
    X_train, y_train = donnees.Xn["train"], donnees.y["train"]

    t0 = time.perf_counter()
    estimateur.fit(X_train.values, y_train.values)
    t1 = time.perf_counter()

    morceaux = []
    t2 = time.perf_counter()
    for fen in FENETRES:
        X = donnees.Xn[fen]
        if len(X) == 0:
            continue
        yhat = estimateur.predict(X.values)
        morceaux.append(pd.Series(yhat, index=X.index))
    t3 = time.perf_counter()

    predictions = pd.concat(morceaux).sort_index().rename(nom)

    return MLResult(
        nom=nom,
        famille=famille,
        predictions=predictions,
        hyperparams=hyperparams,
        fit_seconds=t1 - t0,
        predict_seconds=t3 - t2,
        importances=_importances(estimateur, donnees.colonnes),
        n_parametres=_n_parametres(estimateur),
        estimateur=estimateur,
    )


def _importances(estimateur, colonnes: list[str]) -> pd.Series | None:
    """Coefficients (modèle linéaire) ou importances (modèle arborescent)."""
    if hasattr(estimateur, "feature_importances_"):
        valeurs = estimateur.feature_importances_
    elif hasattr(estimateur, "coef_"):
        valeurs = np.ravel(estimateur.coef_)
    else:
        return None
    if len(valeurs) != len(colonnes):
        return None
    return pd.Series(valeurs, index=colonnes).sort_values(
        key=np.abs, ascending=False
    )


def _n_parametres(estimateur) -> int | None:
    """Nombre de paramètres estimés — mesure de complexité du modèle."""
    if hasattr(estimateur, "coef_"):
        return int(np.ravel(estimateur.coef_).size) + 1
    if hasattr(estimateur, "estimators_"):
        try:
            return int(sum(e.tree_.node_count
                           for e in np.ravel(estimateur.estimators_)))
        except Exception:
            return None
    return None


# ---------------------------------------------------------------------------
# Les trois modèles du cahier
# ---------------------------------------------------------------------------

def fit_ridge(donnees: Donnees, alpha: float = 1.0,
              nom: str | None = None) -> MLResult:
    """Régression linéaire régularisée (pénalité L2).

    La pénalité ``alpha`` empêche les coefficients de devenir grands. Sur
    environ 1 250 lignes d'apprentissage et une douzaine de variables
    fortement corrélées entre elles, c'est ce qui évite le sur-apprentissage.
    """
    estimateur = Ridge(alpha=alpha, fit_intercept=True)
    return _entrainer(
        estimateur, donnees,
        nom or f"Ridge(alpha={alpha:g})",
        "ML linéaire",
        {"alpha": alpha},
    )


def fit_foret(donnees: Donnees, n_estimators: int = 300,
              max_depth: int | None = 4, min_samples_leaf: int = 20,
              max_features: str | float = "sqrt", seed: int = 42,
              nom: str | None = None) -> MLResult:
    """Forêt aléatoire : moyenne de nombreux arbres décorrélés.

    Capte des relations non linéaires qu'ARIMA ne peut pas représenter par
    construction. Les arbres sont volontairement peu profonds et les feuilles
    larges : sur des rendements journaliers, le rapport signal/bruit est si
    faible qu'un arbre profond mémorise le bruit.
    """
    estimateur = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=seed,
        n_jobs=1,          # mesure de coût reproductible, sans parallélisme
    )
    hp = {"n_estimators": n_estimators, "max_depth": max_depth,
          "min_samples_leaf": min_samples_leaf, "max_features": max_features}
    return _entrainer(estimateur, donnees,
                      nom or f"Forêt({n_estimators}, prof={max_depth})",
                      "ML arborescent", hp)


def fit_boosting(donnees: Donnees, n_estimators: int = 200,
                 learning_rate: float = 0.05, max_depth: int = 2,
                 subsample: float = 0.8, seed: int = 42,
                 nom: str | None = None) -> MLResult:
    """Gradient boosting : arbres construits en séquence.

    Chaque arbre corrige les erreurs des précédents. Généralement plus
    précis qu'une forêt, et plus lent — ce qui alimente directement l'axe
    coût de la variante B09.
    """
    estimateur = GradientBoostingRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        random_state=seed,
    )
    hp = {"n_estimators": n_estimators, "learning_rate": learning_rate,
          "max_depth": max_depth, "subsample": subsample}
    return _entrainer(estimateur, donnees,
                      nom or f"Boosting({n_estimators}, lr={learning_rate:g})",
                      "ML arborescent", hp)


# ---------------------------------------------------------------------------
# Recherche d'hyperparamètres — SUR LA VALIDATION UNIQUEMENT
# ---------------------------------------------------------------------------

def _rmse(y: pd.Series, yhat: pd.Series) -> float:
    commun = y.index.intersection(yhat.dropna().index)
    if len(commun) == 0:
        return float("nan")
    err = y.loc[commun] - yhat.loc[commun]
    return float(np.sqrt((err ** 2).mean()))


def selectionner(donnees: Donnees, fabrique, grille: list[dict],
                 critere: str = "validation") -> tuple[dict, pd.DataFrame]:
    """Évalue une grille d'hyperparamètres et retient le meilleur.

    Le score est calculé sur la fenêtre ``critere``, qui vaut « validation »
    par défaut et ne doit JAMAIS valoir « test ». Un garde-fou l'interdit :
    le cahier limite la recherche d'hyperparamètres à la validation, et une
    sélection faite sur le test ne prouverait rien.

    Paramètres
    ----------
    fabrique : fonction (donnees, **params) -> MLResult.
    grille   : liste de dictionnaires d'hyperparamètres.

    Retourne (meilleurs_params, tableau trié par RMSE de validation).
    """
    if critere == "test":
        raise ValueError(
            "Sélection interdite sur le test : le cahier limite la recherche "
            "d'hyperparamètres à la validation."
        )

    lignes = []
    for params in grille:
        res = fabrique(donnees, **params)
        lignes.append({
            **params,
            "rmse_train": _rmse(donnees.y["train"],
                                res.previsions(donnees.X["train"].index)),
            f"rmse_{critere}": _rmse(donnees.y[critere],
                                     res.previsions(donnees.X[critere].index)),
            "fit_s": round(res.fit_seconds, 4),
        })

    tableau = pd.DataFrame(lignes).sort_values(f"rmse_{critere}")
    tableau = tableau.reset_index(drop=True)

    colonnes_params = list(grille[0].keys())
    meilleurs = {c: tableau.loc[0, c] for c in colonnes_params}
    # pandas renvoie des types numpy : les ramener en types Python natifs.
    meilleurs = {k: (v.item() if hasattr(v, "item") else v)
                 for k, v in meilleurs.items()}
    return meilleurs, tableau


# ---------------------------------------------------------------------------
# Grilles par défaut
# ---------------------------------------------------------------------------

GRILLE_RIDGE = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0, 1000.0)]

GRILLE_FORET = [
    {"n_estimators": n, "max_depth": d, "min_samples_leaf": f}
    for n in (200, 500)
    for d in (2, 4, 8)
    for f in (10, 40)
]

GRILLE_BOOSTING = [
    {"n_estimators": n, "learning_rate": lr, "max_depth": d}
    for n in (100, 300)
    for lr in (0.01, 0.05)
    for d in (1, 2)
]
