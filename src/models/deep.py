"""Deep learning pour le livrable D05 : MLP compact sous protocole temporel.

Le cahier demande « un MLP compact entraîné sous protocole temporel » et une
solution PyTorch. Le LSTM et le TCN y sont explicitement facultatifs : nous
investissons ce temps dans la mesure du coût, qui est le cœur de la variante
B09.

Protocole temporel
------------------
« Sous protocole temporel » signifie que rien dans l'entraînement ne mélange
les dates :

- les lots (*batches*) sont tirés dans l'apprentissage seul ;
- l'arrêt anticipé (*early stopping*) surveille la VALIDATION, qui est
  postérieure à l'apprentissage — jamais une part de l'apprentissage tirée
  au hasard, ce que ferait un ``validation_split`` classique ;
- aucun mélange entre fenêtres, aucune normalisation calculée sur autre
  chose que l'apprentissage (voir ``ml_features.Scaler``).

Pourquoi compact
----------------
Environ 1 250 lignes d'apprentissage, une douzaine de variables, et un
rapport signal/bruit très faible sur des rendements journaliers. Un réseau
large mémoriserait le bruit. Deux couches cachées étroites, du *dropout* et
un arrêt anticipé sont le bon dimensionnement — et c'est un argument à
défendre, pas une limitation.

Reproductibilité
----------------
La graine de ``frozen.yaml`` est posée sur Python, NumPy et PyTorch, et
PyTorch tourne en mode déterministe sur un seul fil. Deux exécutions donnent
le même résultat.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..ml_features import Donnees
from .ml import MLResult

FENETRES = ("train", "validation", "test")


def _torch():
    """Import différé : D02 à D04 ne doivent pas dépendre de PyTorch.

    Toute exception est interceptée, pas seulement ``ImportError`` : sur
    Windows, une installation CUDA de PyTorch sur une machine sans les DLL
    requises lève une ``OSError`` (WinError 1114) au moment de l'import.
    """
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            f"PyTorch est requis pour le MLP du D05, mais son import échoue "
            f"({type(exc).__name__} : {exc}).\n"
            "Installer la version CPU, bien plus légère et sans dépendance "
            "CUDA :\n"
            "  pip uninstall -y torch\n"
            "  pip install --index-url https://download.pytorch.org/whl/cpu torch\n"
            "Si l'erreur persiste sous Windows, installer le "
            "Microsoft Visual C++ Redistributable x64 "
            "(https://aka.ms/vs/17/release/vc_redist.x64.exe)."
        ) from exc
    return torch


def fixer_graines(seed: int = 42) -> None:
    """Fixe toutes les sources d'aléa et impose le déterminisme."""
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------

def construire_mlp(n_entrees: int, couches=(16, 8), dropout: float = 0.2):
    """MLP à deux couches cachées, activation ReLU, sortie scalaire."""
    torch = _torch()
    from torch import nn

    modules: list = []
    taille = n_entrees
    for largeur in couches:
        modules += [nn.Linear(taille, largeur), nn.ReLU()]
        if dropout > 0:
            modules.append(nn.Dropout(dropout))
        taille = largeur
    modules.append(nn.Linear(taille, 1))
    return nn.Sequential(*modules)


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------

@dataclass
class Historique:
    """Courbes de perte, pour la figure d'apprentissage du notebook."""

    train: list[float]
    validation: list[float]
    meilleure_epoque: int

    def en_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({
            "epoque": range(1, len(self.train) + 1),
            "perte_train": self.train,
            "perte_validation": self.validation,
        })


def fit_mlp(
    donnees: Donnees,
    couches: tuple[int, ...] = (16, 8),
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    epoques_max: int = 300,
    patience: int = 30,
    seed: int = 42,
    nom: str | None = None,
) -> tuple[MLResult, Historique]:
    """Entraîne le MLP et renvoie (résultat, historique des pertes).

    L'arrêt anticipé conserve les poids de l'époque où la perte de
    VALIDATION était la plus basse. La validation sert donc d'ensemble de
    réglage, comme pour Ridge et les modèles arborescents — et non de
    seconde fenêtre d'apprentissage.
    """
    torch = _torch()
    from torch import nn

    fixer_graines(seed)

    X_tr = torch.tensor(donnees.Xn["train"].values, dtype=torch.float32)
    y_tr = torch.tensor(donnees.y["train"].values, dtype=torch.float32).view(-1, 1)
    X_va = torch.tensor(donnees.Xn["validation"].values, dtype=torch.float32)
    y_va = torch.tensor(donnees.y["validation"].values, dtype=torch.float32).view(-1, 1)

    modele = construire_mlp(X_tr.shape[1], couches, dropout)
    perte_fn = nn.MSELoss()
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr,
                                  weight_decay=weight_decay)

    n = X_tr.shape[0]
    generateur = torch.Generator().manual_seed(seed)
    pertes_tr: list[float] = []
    pertes_va: list[float] = []
    meilleure = float("inf")
    meilleurs_poids = None
    meilleure_epoque = 0
    sans_amelioration = 0

    t0 = time.perf_counter()
    for epoque in range(1, epoques_max + 1):
        modele.train()
        ordre = torch.randperm(n, generator=generateur)
        cumul = 0.0
        for debut in range(0, n, batch_size):
            lot = ordre[debut:debut + batch_size]
            optimiseur.zero_grad()
            perte = perte_fn(modele(X_tr[lot]), y_tr[lot])
            perte.backward()
            optimiseur.step()
            cumul += float(perte.detach()) * len(lot)
        pertes_tr.append(cumul / n)

        modele.eval()
        with torch.no_grad():
            perte_va = float(perte_fn(modele(X_va), y_va))
        pertes_va.append(perte_va)

        if perte_va < meilleure - 1e-12:
            meilleure = perte_va
            meilleurs_poids = {k: v.clone() for k, v in modele.state_dict().items()}
            meilleure_epoque = epoque
            sans_amelioration = 0
        else:
            sans_amelioration += 1
            if sans_amelioration >= patience:
                break
    t1 = time.perf_counter()

    if meilleurs_poids is not None:
        modele.load_state_dict(meilleurs_poids)

    # Prévisions sur les trois fenêtres, paramètres gelés.
    modele.eval()
    morceaux = []
    t2 = time.perf_counter()
    with torch.no_grad():
        for fen in FENETRES:
            X = donnees.Xn[fen]
            if len(X) == 0:
                continue
            tenseur = torch.tensor(X.values, dtype=torch.float32)
            yhat = modele(tenseur).view(-1).numpy()
            morceaux.append(pd.Series(yhat, index=X.index))
    t3 = time.perf_counter()

    nom = nom or f"MLP{tuple(couches)}".replace(" ", "")
    predictions = pd.concat(morceaux).sort_index().rename(nom)

    n_params = sum(p.numel() for p in modele.parameters())

    resultat = MLResult(
        nom=nom,
        famille="Deep learning",
        predictions=predictions,
        hyperparams={"couches": list(couches), "dropout": dropout, "lr": lr,
                     "weight_decay": weight_decay, "batch_size": batch_size,
                     "epoques_effectuees": len(pertes_tr),
                     "meilleure_epoque": meilleure_epoque,
                     "patience": patience},
        fit_seconds=t1 - t0,
        predict_seconds=t3 - t2,
        importances=None,       # un MLP n'expose pas d'importance directe
        n_parametres=int(n_params),
        estimateur=modele,
    )
    return resultat, Historique(pertes_tr, pertes_va, meilleure_epoque)


# ---------------------------------------------------------------------------
# Recherche d'architecture — SUR LA VALIDATION UNIQUEMENT
# ---------------------------------------------------------------------------

GRILLE_MLP = [
    {"couches": (8,),      "dropout": 0.0, "lr": 1e-3},
    {"couches": (16, 8),   "dropout": 0.2, "lr": 1e-3},
    {"couches": (32, 16),  "dropout": 0.2, "lr": 1e-3},
    {"couches": (16, 8),   "dropout": 0.4, "lr": 5e-4},
]


def selectionner_mlp(donnees: Donnees, grille: list[dict] | None = None,
                     seed: int = 42) -> tuple[dict, pd.DataFrame]:
    """Compare quelques architectures par RMSE de validation.

    Retourne (meilleurs hyperparamètres, tableau trié).
    """
    grille = grille or GRILLE_MLP
    lignes = []
    resultats = {}

    for params in grille:
        res, hist = fit_mlp(donnees, seed=seed, **params)
        resultats[res.nom] = res
        yv = donnees.y["validation"]
        prev = res.previsions(yv.index)
        rmse_va = float(np.sqrt(((yv - prev) ** 2).mean()))
        yt = donnees.y["train"]
        rmse_tr = float(np.sqrt(((yt - res.previsions(yt.index)) ** 2).mean()))
        lignes.append({
            "couches": str(tuple(params["couches"])),
            "dropout": params["dropout"],
            "lr": params["lr"],
            "n_parametres": res.n_parametres,
            "epoques": res.hyperparams["epoques_effectuees"],
            "meilleure_epoque": hist.meilleure_epoque,
            "rmse_train": rmse_tr,
            "rmse_validation": rmse_va,
            "fit_s": round(res.fit_seconds, 3),
        })

    tableau = pd.DataFrame(lignes).sort_values("rmse_validation")
    tableau = tableau.reset_index(drop=True)
    meilleur_nom = tableau.loc[0, "couches"]
    meilleurs = next(p for p in grille
                     if str(tuple(p["couches"])) == meilleur_nom
                     and p["dropout"] == tableau.loc[0, "dropout"])
    return dict(meilleurs), tableau
