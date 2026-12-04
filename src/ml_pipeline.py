"""Orchestration du livrable D05 : ML et Deep Learning.

Produit les pièces du livrable :

- comparatif validation et test, contre les MÊMES baselines que D03 ;
- hyperparamètres retenus et grilles explorées, validation uniquement ;
- temps de calcul par modèle — l'axe « coût » de la variante B09 ;
- tests de Diebold-Mariano contre la moyenne historique, appelés dans le
  même ordre d'arguments que D03 pour que les signes soient cohérents ;
- importances et coefficients.

Toutes les métriques passent par ``econometrics.metrics`` et
``econometrics.diebold_mariano``, les fonctions déjà utilisées en D03. Les
recalculer autrement rendrait les chiffres incomparables, et c'est toute la
comparaison de la variante qui perdrait son sens.

Convention de signe du Diebold-Mariano
--------------------------------------
Comme en D03, l'appel est ``diebold_mariano(y, benchmark, modele)`` avec
``d = e_benchmark² − e_modèle²``. Une statistique NÉGATIVE signifie donc que
le modèle est MOINS BON que la moyenne historique.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as data_mod
from . import features as features_mod
from . import ml_features as mlf
from .models import econometrics as econ
from .models import ml as ml_mod

RACINE = Path(__file__).resolve().parent.parent
SORTIE = RACINE / "reports" / "d05"

BASELINE = "historical_mean"


# ---------------------------------------------------------------------------
# Baselines communes — identiques à D03
# ---------------------------------------------------------------------------

def baselines(frame: pd.DataFrame) -> dict[str, pd.Series]:
    """Les trois références simples de D03, recalculées à l'identique.

    Le critère d'acceptation du cahier impose des « baselines communes » :
    on réutilise donc les fonctions de ``econometrics``, sans en réécrire
    une seule.
    """
    return {
        "naive_zero": econ.naive_zero(frame).predictions,
        "naive_last": econ.naive_last(frame).predictions,
        "historical_mean": econ.historical_mean(frame).predictions,
    }


# ---------------------------------------------------------------------------
# Tableaux
# ---------------------------------------------------------------------------

def tableau_comparatif(
    resultats: dict[str, ml_mod.MLResult],
    refs: dict[str, pd.Series],
    donnees: mlf.Donnees,
    fenetre: str,
) -> pd.DataFrame:
    """Précision ET coût dans le même tableau, pour une fenêtre.

    Les deux ensemble, volontairement : c'est la confrontation qui fonde la
    variante B09. Une colonne de RMSE seule ne répond pas à la question.
    """
    y = donnees.y[fenetre]
    idx = y.index
    bench = refs[BASELINE].reindex(idx)
    lignes = []

    for nom, serie in refs.items():
        met = econ.metrics(y, serie.reindex(idx), bench)
        dm = ({} if nom == BASELINE
              else econ.diebold_mariano(y, bench, serie.reindex(idx)))
        lignes.append({
            "modele": nom, "famille": "référence",
            "RMSE (%)": met["rmse_pct"], "MAE (%)": met["mae_pct"],
            "Dir acc": met["dir_acc"], "R2_oos": met["r2_oos"],
            "DM stat": dm.get("dm_stat", np.nan),
            "DM p-value": dm.get("pval", np.nan),
            "fit_s": 0.0, "total_s": 0.0, "n_parametres": np.nan,
            "n": met["n"],
        })

    for nom, res in resultats.items():
        prev = res.previsions(idx)
        met = econ.metrics(y, prev, bench)
        dm = econ.diebold_mariano(y, bench, prev)
        lignes.append({
            "modele": nom, "famille": res.famille,
            "RMSE (%)": met["rmse_pct"], "MAE (%)": met["mae_pct"],
            "Dir acc": met["dir_acc"], "R2_oos": met["r2_oos"],
            "DM stat": dm.get("dm_stat", np.nan),
            "DM p-value": dm.get("pval", np.nan),
            "fit_s": round(res.fit_seconds, 4),
            "total_s": round(res.total_seconds, 4),
            "n_parametres": res.n_parametres,
            "n": met["n"],
        })

    return (pd.DataFrame(lignes)
            .sort_values("RMSE (%)")
            .reset_index(drop=True))


def tableau_couts(resultats: dict[str, ml_mod.MLResult]) -> pd.DataFrame:
    """Coût de calcul par modèle, dans le format du D04."""
    lignes = [{
        "modele": res.nom,
        "famille": res.famille,
        "estimation_s": round(res.fit_seconds, 5),
        "prevision_s": round(res.predict_seconds, 5),
        "total_s": round(res.total_seconds, 5),
        "n_parametres": res.n_parametres,
    } for res in resultats.values()]
    return (pd.DataFrame(lignes)
            .sort_values("total_s", ascending=False)
            .reset_index(drop=True))


def tableau_hyperparams(resultats: dict[str, ml_mod.MLResult]) -> pd.DataFrame:
    """Hyperparamètres retenus, un par ligne et par modèle."""
    lignes = []
    for res in resultats.values():
        for cle, valeur in res.hyperparams.items():
            lignes.append({"modele": res.nom, "hyperparametre": cle,
                           "valeur": str(valeur)})
    return pd.DataFrame(lignes)


def tableau_importances(resultats: dict[str, ml_mod.MLResult]) -> pd.DataFrame:
    """Coefficients (Ridge) et importances (modèles arborescents)."""
    colonnes = {}
    for res in resultats.values():
        if res.importances is not None:
            colonnes[res.nom] = res.importances
    if not colonnes:
        return pd.DataFrame()
    return pd.DataFrame(colonnes).sort_index()


def previsions_datees(
    resultats: dict[str, ml_mod.MLResult],
    refs: dict[str, pd.Series],
    donnees: mlf.Donnees,
    fenetre: str,
) -> pd.DataFrame:
    """Prévisions datées de la fenêtre, réalisations en première colonne."""
    y = donnees.y[fenetre]
    sortie = pd.DataFrame({"y_vrai": y})
    for nom, serie in refs.items():
        sortie[nom] = serie.reindex(y.index)
    for nom, res in resultats.items():
        sortie[nom] = res.previsions(y.index)
    sortie.index.name = "date"
    return sortie


# ---------------------------------------------------------------------------
# Exécution complète
# ---------------------------------------------------------------------------

@dataclass
class ResultatD05:
    donnees: mlf.Donnees
    resultats: dict = field(default_factory=dict)
    refs: dict = field(default_factory=dict)
    grilles: dict = field(default_factory=dict)
    historique_mlp: object = None
    comparatifs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (f"<ResultatD05 {len(self.resultats)} modèles, "
                f"{len(self.refs)} références>")


def executer(
    avec_mlp: bool = True,
    config: dict | None = None,
    seed: int | None = None,
) -> ResultatD05:
    """Chaîne complète du livrable D05.

    1. Données et variables, scaler ajusté sur l'apprentissage seul.
    2. Sélection des hyperparamètres sur la VALIDATION, par grille.
    3. Ajustement final sur l'apprentissage, paramètres gelés.
    4. Comparatifs validation et test, contre les baselines de D03.

    ``avec_mlp=False`` permet de tourner sans PyTorch — utile pour les tests.
    """
    from .models import deep as deep_mod

    cfg = config or features_mod._load_config()
    if seed is None:
        seed = cfg.get("seed", 42)

    closes = data_mod.load_closes()
    frame = features_mod.build_frame(closes)
    sigma = mlf.charger_sigma(cfg)
    donnees = mlf.preparer(frame, sigma, cfg)

    out = ResultatD05(donnees=donnees, refs=baselines(frame))

    # -- Ridge ---------------------------------------------------------- #
    p_ridge, g_ridge = ml_mod.selectionner(
        donnees, ml_mod.fit_ridge, ml_mod.GRILLE_RIDGE)
    out.grilles["ridge"] = g_ridge
    res = ml_mod.fit_ridge(donnees, **p_ridge)
    out.resultats[res.nom] = res

    # -- Forêt aléatoire ------------------------------------------------- #
    p_foret, g_foret = ml_mod.selectionner(
        donnees, ml_mod.fit_foret, ml_mod.GRILLE_FORET)
    out.grilles["foret"] = g_foret
    res = ml_mod.fit_foret(donnees, seed=seed, **p_foret)
    out.resultats[res.nom] = res

    # -- Gradient boosting ---------------------------------------------- #
    p_boost, g_boost = ml_mod.selectionner(
        donnees, ml_mod.fit_boosting, ml_mod.GRILLE_BOOSTING)
    out.grilles["boosting"] = g_boost
    res = ml_mod.fit_boosting(donnees, seed=seed, **p_boost)
    out.resultats[res.nom] = res

    # -- MLP ------------------------------------------------------------- #
    if avec_mlp:
        p_mlp, g_mlp = deep_mod.selectionner_mlp(donnees, seed=seed)
        out.grilles["mlp"] = g_mlp
        res, hist = deep_mod.fit_mlp(donnees, seed=seed, **p_mlp)
        out.resultats[res.nom] = res
        out.historique_mlp = hist

    for fen in ("validation", "test"):
        out.comparatifs[fen] = tableau_comparatif(
            out.resultats, out.refs, donnees, fen)

    return out


# ---------------------------------------------------------------------------
# Écriture des rapports
# ---------------------------------------------------------------------------

def ecrire_rapports(out: ResultatD05, dossier: Path | str | None = None) -> list[Path]:
    """Écrit les CSV du livrable et renvoie la liste des fichiers créés."""
    dossier = Path(dossier) if dossier else SORTIE
    dossier.mkdir(parents=True, exist_ok=True)
    ecrits = []

    def ecrire(nom: str, cadre: pd.DataFrame, index: bool = False):
        if cadre is None or cadre.empty:
            return
        chemin = dossier / nom
        cadre.to_csv(chemin, index=index)
        ecrits.append(chemin)

    for fen, cadre in out.comparatifs.items():
        ecrire(f"comparatif_{fen}.csv", cadre)
        ecrire(f"previsions_datees_{fen}.csv",
               previsions_datees(out.resultats, out.refs, out.donnees, fen),
               index=True)

    ecrire("temps_calcul.csv", tableau_couts(out.resultats))
    ecrire("hyperparametres_retenus.csv", tableau_hyperparams(out.resultats))
    ecrire("importances.csv", tableau_importances(out.resultats), index=True)

    for nom, grille in out.grilles.items():
        ecrire(f"grille_{nom}.csv", grille)

    if out.historique_mlp is not None:
        ecrire("mlp_courbe_apprentissage.csv",
               out.historique_mlp.en_dataframe())

    return ecrits


def synthese(out: ResultatD05) -> str:
    """Résumé textuel, pour la conclusion du notebook et du rapport."""
    lignes = []
    for fen, cadre in out.comparatifs.items():
        meilleur = cadre.iloc[0]
        ref = cadre[cadre["modele"] == BASELINE].iloc[0]
        gagnants = cadre[(cadre["famille"] != "référence")
                         & (cadre["RMSE (%)"] < ref["RMSE (%)"])]
        significatifs = cadre[(cadre["DM p-value"] < 0.05)
                              & (cadre["famille"] != "référence")]

        lignes.append(f"[{fen}]")
        lignes.append(f"  Meilleur RMSE : {meilleur['modele']} "
                      f"({meilleur['RMSE (%)']:.6f} %)")
        lignes.append(f"  Baseline {BASELINE} : {ref['RMSE (%)']:.6f} %")
        lignes.append(f"  Modèles battant la baseline : "
                      f"{len(gagnants)} / {len(cadre) - len(out.refs)}")
        if significatifs.empty:
            lignes.append("  Aucun écart significatif au seuil de 5 % "
                          "(Diebold-Mariano).")
        else:
            lignes.append("  Écarts significatifs : "
                          + ", ".join(significatifs["modele"]))

    couts = tableau_couts(out.resultats)
    if not couts.empty:
        plus_cher = couts.iloc[0]
        lignes.append("")
        lignes.append(f"Coût maximal : {plus_cher['modele']} "
                      f"({plus_cher['total_s']:.3f} s) contre "
                      f"~0,001 s pour la moyenne historique.")
    return "\n".join(lignes)


# ---------------------------------------------------------------------------
# Modèle de prévision gelé (stratégie D06, paper trading D08)
# ---------------------------------------------------------------------------

MODELES = RACINE / "models"
TOLERANCE_GEL = 1e-12        # écart max toléré avec les prévisions de reports/d05

_FABRIQUES = {"ridge": ml_mod.fit_ridge, "foret": ml_mod.fit_foret,
              "boosting": ml_mod.fit_boosting}


def _cle(nom: str) -> str:
    """Nom court sans accent ni hyperparamètres : « Forêt(500, prof=8) » → « foret »."""
    from .strategy import _cle_source
    return _cle_source(nom)


def _valeur(texte: str):
    """Valeur d'hyperparamètre lue dans le CSV : entier, réel ou texte (ex. « sqrt »)."""
    for convertir in (int, float):
        try:
            return convertir(texte)
        except (TypeError, ValueError):
            pass
    return texte


def hyperparametres_retenus(source: str, dossier: Path | str | None = None) -> dict:
    """Hyperparamètres retenus en D05 pour ``source``, lus dans
    ``reports/d05/hyperparametres_retenus.csv`` (choisis sur la validation)."""
    dossier = Path(dossier) if dossier else SORTIE
    hp = pd.read_csv(dossier / "hyperparametres_retenus.csv", dtype=str)
    lignes = hp[hp["modele"].map(_cle) == _cle(source)]
    if lignes.empty:
        raise KeyError(f"Aucun hyperparamètre retenu pour « {source} » en D05.")
    return {l["hyperparametre"]: _valeur(l["valeur"]) for _, l in lignes.iterrows()}


def geler_modele(source: str, config: dict | None = None, path: Path | str | None = None,
                 dossier_d05: Path | str | None = None) -> Path:
    """Sauvegarde le modèle de prévision de ``source`` pour la stratégie et le paper trading.

    1. Ré-ajuste le modèle sur l'APPRENTISSAGE seul, avec les hyperparamètres
       retenus en D05 et la graine de frozen.yaml (même protocole qu'en D05).
    2. Vérifie que ses prévisions de validation et de test sont IDENTIQUES à
       celles de ``reports/d05/previsions_datees_*.csv`` (écart ≤ 1e-12),
       c'est-à-dire aux prévisions utilisées par le backtest D06 ; sinon,
       lève une erreur et n'écrit rien.
    3. Écrit ``models/prevision_<source>.joblib`` : estimateur, scaler de
       l'apprentissage, colonnes, hyperparamètres, versions des bibliothèques.

    Sources prises en charge : Ridge, Forêt, Boosting (scikit-learn).
    Retourne le chemin écrit.
    """
    import joblib
    import sklearn
    from datetime import datetime

    cle = _cle(source)
    if cle not in _FABRIQUES:
        raise ValueError(f"Source « {source} » non prise en charge (Ridge, Forêt, Boosting).")
    cfg = config or features_mod._load_config()
    dossier_d05 = Path(dossier_d05) if dossier_d05 else SORTIE

    closes = data_mod.load_closes()
    frame = features_mod.build_frame(closes)
    donnees = mlf.preparer(frame, mlf.charger_sigma(cfg), cfg)
    hp = hyperparametres_retenus(source, dossier_d05)
    if cle != "ridge":
        hp["seed"] = cfg.get("seed", 42)
    res = _FABRIQUES[cle](donnees, **hp)

    for fen in ("validation", "test"):
        csv = pd.read_csv(dossier_d05 / f"previsions_datees_{fen}.csv", index_col="date", parse_dates=True)
        colonne = [c for c in csv.columns if _cle(c) == cle][0]
        attendu = csv[colonne]
        obtenu = res.previsions(pd.DatetimeIndex(attendu.index))
        ecart = float(np.max(np.abs(obtenu.to_numpy() - attendu.to_numpy())))
        if not ecart <= TOLERANCE_GEL:
            raise ValueError(f"{res.nom} ré-ajusté ne redonne pas les prévisions D05 ({fen} : écart {ecart:.2e}).")

    contenu = {
        "source": source,
        "nom": res.nom,
        "famille": res.famille,
        "hyperparams": res.hyperparams,
        "estimateur": res.estimateur,
        "scaler": donnees.scaler.en_dict(),
        "colonnes": donnees.colonnes,
        "cible": "rendement log de la séance t (décimal), variables datées t-1 au plus tard",
        "periode_apprentissage": [str(d) for d in cfg["windows"]["train"]],
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "date_gel": datetime.now().isoformat(timespec="seconds"),
    }
    path = Path(path) if path else MODELES / f"prevision_{cle}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(contenu, path, compress=3)
    return path


def charger_modele(source_ou_chemin: str | Path) -> dict:
    """Recharge un modèle écrit par ``geler_modele`` (sans ré-ajustement).

    Accepte un chemin, ou un nom de source (« Foret » → models/prevision_foret.joblib).
    Attention : joblib exécute du code au chargement ; ne charger que des
    fichiers produits par ce dépôt.
    """
    import joblib

    chemin = Path(source_ou_chemin)
    if chemin.suffix != ".joblib":
        chemin = MODELES / f"prevision_{_cle(str(source_ou_chemin))}.joblib"
    return joblib.load(chemin)


def prevoir(modele: dict, X: pd.DataFrame) -> pd.Series:
    """Prévisions du modèle gelé pour des variables BRUTES (``ml_features.build_features``).

    Les variables sont normalisées avec le scaler de l'APPRENTISSAGE enregistré
    dans le modèle, jamais ré-estimé. Retourne le rendement log prévu
    (décimal), indexé comme ``X`` : la ligne d est la prévision pour la séance d.
    """
    s = modele["scaler"]
    colonnes = s["colonnes"]
    manquantes = [c for c in colonnes if c not in X.columns]
    if manquantes:
        raise KeyError(f"Variables absentes : {manquantes}")
    Xn = (X[colonnes] - pd.Series(s["moyennes"])[colonnes]) / pd.Series(s["ecarts_types"])[colonnes]
    yhat = modele["estimateur"].predict(Xn.to_numpy())
    return pd.Series(yhat, index=X.index, name=modele["nom"])
