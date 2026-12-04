"""Vue Model Laboratory (D07) : comparatifs, prévisions datées, résidus, ré-entraînement.

Fonctions sans streamlit. Les comparatifs et prévisions sont relus dans les
CSV écrits par les notebooks D03 et D05 ; le ré-entraînement rejoue les MÊMES
chaînes de calcul (fenêtres gelées, graine de frozen.yaml) et compare ses
chiffres aux rapports enregistrés.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import data as data_mod
from . import features as features_mod
from . import ml_pipeline as ml_pipe
from .models import econometrics as econ

RACINE = Path(__file__).resolve().parent.parent
RAPPORTS = RACINE / "reports"
LIVRABLES = ("D03", "D05")
METRIQUES = ["RMSE (%)", "MAE (%)", "Dir acc", "R2_oos", "DM stat", "DM p-value", "n"]
BASELINE = "historical_mean"
REFERENCES = ("naive_zero", "naive_last", "historical_mean")


def _dossier(livrable: str) -> Path:
    if livrable not in LIVRABLES:
        raise ValueError(f"Livrable inconnu : {livrable} (attendus : {LIVRABLES})")
    return RAPPORTS / livrable.lower()


# ---------------------------------------------------------------------------
# Lecture des rapports enregistrés
# ---------------------------------------------------------------------------

def comparatif(livrable: str, fenetre: str) -> pd.DataFrame:
    """Comparatif enregistré (RMSE, MAE, direction, R²_oos, Diebold-Mariano) d'une fenêtre."""
    if fenetre not in ("validation", "test"):
        raise ValueError("Fenêtre attendue : validation ou test.")
    return pd.read_csv(_dossier(livrable) / f"comparatif_{fenetre}.csv")


def _famille(livrable: str, modele: str, famille=None) -> str:
    if livrable == "D05" and isinstance(famille, str):
        return famille
    return "référence" if modele in REFERENCES else "économétrie"


def comparatif_affichage(livrable: str, fenetre: str) -> pd.DataFrame:
    """Comparatif enregistré, dans les unités d'affichage de l'application.

    Colonnes : modele, famille, rmse et mae (% par jour), dir_acc_pct (% de
    bons signes), r2_oos_pct (en %), dm_stat, dm_pvalue (Diebold-Mariano contre
    la moyenne historique ; stat < 0 = modèle moins bon), n. Mêmes valeurs que
    le CSV, seules les unités changent (fractions → %).
    """
    c = comparatif(livrable, fenetre)
    familles = c["famille"] if "famille" in c.columns else pd.Series([None] * len(c))
    return pd.DataFrame({
        "modele": c["modele"],
        "famille": [_famille(livrable, m, f) for m, f in zip(c["modele"], familles)],
        "rmse": c["RMSE (%)"], "mae": c["MAE (%)"],
        "dir_acc_pct": 100 * c["Dir acc"], "r2_oos_pct": 100 * c["R2_oos"],
        "dm_stat": c["DM stat"], "dm_pvalue": c["DM p-value"], "n": c["n"],
    })


def temps_calcul(livrable: str) -> pd.DataFrame:
    """Temps de calcul enregistrés, colonnes harmonisées : modele, estimation_s, prevision_s, total_s."""
    t = pd.read_csv(_dossier(livrable) / "temps_calcul.csv")
    t = t.rename(columns={"fit_secondes": "estimation_s", "predict_secondes": "prevision_s",
                          "total_secondes": "total_s"})
    return t[["modele", "estimation_s", "prevision_s", "total_s"]]


def hyperparametres(livrable: str = "D05") -> pd.DataFrame:
    """Hyperparamètres retenus sur la validation (D05). D03 : ordre choisi par AIC,
    visible dans le nom de chaque modèle (pas de fichier d'hyperparamètres)."""
    if livrable != "D05":
        raise ValueError("Seul D05 enregistre un fichier d'hyperparamètres.")
    return pd.read_csv(_dossier("D05") / "hyperparametres_retenus.csv")


def _previsions_brutes(livrable: str) -> pd.DataFrame:
    """Prévisions datées enregistrées : index date_cible, colonne fenetre, réalisé, modèles (décimal)."""
    if livrable == "D03":
        df = pd.read_csv(_dossier("D03") / "previsions_datees.csv", index_col="date_cible", parse_dates=True)
        return df.drop(columns=["date_prevision"]).rename(columns={"dia_ret_realise": "realise"})
    morceaux = []
    for fen in ("validation", "test"):
        m = pd.read_csv(_dossier("D05") / f"previsions_datees_{fen}.csv", index_col="date", parse_dates=True)
        m.insert(0, "fenetre", fen)
        morceaux.append(m)
    df = pd.concat(morceaux).rename(columns={"y_vrai": "realise"})
    df.index.name = "date_cible"
    return df


def modeles(livrable: str) -> list[str]:
    """Modèles dont les prévisions datées sont enregistrées (références comprises)."""
    return [c for c in _previsions_brutes(livrable).columns if c not in ("fenetre", "realise")]


def previsions_modele(livrable: str, modele: str, calendrier=None) -> pd.DataFrame:
    """Prévision datée d'un modèle, réalisé et résidu, en % par jour.

    Colonnes : date_cible (séance prévue), date_prevision (séance précédente
    du calendrier des données, dernière information utilisée), fenetre,
    realise_pct, prevu_pct, residu_pct = réalisé − prévu.
    ``calendrier`` : séances (défaut : index de ``data.load_closes()``).
    """
    df = _previsions_brutes(livrable)
    if modele not in df.columns or modele in ("fenetre", "realise"):
        raise KeyError(f"Modèle « {modele} » absent des prévisions de {livrable}.")
    cal = pd.DatetimeIndex(calendrier if calendrier is not None else data_mod.load_closes().index)
    cal = cal.normalize().unique().sort_values()
    precedente = pd.Series(cal[:-1], index=cal[1:])
    idx = pd.DatetimeIndex(df.index).normalize()
    out = pd.DataFrame({
        "date_cible": idx,
        "date_prevision": precedente.reindex(idx).to_numpy(),
        "fenetre": df["fenetre"].to_numpy(),
        "realise_pct": 100 * df["realise"].to_numpy(),
        "prevu_pct": 100 * df[modele].to_numpy(),
    })
    out["residu_pct"] = out["realise_pct"] - out["prevu_pct"]
    return out


def precision_cout() -> pd.DataFrame:
    """Précision de TEST contre coût de calcul, D03 et D05 réunis (axe B09).

    Une ligne par modèle (les références communes ne sont comptées qu'une fois) :
    modele, livrable, famille, rmse (% par jour), r2_oos (fraction),
    r2_oos_pct (en %), dm_pvalue, total_s (estimation + prévision, en s).
    """
    lignes = []
    vus = set()
    for livrable in ("D03", "D05"):
        comp = comparatif(livrable, "test")
        temps = temps_calcul(livrable).set_index("modele")["total_s"]
        for _, l in comp.iterrows():
            if l["modele"] in vus:
                continue
            vus.add(l["modele"])
            lignes.append({
                "modele": l["modele"], "livrable": livrable,
                "famille": _famille(livrable, l["modele"], l.get("famille")),
                "rmse": l["RMSE (%)"], "r2_oos": l["R2_oos"], "r2_oos_pct": 100 * l["R2_oos"],
                "dm_pvalue": l["DM p-value"], "total_s": float(temps.get(l["modele"], np.nan)),
            })
    return pd.DataFrame(lignes).sort_values("rmse").reset_index(drop=True)


def resume_test() -> dict:
    """Synthèse de TEST pour l'encadré « À retenir » du laboratoire.

    Retourne un dict : n_modeles (hors moyenne historique), meilleur (plus grand
    R²_oos), r2_oos_meilleur, dm_pval_meilleur, n_significatifs (R²_oos > 0
    ET Diebold-Mariano significatif au seuil de 5 %).
    """
    t = precision_cout()
    t = t[t["modele"] != BASELINE]
    m = t.sort_values("r2_oos", ascending=False).iloc[0]
    significatifs = t[(t["r2_oos"] > 0) & (t["dm_pvalue"] < 0.05)]
    return {
        "n_modeles": int(len(t)),
        "meilleur": m["modele"],
        "r2_oos_meilleur": float(m["r2_oos"]),
        "r2_oos_meilleur_pct": float(m["r2_oos_pct"]),
        "dm_pval_meilleur": float(m["dm_pvalue"]),
        "n_significatifs": int(len(significatifs)),
    }


# ---------------------------------------------------------------------------
# Ré-entraînement et comparaison aux rapports
# ---------------------------------------------------------------------------

def _tableau_fenetre(tous: dict, frame: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Comparatif d'une fenêtre, construit comme dans le notebook D03."""
    y = frame.loc[idx, "dia_ret"]
    bench = tous[BASELINE].predictions.reindex(idx)
    lignes = []
    for nom, res in tous.items():
        yhat = res.predictions.reindex(idx)
        m = econ.metrics(y, yhat, bench)
        dm = econ.diebold_mariano(y, bench, yhat)
        lignes.append({"modele": nom, "RMSE (%)": m["rmse_pct"], "MAE (%)": m["mae_pct"],
                       "Dir acc": m["dir_acc"], "R2_oos": m["r2_oos"], "DM stat": dm["dm_stat"],
                       "DM p-value": dm["pval"], "n": m["n"]})
    return pd.DataFrame(lignes).sort_values("RMSE (%)").reset_index(drop=True)


def executer_d03(progression: Callable[[float, str], None] | None = None,
                 config: dict | None = None) -> dict:
    """Rejoue la chaîne du notebook D03 avec les fenêtres gelées.

    Grille ARIMA(p, 0, q) par AIC sur l'apprentissage, ARIMA retenu, trois
    SARIMA saisonniers, SARIMAX avec SPY(t−1), baselines ; paramètres gelés sur
    l'apprentissage, comparatifs de validation et de test.
    ``progression(fraction, texte)`` est appelée à chaque étape (facultatif).

    Retourne un dict : ordre, comparatifs {validation, test}, temps (DataFrame),
    duree_s.
    """
    signaler = progression or (lambda f, t: None)
    cfg = config or features_mod._load_config()
    s = cfg["econometrics"]["seasonal_period"]
    t0 = time.perf_counter()

    signaler(0.0, "Données et fenêtres gelées")
    frame = features_mod.build_frame(data_mod.load_closes())
    dec = features_mod.split(frame)
    train_mask = pd.Series(False, index=frame.index)
    train_mask.loc[dec["train"].index] = True

    signaler(0.05, "Grille ARIMA(p, 0, q) sur l'apprentissage (AIC)")
    grille = econ.grille_arima(frame, train_mask)
    p, q = int(grille.iloc[0]["p"]), int(grille.iloc[0]["q"])
    ordre = (p, 0, q)

    signaler(0.45, f"ARIMA{ordre}")
    res_arima = econ.fit_state_space(frame, train_mask, order=ordre, seasonal_order=(0, 0, 0, 0),
                                     with_exog=False)
    sarima = {}
    for k, (P, D, Q) in enumerate([(1, 0, 0), (0, 0, 1), (1, 0, 1)]):
        nom = f"SARIMA({p},0,{q})({P},{D},{Q})[{s}]"
        signaler(0.55 + 0.1 * k, nom)
        try:
            sarima[nom] = econ.fit_state_space(frame, train_mask, order=ordre,
                                               seasonal_order=(P, D, Q, s), with_exog=False, nom=nom)
        except Exception:
            sarima[nom] = None
    nom_sarimax = f"SARIMAX({p},0,{q})+SPY(t-1)"
    signaler(0.85, nom_sarimax)
    res_sarimax = econ.fit_state_space(frame, train_mask, order=ordre, seasonal_order=(0, 0, 0, 0),
                                       with_exog=True, nom=nom_sarimax)

    tous = {"naive_zero": econ.naive_zero(frame), "naive_last": econ.naive_last(frame),
            "historical_mean": econ.historical_mean(frame),
            res_arima.nom: res_arima, res_sarimax.nom: res_sarimax}
    tous.update({k: v for k, v in sarima.items() if v is not None})

    signaler(0.95, "Comparatifs de validation et de test")
    comparatifs = {fen: _tableau_fenetre(tous, frame, dec[fen].index) for fen in ("validation", "test")}
    temps = pd.DataFrame([{"modele": n, "estimation_s": r.fit_seconds, "prevision_s": r.predict_seconds,
                           "total_s": r.fit_seconds + r.predict_seconds} for n, r in tous.items()])
    signaler(1.0, "Terminé")
    return {"ordre": ordre, "comparatifs": comparatifs, "temps": temps,
            "duree_s": time.perf_counter() - t0}


def executer_d05(avec_mlp: bool = True,
                 progression: Callable[[float, str], None] | None = None) -> dict:
    """Rejoue la chaîne du notebook D05 (``ml_pipeline.executer``), sans écrire de rapport.

    Retourne un dict : comparatifs {validation, test}, temps (DataFrame), duree_s.
    """
    signaler = progression or (lambda f, t: None)
    t0 = time.perf_counter()
    signaler(0.0, "Sélection sur la validation, ajustement sur l'apprentissage"
             + (" (Ridge, forêt, boosting, MLP)" if avec_mlp else " (sans MLP)"))
    out = ml_pipe.executer(avec_mlp=avec_mlp)
    signaler(1.0, "Terminé")
    temps = ml_pipe.tableau_couts(out.resultats)
    return {"comparatifs": out.comparatifs, "temps": temps, "duree_s": time.perf_counter() - t0}


def comparer_aux_rapports(nouveau: pd.DataFrame, enregistre: pd.DataFrame,
                          tolerance: float = 1e-6) -> pd.DataFrame:
    """Compare un comparatif recalculé au comparatif enregistré, modèle par modèle.

    Seules les métriques sont comparées (les temps de calcul varient d'une
    exécution à l'autre). Retourne un DataFrame : modele, ecart_max (plus
    grand écart absolu sur les métriques), identique (écart ≤ tolerance ; faux
    si le modèle manque d'un côté).
    """
    cols = [c for c in METRIQUES if c in nouveau.columns and c in enregistre.columns]
    a = nouveau.set_index("modele")[cols]
    b = enregistre.set_index("modele")[cols]
    lignes = []
    for modele in b.index.union(a.index, sort=False):
        if modele not in a.index or modele not in b.index:
            lignes.append({"modele": modele, "ecart_max": np.nan, "identique": False})
            continue
        x, y = a.loc[modele].astype(float).to_numpy(), b.loc[modele].astype(float).to_numpy()
        memes_nan = np.isnan(x) == np.isnan(y)
        ecart = float(np.nanmax(np.abs(x - y))) if np.any(~np.isnan(x - y)) else 0.0
        lignes.append({"modele": modele, "ecart_max": ecart,
                       "identique": bool(memes_nan.all() and ecart <= tolerance)})
    return pd.DataFrame(lignes)
