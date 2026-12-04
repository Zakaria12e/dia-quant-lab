"""Synthèse du projet pour l'accueil de l'application (D07) et état du système.

Ce module ne fait que LIRE ce que les livrables ont produit (snapshot, modèles
gelés de models/, CSV de reports/) et appeler les fonctions existantes de
src/. Il n'importe jamais streamlit : l'application, les notebooks et les
tests obtiennent donc exactement les mêmes chiffres.
"""

from __future__ import annotations

import ast
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from . import data as data_mod
from . import risk as risk_mod
from . import strategy as strat

RACINE = Path(__file__).resolve().parent.parent
MODELES = RACINE / "models"
RAPPORTS = RACINE / "reports"
TESTS = RACINE / "tests"

_RE_SNAPSHOT = re.compile(r"dia_spy_(\d{4}-\d{2}-\d{2})\.parquet$")


# ---------------------------------------------------------------------------
# Snapshot, modèles gelés, environnement
# ---------------------------------------------------------------------------

def date_snapshot(path: str | Path | None = None) -> date:
    """Date d'acquisition d'un snapshot, lue dans son nom (dia_spy_AAAA-MM-JJ.parquet)."""
    p = Path(path) if path is not None else data_mod.latest_snapshot()
    m = _RE_SNAPSHOT.search(p.name)
    if m is None:
        raise ValueError(f"Nom de snapshot inattendu : {p.name}")
    return date.fromisoformat(m.group(1))


def fichier_modele_prevision(source: str | None = None) -> Path:
    """Chemin du modèle de prévision gelé de la source (défaut : source retenue)."""
    if source is None:
        with open(strat.PARAMS_PATH, encoding="utf-8") as fh:
            source = json.load(fh)["source_retenue"]
    return MODELES / f"prevision_{strat._cle_source(source)}.joblib"


def pytorch_disponible() -> bool:
    """Vrai si PyTorch s'importe (une installation CUDA cassée compte comme absente)."""
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def modeles_geles() -> pd.DataFrame:
    """Modèles gelés attendus dans models/ : présence et date de gel ou d'estimation.

    Retourne un DataFrame (modele, fichier, present, date_gel).
    """
    lignes = []
    for libelle, chemin, cle in (
        ("Risque (D04)", MODELES / "risk_params.json", "date_estimation"),
        ("Stratégie (D06)", strat.PARAMS_PATH, "date_gel"),
    ):
        date_gel = None
        if chemin.exists():
            with open(chemin, encoding="utf-8") as fh:
                date_gel = json.load(fh).get(cle)
        lignes.append({"modele": libelle, "fichier": f"models/{chemin.name}",
                       "present": chemin.exists(), "date_gel": date_gel})
    chemin = fichier_modele_prevision() if strat.PARAMS_PATH.exists() else MODELES / "prevision_foret.joblib"
    date_gel = None
    if chemin.exists():
        import joblib
        date_gel = joblib.load(chemin).get("date_gel")
    lignes.append({"modele": "Prévision de la source retenue (D06)", "fichier": f"models/{chemin.name}",
                   "present": chemin.exists(), "date_gel": date_gel})
    return pd.DataFrame(lignes)


def etat_systeme() -> dict:
    """État du système affiché par l'application.

    Retourne un dict : snapshot (nom du fichier), date_snapshot (acquisition),
    premiere_seance, derniere_seance, seances (dates communes DIA/SPY),
    tickers, modeles (DataFrame de ``modeles_geles``), pytorch (bool).
    """
    chemin = data_mod.latest_snapshot()
    closes = data_mod.load_closes(chemin)
    return {
        "snapshot": chemin.name,
        "date_snapshot": date_snapshot(chemin),
        "premiere_seance": closes.index.min().date(),
        "derniere_seance": closes.index.max().date(),
        "seances": int(len(closes)),
        "tickers": list(closes.columns),
        "modeles": modeles_geles(),
        "pytorch": pytorch_disponible(),
    }


# ---------------------------------------------------------------------------
# Cartes de synthèse de l'accueil
# ---------------------------------------------------------------------------

def meilleur_modele_d05(dossier: str | Path | None = None) -> dict:
    """Modèle ML/DL de D05 choisi sur la VALIDATION (plus petit RMSE), et ses
    résultats de TEST lus dans reports/d05/comparatif_test.csv.

    Le choix se fait sur la validation, comme toute sélection du projet : le
    test n'est qu'une lecture. Retourne un dict : modele, famille, critere,
    rmse_validation_pct, rmse_test_pct, r2_oos_test (fraction),
    r2_oos_test_pct (en %).
    """
    d = Path(dossier) if dossier is not None else RAPPORTS / "d05"
    val = pd.read_csv(d / "comparatif_validation.csv")
    test = pd.read_csv(d / "comparatif_test.csv")
    candidats = val[val["famille"] != "référence"].sort_values("RMSE (%)")
    choix = candidats.iloc[0]
    ligne_test = test[test["modele"] == choix["modele"]].iloc[0]
    return {
        "modele": choix["modele"],
        "famille": choix["famille"],
        "critere": "plus petit RMSE de validation",
        "rmse_validation_pct": float(choix["RMSE (%)"]),
        "rmse_test_pct": float(ligne_test["RMSE (%)"]),
        "r2_oos_test": float(ligne_test["R2_oos"]),
        "r2_oos_test_pct": 100 * float(ligne_test["R2_oos"]),
    }


def risque_demain() -> dict:
    """Risque prévu pour la séance qui suit la dernière clôture du snapshot :
    exactement ``risk.risk_today`` sur ``data.load_closes()`` (comme le notebook D04)."""
    return risk_mod.risk_today(risk_mod.rendements_pct(data_mod.load_closes()))


def sharpe_test(dossier: str | Path | None = None) -> dict:
    """Sharpe net de TEST (coûts de référence) de la stratégie retenue et du
    buy-and-hold, lus dans reports/d06/resultats_nets.csv.

    La source retenue est lue dans models/strategy_params.json. Retourne un
    dict : source, sharpe_strategie, sharpe_buy_and_hold,
    rendement_annuel_strategie_pct, rendement_annuel_buy_and_hold_pct.
    """
    d = Path(dossier) if dossier is not None else RAPPORTS / "d06"
    with open(strat.PARAMS_PATH, encoding="utf-8") as fh:
        source = json.load(fh)["source_retenue"]
    res = pd.read_csv(d / "resultats_nets.csv")
    test = res[(res["fenetre"] == "test") & (res["couts_x"] == 1)].set_index("strategie")
    return {
        "source": source,
        "sharpe_strategie": float(test.at[source, "sharpe"]),
        "sharpe_buy_and_hold": float(test.at["Buy-and-hold", "sharpe"]),
        "rendement_annuel_strategie_pct": float(test.at[source, "rendement_annuel_pct"]),
        "rendement_annuel_buy_and_hold_pct": float(test.at["Buy-and-hold", "rendement_annuel_pct"]),
    }


def _tailles_litterales(arbre: ast.Module) -> dict:
    """Taille des listes, tuples et dictionnaires littéraux affectés au niveau du module (NOM = …)."""
    tailles = {}
    for noeud in arbre.body:
        if isinstance(noeud, ast.Assign) and len(noeud.targets) == 1 and isinstance(noeud.targets[0], ast.Name):
            try:
                valeur = ast.literal_eval(noeud.value)
            except (ValueError, SyntaxError, TypeError):
                continue
            if isinstance(valeur, (list, tuple, dict)):
                tailles[noeud.targets[0].id] = len(valeur)
    return tailles


def _taille(noeud: ast.expr, tailles: dict) -> int | None:
    """Nombre d'éléments de [..], (..), NOM, list(NOM), NOM.items() / keys() / values()."""
    if isinstance(noeud, (ast.List, ast.Tuple)):
        return len(noeud.elts)
    if isinstance(noeud, ast.Name):
        return tailles.get(noeud.id)
    if isinstance(noeud, ast.Call):
        if isinstance(noeud.func, ast.Name) and noeud.func.id in ("list", "tuple") and len(noeud.args) == 1:
            return _taille(noeud.args[0], tailles)
        if (isinstance(noeud.func, ast.Attribute) and noeud.func.attr in ("items", "keys", "values")
                and not noeud.args):
            return _taille(noeud.func.value, tailles)
    return None


def _cas_parametres(decorateur: ast.expr, tailles: dict) -> int:
    """Nombre de cas d'un ``@pytest.mark.parametrize(noms, valeurs)`` (1 pour un autre décorateur).

    Lève ValueError si les valeurs ne sont pas lisibles statiquement : mieux
    vaut une erreur visible qu'un compte faux.
    """
    if not (isinstance(decorateur, ast.Call) and isinstance(decorateur.func, ast.Attribute)
            and decorateur.func.attr == "parametrize" and len(decorateur.args) >= 2):
        return 1
    n = _taille(decorateur.args[1], tailles)
    if n is None:
        raise ValueError(f"Paramétrage illisible statiquement (ligne {decorateur.lineno}).")
    return n


def compter_tests(dossier: str | Path | None = None) -> int:
    """Nombre de tests automatisés, compté sans exécuter pytest.

    Lecture statique des fichiers tests/test_*.py : chaque fonction
    ``test_*`` de premier niveau compte pour 1, multiplié par le nombre de cas
    de ses ``@pytest.mark.parametrize`` (liste littérale, ou nom d'une liste ou
    d'un dictionnaire littéral du module, éventuellement via list(…) / .items()).
    Le résultat est vérifié contre ``pytest --collect-only`` par les tests.
    """
    d = Path(dossier) if dossier is not None else TESTS
    total = 0
    for fichier in sorted(d.glob("test_*.py")):
        arbre = ast.parse(fichier.read_text(encoding="utf-8"))
        tailles = _tailles_litterales(arbre)
        for noeud in arbre.body:
            if isinstance(noeud, ast.FunctionDef) and noeud.name.startswith("test_"):
                cas = 1
                for dec in noeud.decorator_list:
                    cas *= _cas_parametres(dec, tailles)
                total += cas
    return total


def cartes_accueil() -> dict:
    """Les quatre cartes de l'accueil : meilleur modèle D05 (choisi sur la
    validation), risque de la prochaine séance, Sharpe net de test contre le
    buy-and-hold, nombre de tests."""
    return {
        "modele_d05": meilleur_modele_d05(),
        "risque": risque_demain(),
        "sharpe": sharpe_test(),
        "n_tests": compter_tests(),
    }
