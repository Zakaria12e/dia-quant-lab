"""D09 — Reproductibilité : graines, empreintes, environnement, reconstruction.

Quatre garanties, chacune vérifiable par une commande :

1. **Graines.** Une seule graine (``seed`` de ``configs/frozen.yaml``) pour toutes
   les sources d'aléa ; ``fixer_graines`` la pose partout (random, numpy, PyTorch).
2. **Intégrité.** ``reports/d09/manifeste.json`` enregistre l'empreinte SHA-256 des
   données, de la configuration, des modèles gelés et des rapports D02-D06.
   ``verifier`` détecte tout fichier modifié, absent ou ajouté sans trace.
3. **Environnement.** ``environnement`` compare les paquets installés aux versions
   exactes de ``requirements.txt`` et dit lesquelles divergent.
4. **Reconstruction.** ``reconstruire`` rejoue les notebooks 02 à 06 dans une COPIE
   du dépôt (rien n'est écrasé) et compare chaque CSV produit à celui du dépôt.

Commandes (depuis la racine du dépôt) ::

    python -m src.reproductibilite environnement [--strict]
    python -m src.reproductibilite manifeste [--maj]
    python -m src.reproductibilite verifier
    python -m src.reproductibilite reconstruire [--notebooks 02 03 ...]

Les empreintes des fichiers texte (csv, json, yaml, py, md, txt) ignorent la
différence de fin de ligne (CRLF sous Windows, LF sous Linux) : une même version
du dépôt donne la même empreinte partout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "reports" / "d09"
MANIFESTE = DOSSIER / "manifeste.json"
RECONSTRUCTION = DOSSIER / "reconstruction.csv"
CONFIG = RACINE / "configs" / "frozen.yaml"
REQUIREMENTS = RACINE / "requirements.txt"

VERSION_MANIFESTE = 1
EXTENSIONS_TEXTE = {".csv", ".json", ".yaml", ".yml", ".txt", ".md", ".py", ".toml", ".cfg"}
# Fichiers dont le contenu change à chaque exécution (durées mesurées) : hors manifeste
# et hors comparaison de reconstruction.
VOLATILS = re.compile(r"^temps_calcul.*\.csv$")
CHAMPS_HORODATAGE = {"date_gel", "genere_le_utc"}

# Notebook -> (fichier, dossiers de sortie comparés)
NOTEBOOKS = {
    "02": ("02_donnees_audit.ipynb", ["reports/d02"]),
    "03": ("03_econometrie_moyenne.ipynb", ["reports/d03"]),
    "04": ("04_risque.ipynb", ["reports/d04"]),
    "05": ("05_ml_dl.ipynb", ["reports/d05"]),
    "06": ("06_strategie_backtest.ipynb", ["reports/d06", "models"]),
}


# ---------------------------------------------------------------------------
# 1. Graines
# ---------------------------------------------------------------------------

def graine(config: dict | None = None) -> int:
    """Graine unique du projet (``seed`` de frozen.yaml)."""
    if config is None:
        with open(CONFIG, encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    return int(config["seed"])


def fixer_graines(seed: int | None = None) -> int:
    """Pose la graine dans random, numpy et, s'il est installé, PyTorch.

    PyTorch est optionnel : son absence n'est pas une erreur. Retourne la graine.
    ``PYTHONHASHSEED`` ne peut pas être changé dans un processus déjà lancé ;
    ``reconstruire`` le fixe pour les processus qu'il démarre.
    """
    seed = graine() if seed is None else int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return seed
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)
    return seed


# ---------------------------------------------------------------------------
# 2. Empreintes et manifeste
# ---------------------------------------------------------------------------

def sha256_fichier(chemin: Path | str) -> str:
    """SHA-256 d'un fichier ; fins de ligne normalisées pour les fichiers texte."""
    chemin = Path(chemin)
    octets = chemin.read_bytes()
    if chemin.suffix.lower() in EXTENSIONS_TEXTE:
        octets = octets.replace(b"\r\n", b"\n")
    return hashlib.sha256(octets).hexdigest()


def fichiers_suivis(racine: Path | str | None = None) -> list[str]:
    """Chemins relatifs (séparateur ``/``) des fichiers couverts par le manifeste.

    Données (snapshots), configuration, modèles gelés, ``requirements.txt`` et
    CSV des rapports D02-D06 hors durées mesurées. Les données du paper trading
    (``data/paper``) et le registre D08 ont leurs propres empreintes ; ils ne
    figurent pas ici.
    """
    racine = Path(racine) if racine is not None else RACINE
    motifs = ["data/dia_spy_*.parquet", "configs/*.yaml", "models/*", "requirements.txt"]
    suivis = []
    for motif in motifs:
        suivis += [p for p in racine.glob(motif) if p.is_file() and not p.name.startswith(".")]
    for d in sorted((racine / "reports").glob("d0[2-6]")):
        suivis += [p for p in d.rglob("*.csv") if not VOLATILS.match(p.name)]
    return sorted({p.relative_to(racine).as_posix() for p in suivis})


def _paquets_requis() -> dict[str, str]:
    """Paquets figés de requirements.txt : {nom: version}."""
    requis = {}
    for ligne in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([A-Za-z0-9_.+\-]+)\s*(#.*)?$", ligne.strip())
        if m:
            requis[m.group(1)] = m.group(2)
    # PyTorch est installé à part (roue CPU) : sa version figée est dans un commentaire.
    m = re.search(r"\btorch==([0-9][A-Za-z0-9_.+]*)", REQUIREMENTS.read_text(encoding="utf-8"))
    if m:
        requis["torch"] = m.group(1)
    return requis


def _python_reference() -> str | None:
    """Version de Python annoncée dans l'en-tête de requirements.txt (ex. ``3.14``)."""
    m = re.search(r"Python (\d+\.\d+(?:\.\d+)?)", REQUIREMENTS.read_text(encoding="utf-8"))
    return m.group(1) if m else None


def _version_installee(nom: str) -> str | None:
    try:
        return metadata.version(nom)
    except metadata.PackageNotFoundError:
        return None


def environnement() -> pd.DataFrame:
    """Compare les versions installées à celles de requirements.txt.

    Colonnes : paquet, requis, installe, statut (``ok`` / ``ecart`` / ``absent``).
    La première ligne, ``python``, compare la version mineure (``3.14.0`` annoncé :
    toute version 3.14.x convient, les correctifs ne changent pas les résultats).
    """
    lignes = []
    ref = _python_reference()
    courant = platform.python_version()
    if ref:
        mineure = lambda v: ".".join(v.split(".")[:2])
        lignes.append({"paquet": "python", "requis": ref, "installe": courant,
                       "statut": "ok" if mineure(courant) == mineure(ref) else "ecart"})
    for nom, requis in _paquets_requis().items():
        installe = _version_installee(nom)
        # « 2.15.0+cpu » est la version 2.15.0 (étiquette locale de la roue CPU de PyTorch).
        base = None if installe is None else installe.split("+")[0]
        statut = "absent" if installe is None else ("ok" if base == requis else "ecart")
        lignes.append({"paquet": nom, "requis": requis, "installe": installe, "statut": statut})
    return pd.DataFrame(lignes, columns=["paquet", "requis", "installe", "statut"])


def construire_manifeste(racine: Path | str | None = None) -> dict:
    """Manifeste : empreintes des fichiers suivis + environnement qui les a produits."""
    racine = Path(racine) if racine is not None else RACINE
    fichiers = {}
    for rel in fichiers_suivis(racine):
        chemin = racine / rel
        fichiers[rel] = {"sha256": sha256_fichier(chemin), "octets": chemin.stat().st_size}
    return {
        "version": VERSION_MANIFESTE,
        "genere_le_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "graine": graine(),
        "environnement": {
            "python": platform.python_version(),
            "systeme": platform.platform(),
            "paquets": {n: _version_installee(n) for n in _paquets_requis()},
        },
        "fichiers": fichiers,
    }


def ecrire_manifeste(manifeste: dict, chemin: Path | str | None = None) -> Path:
    chemin = Path(chemin) if chemin is not None else MANIFESTE
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(manifeste, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                      encoding="utf-8", newline="\n")
    return chemin


def verifier(chemin_manifeste: Path | str | None = None,
             racine: Path | str | None = None) -> pd.DataFrame:
    """Compare l'état du dépôt au manifeste enregistré.

    Colonnes : fichier, statut, attendu, observe. Statuts : ``ok``, ``modifie``
    (empreinte différente), ``absent`` (listé mais introuvable), ``non_liste``
    (présent mais absent du manifeste). Lève FileNotFoundError sans manifeste.
    """
    racine = Path(racine) if racine is not None else RACINE
    chemin = Path(chemin_manifeste) if chemin_manifeste is not None else MANIFESTE
    if not chemin.exists():
        raise FileNotFoundError(
            f"Manifeste introuvable ({chemin}). Le créer : python -m src.reproductibilite manifeste")
    attendu = json.loads(chemin.read_text(encoding="utf-8"))["fichiers"]
    lignes = []
    for rel, info in attendu.items():
        fichier = racine / rel
        if not fichier.exists():
            lignes.append({"fichier": rel, "statut": "absent", "attendu": info["sha256"], "observe": None})
            continue
        observe = sha256_fichier(fichier)
        lignes.append({"fichier": rel, "statut": "ok" if observe == info["sha256"] else "modifie",
                       "attendu": info["sha256"], "observe": observe})
    for rel in sorted(set(fichiers_suivis(racine)) - set(attendu)):
        lignes.append({"fichier": rel, "statut": "non_liste", "attendu": None,
                       "observe": sha256_fichier(racine / rel)})
    return pd.DataFrame(lignes, columns=["fichier", "statut", "attendu", "observe"])


# ---------------------------------------------------------------------------
# 3. Reconstruction
# ---------------------------------------------------------------------------

def comparer_csv(reference: Path | str, nouveau: Path | str,
                 tolerance: float = 1e-4) -> tuple[str, float, str]:
    """Compare deux CSV. Retourne (statut, écart numérique maximal, colonne la plus écartée).

    ``identique``  : mêmes valeurs au bit près ;
    ``tolerable``  : mêmes colonnes et lignes, textes égaux, nombres à ``tolerance`` près
                     (absolue + relative) ;
    ``different``  : forme, colonnes, texte ou nombres différents.
    """
    a, b = pd.read_csv(reference), pd.read_csv(nouveau)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return "different", float("nan"), "(forme ou colonnes)"
    if a.equals(b):
        return "identique", 0.0, ""
    ecart, pire, hors = 0.0, "", None
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            if not np.array_equal(np.isnan(xv), np.isnan(yv)):
                return "different", float("nan"), col
            ok = ~np.isnan(xv)
            if ok.any():
                d = np.abs(xv[ok] - yv[ok])
                if d.max() > ecart:
                    ecart, pire = float(d.max()), col
                if hors is None and np.any(d > tolerance + tolerance * np.abs(yv[ok])):
                    hors = col
        elif not x.astype(str).equals(y.astype(str)):
            return "different", float("nan"), col
    if hors is not None:
        return "different", ecart, hors
    return "tolerable", ecart, pire


def _json_stable(chemin: Path) -> dict:
    """JSON sans les champs d'horodatage (``date_gel``) qui changent à chaque exécution."""
    contenu = json.loads(Path(chemin).read_text(encoding="utf-8"))
    return {k: v for k, v in contenu.items() if k not in CHAMPS_HORODATAGE}


def _ignorer(racine: Path):
    exclus = {".git", "venv", ".venv", "env", "__pycache__", ".pytest_cache", ".ipynb_checkpoints"}

    def fonction(dossier, noms):
        rel = Path(dossier).resolve().relative_to(racine).as_posix()
        sortie = {n for n in noms if n in exclus}
        if rel == "data" and "paper" in noms:
            sortie.add("paper")
        if rel == "reports" and "d08" in noms:
            sortie.add("d08")
        if rel == "." and ".env" in noms:
            sortie.add(".env")
        return sortie
    return fonction


def reconstruire(notebooks: list[str] | None = None, tolerance: float = 1e-4,
                 delai_s: int = 3600, racine: Path | str | None = None,
                 afficher=print) -> pd.DataFrame:
    """Rejoue des notebooks dans une copie du dépôt et compare leurs CSV aux rapports.

    ``notebooks`` : numéros parmi 02..06 (tous par défaut). Le dépôt n'est jamais
    modifié : la copie, y compris ``models/`` que le notebook 06 réécrit, est
    supprimée à la fin. Le réseau est coupé (``DEMO_MODE=1``).
    Retourne un DataFrame : notebook, fichier, statut, ecart_max, colonne, duree_s.
    """
    racine = (Path(racine) if racine is not None else RACINE).resolve()
    choix = notebooks or list(NOTEBOOKS)
    inconnus = [n for n in choix if n not in NOTEBOOKS]
    if inconnus:
        raise ValueError(f"Notebook(s) inconnu(s) : {inconnus}. Choix : {list(NOTEBOOKS)}")
    env = {**os.environ, "DEMO_MODE": "1", "PYTHONHASHSEED": str(graine()), "PYTHONUTF8": "1",
           "MPLBACKEND": "Agg"}
    lignes = []
    with tempfile.TemporaryDirectory(prefix="b09_reconstruction_") as tmp:
        copie = Path(tmp) / "PROJECT"
        shutil.copytree(racine, copie, ignore=_ignorer(racine))
        for num in choix:
            nom, sorties = NOTEBOOKS[num]
            afficher(f"Notebook {num} : exécution de {nom} ...")
            t0 = time.perf_counter()
            try:
                res = subprocess.run(
                    [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                     f"--ExecutePreprocessor.timeout={delai_s}", nom],
                    cwd=copie / "notebooks", env=env, capture_output=True, text=True,
                    timeout=delai_s + 120)
                etat, detail = ("ok", "") if res.returncode == 0 else ("echec", res.stderr[-600:])
            except subprocess.TimeoutExpired:
                etat, detail = "delai", f"plus de {delai_s} s"
            duree = time.perf_counter() - t0
            lignes.append({"notebook": num, "fichier": "(exécution)", "statut": etat,
                           "ecart_max": float("nan"), "colonne": "", "duree_s": round(duree, 1)})
            if etat != "ok":
                afficher(f"  {etat} : {detail}")
                continue
            for sortie in sorties:
                for ref in sorted((racine / sortie).rglob("*")):
                    if not ref.is_file() or VOLATILS.match(ref.name):
                        continue
                    rel = ref.relative_to(racine).as_posix()
                    nouveau = copie / rel
                    colonne = ""
                    if ref.suffix == ".csv":
                        statut, ecart, colonne = (comparer_csv(ref, nouveau, tolerance) if nouveau.exists()
                                                  else ("absent", float("nan"), ""))
                    elif ref.suffix == ".json":
                        statut = ("absent" if not nouveau.exists() else
                                  "identique" if _json_stable(ref) == _json_stable(nouveau)
                                  else "different")
                        ecart = float("nan")
                    else:
                        continue
                    lignes.append({"notebook": num, "fichier": rel, "statut": statut,
                                   "ecart_max": ecart, "colonne": colonne, "duree_s": float("nan")})
    return pd.DataFrame(lignes, columns=["notebook", "fichier", "statut", "ecart_max", "colonne", "duree_s"])


# ---------------------------------------------------------------------------
# Ligne de commande
# ---------------------------------------------------------------------------

def _afficher(cadre: pd.DataFrame, colonnes: list[str] | None = None) -> None:
    with pd.option_context("display.max_rows", None, "display.width", 200,
                           "display.max_colwidth", 70):
        print((cadre[colonnes] if colonnes else cadre).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.reproductibilite", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_env = sub.add_parser("environnement", help="Versions installées contre requirements.txt.")
    p_env.add_argument("--strict", action="store_true", help="Code de sortie 1 au moindre écart.")
    p_man = sub.add_parser("manifeste", help="Écrit reports/d09/manifeste.json.")
    p_man.add_argument("--maj", action="store_true", help="Remplace un manifeste existant.")
    sub.add_parser("verifier", help="Compare le dépôt au manifeste (code 1 si écart).")
    p_rec = sub.add_parser("reconstruire", help="Rejoue les notebooks dans une copie et compare.")
    p_rec.add_argument("--notebooks", nargs="+", metavar="NN", help="Ex. 02 03 (tous par défaut).")
    p_rec.add_argument("--tolerance", type=float, default=1e-4)
    a = ap.parse_args(argv)

    if a.cmd == "environnement":
        cadre = environnement()
        _afficher(cadre)
        n = int((cadre["statut"] != "ok").sum())
        print(f"\n{len(cadre) - n} ligne(s) conforme(s), {n} écart(s) ou absence(s).")
        if n:
            print("Un écart ne casse pas forcément les résultats, mais ils ont été produits avec "
                  "les versions de requirements.txt : un arrondi peut varier.")
        return 1 if (n and a.strict) else 0

    if a.cmd == "manifeste":
        if MANIFESTE.exists() and not a.maj:
            print(f"{MANIFESTE.relative_to(RACINE)} existe déjà. Vérifier d'abord (verifier), "
                  "puis --maj pour le remplacer sciemment.")
            return 1
        manifeste = construire_manifeste()
        chemin = ecrire_manifeste(manifeste)
        print(f"{len(manifeste['fichiers'])} fichier(s) enregistré(s) dans {chemin.relative_to(RACINE)}.")
        return 0

    if a.cmd == "verifier":
        try:
            cadre = verifier()
        except FileNotFoundError as e:
            print(e)
            return 1
        anomalies = cadre[cadre["statut"] != "ok"]
        if anomalies.empty:
            print(f"Intégrité confirmée : {len(cadre)} fichier(s) conformes au manifeste.")
            return 0
        _afficher(anomalies, ["fichier", "statut"])
        print(f"\n{len(anomalies)} anomalie(s) sur {len(cadre)} fichier(s).")
        return 1

    if a.cmd == "reconstruire":
        cadre = reconstruire(a.notebooks, a.tolerance)
        DOSSIER.mkdir(parents=True, exist_ok=True)
        cadre.to_csv(RECONSTRUCTION, index=False)
        compte = cadre["statut"].value_counts().to_dict()
        print(f"\nRésultat : {compte}  (détail : {RECONSTRUCTION.relative_to(RACINE)})")
        anomalies = cadre[~cadre["statut"].isin(["ok", "identique", "tolerable"])]
        if len(anomalies):
            _afficher(anomalies, ["notebook", "fichier", "statut", "ecart_max", "colonne"])
        return 1 if len(anomalies) else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
