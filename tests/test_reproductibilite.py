"""Tests D09 : graines, empreintes, environnement, reconstruction (src/reproductibilite.py).

Ce qu'ils garantissent
----------------------
- la graine du projet vient de configs/frozen.yaml et rend numpy et random reproductibles ;
- aucune source d'aléa du code de src/ n'est laissée sans graine (lecture statique) ;
- l'empreinte SHA-256 ne dépend pas des fins de ligne (CRLF/LF) et détecte un seul octet changé ;
- le manifeste détecte un fichier modifié, absent ou ajouté sans trace, et ignore les durées mesurées ;
- le dépôt est conforme à son manifeste enregistré (ignoré tant que le manifeste n'existe pas) ;
- toutes les dépendances de requirements.txt sont figées à une version exacte ;
- la comparaison d'environnement signale un écart et une absence ;
- la reconstruction compare les CSV avec une tolérance, refuse un notebook inconnu et ne
  modifie jamais le dépôt d'origine ;
- aucun secret n'est versionné : .env est ignoré, .env.example ne contient aucune clé, et le
  dépôt ne contient aucun motif de clé ou de mot de passe ;
- le guide utilisateur donne l'installation, le lancement et les tests.
"""

import ast
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import reproductibilite as R

RACINE = Path(__file__).resolve().parent.parent


def _arbre_minimal(tmp_path: Path) -> Path:
    """Petit dépôt factice couvrant chaque famille de fichiers suivis."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "dia_spy_2026-01-01.parquet").write_bytes(b"PAR1-donnees")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "frozen.yaml").write_text("seed: 42\n", encoding="utf-8")
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "params.json").write_text('{"a": 1}\n', encoding="utf-8")
    (tmp_path / "reports" / "d03").mkdir(parents=True)
    (tmp_path / "reports" / "d03" / "comparatif.csv").write_text("modele,rmse\nA,1.0\n", encoding="utf-8")
    (tmp_path / "reports" / "d03" / "temps_calcul.csv").write_text("modele,s\nA,0.5\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("numpy==2.4.2\n", encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------
# Graines
# ---------------------------------------------------------------------------

def test_la_graine_vient_de_frozen_yaml():
    cfg = yaml.safe_load((RACINE / "configs" / "frozen.yaml").read_text(encoding="utf-8"))
    assert R.graine() == int(cfg["seed"]) == 42


def test_fixer_graines_rend_numpy_et_random_reproductibles():
    R.fixer_graines()
    a = (np.random.rand(5), random.random())
    R.fixer_graines()
    b = (np.random.rand(5), random.random())
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    R.fixer_graines(7)
    c = np.random.rand(5)
    assert not np.array_equal(a[0], c)


def test_aucune_source_d_alea_sans_graine_dans_src():
    """Lecture statique : modèles à aléa et générateurs numpy reçoivent toujours une graine."""
    modeles = {"RandomForestRegressor", "GradientBoostingRegressor", "RandomForestClassifier",
               "GradientBoostingClassifier", "ExtraTreesRegressor"}
    sans_graine = []
    for fichier in sorted((RACINE / "src").rglob("*.py")):
        arbre = ast.parse(fichier.read_text(encoding="utf-8"))
        for noeud in ast.walk(arbre):
            if not isinstance(noeud, ast.Call):
                continue
            f = noeud.func
            nom = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            mots = {k.arg for k in noeud.keywords}
            if nom in modeles and "random_state" not in mots:
                sans_graine.append(f"{fichier.name}:{noeud.lineno} {nom} sans random_state")
            if nom == "default_rng" and not noeud.args and "seed" not in mots:
                sans_graine.append(f"{fichier.name}:{noeud.lineno} default_rng() sans graine")
    assert not sans_graine, "\n".join(sans_graine)


# ---------------------------------------------------------------------------
# Empreintes
# ---------------------------------------------------------------------------

def test_l_empreinte_ignore_les_fins_de_ligne_des_fichiers_texte(tmp_path):
    lf, crlf = tmp_path / "a.csv", tmp_path / "b.csv"
    lf.write_bytes(b"x,y\n1,2\n")
    crlf.write_bytes(b"x,y\r\n1,2\r\n")
    assert R.sha256_fichier(lf) == R.sha256_fichier(crlf)


def test_l_empreinte_d_un_fichier_binaire_ne_normalise_rien(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    a.write_bytes(b"\x00\n\x01")
    b.write_bytes(b"\x00\r\n\x01")
    assert R.sha256_fichier(a) != R.sha256_fichier(b)


def test_un_seul_octet_change_l_empreinte(tmp_path):
    f = tmp_path / "donnees.parquet"
    f.write_bytes(b"abcdef")
    avant = R.sha256_fichier(f)
    f.write_bytes(b"abcdeg")
    assert R.sha256_fichier(f) != avant


# ---------------------------------------------------------------------------
# Manifeste
# ---------------------------------------------------------------------------

def test_les_durees_mesurees_sont_hors_manifeste(tmp_path):
    racine = _arbre_minimal(tmp_path)
    suivis = R.fichiers_suivis(racine)
    assert "reports/d03/comparatif.csv" in suivis
    assert "data/dia_spy_2026-01-01.parquet" in suivis
    assert "models/params.json" in suivis
    assert "reports/d03/temps_calcul.csv" not in suivis


def test_le_manifeste_est_conforme_juste_apres_sa_creation(tmp_path):
    racine = _arbre_minimal(tmp_path)
    chemin = R.ecrire_manifeste(R.construire_manifeste(racine), tmp_path / "manifeste.json")
    cadre = R.verifier(chemin, racine)
    assert set(cadre["statut"]) == {"ok"}
    assert len(cadre) == len(R.fichiers_suivis(racine))
    contenu = json.loads(chemin.read_text(encoding="utf-8"))
    assert contenu["graine"] == 42 and contenu["version"] == R.VERSION_MANIFESTE


def test_verifier_detecte_un_fichier_modifie_absent_ou_non_liste(tmp_path):
    racine = _arbre_minimal(tmp_path)
    chemin = R.ecrire_manifeste(R.construire_manifeste(racine), tmp_path / "manifeste.json")
    (racine / "reports" / "d03" / "comparatif.csv").write_text("modele,rmse\nA,1.1\n", encoding="utf-8")
    (racine / "models" / "params.json").unlink()
    (racine / "reports" / "d03" / "nouveau.csv").write_text("a\n1\n", encoding="utf-8")
    etat = dict(zip(R.verifier(chemin, racine)["fichier"], R.verifier(chemin, racine)["statut"]))
    assert etat["reports/d03/comparatif.csv"] == "modifie"
    assert etat["models/params.json"] == "absent"
    assert etat["reports/d03/nouveau.csv"] == "non_liste"
    assert etat["data/dia_spy_2026-01-01.parquet"] == "ok"


def test_verifier_sans_manifeste_leve_filenotfound(tmp_path):
    with pytest.raises(FileNotFoundError):
        R.verifier(tmp_path / "absent.json", _arbre_minimal(tmp_path))


def test_le_depot_est_conforme_a_son_manifeste():
    if not R.MANIFESTE.exists():
        pytest.skip("reports/d09/manifeste.json pas encore créé : python -m src.reproductibilite manifeste")
    anomalies = R.verifier()
    anomalies = anomalies[anomalies["statut"] != "ok"]
    assert anomalies.empty, "\n" + anomalies[["fichier", "statut"]].to_string(index=False)


def test_la_commande_manifeste_refuse_d_ecraser_sans_maj(tmp_path, monkeypatch):
    racine = _arbre_minimal(tmp_path)
    monkeypatch.setattr(R, "RACINE", racine)
    monkeypatch.setattr(R, "DOSSIER", racine / "reports" / "d09")
    monkeypatch.setattr(R, "MANIFESTE", racine / "reports" / "d09" / "manifeste.json")
    assert R.main(["manifeste"]) == 0
    assert R.MANIFESTE.exists()
    assert R.main(["manifeste"]) == 1
    assert R.main(["manifeste", "--maj"]) == 0
    assert R.main(["verifier"]) == 0
    (racine / "models" / "params.json").write_text('{"a": 2}\n', encoding="utf-8")
    assert R.main(["verifier"]) == 1


# ---------------------------------------------------------------------------
# Environnement
# ---------------------------------------------------------------------------

def test_toutes_les_dependances_sont_figees_a_une_version_exacte():
    lignes = [l.strip() for l in (RACINE / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    paquets = [l for l in lignes if l and not l.startswith("#")]
    assert paquets, "requirements.txt ne liste aucun paquet"
    non_figes = [l for l in paquets if "==" not in l]
    assert not non_figes, f"Versions non figées : {non_figes}"


def test_requirements_annonce_la_version_de_python_et_celle_de_torch():
    assert R._python_reference() is not None
    assert "torch" in R._paquets_requis()


def test_environnement_distingue_ok_ecart_et_absent(monkeypatch):
    monkeypatch.setattr(R, "_paquets_requis", lambda: {"a": "1.0", "b": "2.0", "c": "3.0"})
    installes = {"a": "1.0", "b": "2.1", "c": None}
    monkeypatch.setattr(R, "_version_installee", lambda nom: installes[nom])
    cadre = R.environnement().set_index("paquet")
    assert cadre.loc["a", "statut"] == "ok"
    assert cadre.loc["b", "statut"] == "ecart"
    assert cadre.loc["c", "statut"] == "absent"


def test_environnement_ignore_l_etiquette_locale_de_la_roue_pytorch(monkeypatch):
    monkeypatch.setattr(R, "_paquets_requis", lambda: {"torch": "2.15.0"})
    monkeypatch.setattr(R, "_version_installee", lambda nom: "2.15.0+cpu")
    assert R.environnement().set_index("paquet").loc["torch", "statut"] == "ok"
    monkeypatch.setattr(R, "_version_installee", lambda nom: "2.14.0+cpu")
    assert R.environnement().set_index("paquet").loc["torch", "statut"] == "ecart"


def test_environnement_strict_echoue_sur_un_ecart(monkeypatch):
    monkeypatch.setattr(R, "_paquets_requis", lambda: {"a": "1.0"})
    monkeypatch.setattr(R, "_version_installee", lambda nom: "9.9")
    assert R.main(["environnement"]) == 0
    assert R.main(["environnement", "--strict"]) == 1


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def test_comparer_csv_distingue_identique_tolerable_et_different(tmp_path):
    ref = tmp_path / "ref.csv"
    ref.write_text("modele,rmse\nA,1.0\nB,2.0\n", encoding="utf-8")
    memes = tmp_path / "memes.csv"
    memes.write_text("modele,rmse\nA,1.0\nB,2.0\n", encoding="utf-8")
    proche = tmp_path / "proche.csv"
    proche.write_text("modele,rmse\nA,1.00000001\nB,2.0\n", encoding="utf-8")
    loin = tmp_path / "loin.csv"
    loin.write_text("modele,rmse\nA,1.5\nB,2.0\n", encoding="utf-8")
    autre_texte = tmp_path / "texte.csv"
    autre_texte.write_text("modele,rmse\nZ,1.0\nB,2.0\n", encoding="utf-8")
    autre_forme = tmp_path / "forme.csv"
    autre_forme.write_text("modele,rmse\nA,1.0\n", encoding="utf-8")
    assert R.comparer_csv(ref, memes) == ("identique", 0.0, "")
    statut, ecart, colonne = R.comparer_csv(ref, proche)
    assert statut == "tolerable" and 0 < ecart < 1e-6 and colonne == "rmse"
    assert R.comparer_csv(ref, loin)[0] == "different"
    assert R.comparer_csv(ref, autre_texte)[0] == "different"
    assert R.comparer_csv(ref, autre_forme)[0] == "different"


def test_comparer_csv_traite_deux_nan_au_meme_endroit_comme_egaux(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("x,y\n1.0,\n2.0,3.0\n", encoding="utf-8")
    b.write_text("x,y\n1.0,\n2.0000000001,3.0\n", encoding="utf-8")
    assert R.comparer_csv(a, b)[0] == "tolerable"


def test_reconstruire_refuse_un_notebook_inconnu():
    with pytest.raises(ValueError):
        R.reconstruire(["99"])


def test_reconstruire_rejoue_dans_une_copie_sans_toucher_au_depot(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("nbconvert")
    pytest.importorskip("ipykernel")
    racine = _arbre_minimal(tmp_path / "depot")
    (racine / "reports" / "d02").mkdir()
    (racine / "reports" / "d02" / "rapport.csv").write_text("x\n1.0\n2.0\n", encoding="utf-8")
    (racine / "notebooks").mkdir()
    code = (
        "import os, pandas as pd\n"
        "pd.DataFrame({'x': [1.0, 2.0]}).to_csv('../reports/d02/rapport.csv', index=False)\n"
        "pd.DataFrame({'demo': [os.environ.get('DEMO_MODE')]}).to_csv('../reports/d02/env.csv', index=False)\n"
    )
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code)])
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.write(nb, racine / "notebooks" / "02_donnees_audit.ipynb")
    (racine / "reports" / "d02" / "env.csv").write_text("demo\n1\n", encoding="utf-8")
    avant = {p.relative_to(racine): p.read_bytes() for p in racine.rglob("*") if p.is_file()}

    cadre = R.reconstruire(["02"], racine=racine, afficher=lambda *_: None)

    etat = dict(zip(cadre["fichier"], cadre["statut"]))
    assert etat["(exécution)"] == "ok"
    assert etat["reports/d02/rapport.csv"] == "identique"
    assert etat["reports/d02/env.csv"] == "identique"    # DEMO_MODE=1 était posé pour le notebook
    apres = {p.relative_to(racine): p.read_bytes() for p in racine.rglob("*") if p.is_file()}
    assert apres == avant                                # ni notebook exécuté, ni rapport réécrit


# ---------------------------------------------------------------------------
# Sécurité et guide utilisateur
# ---------------------------------------------------------------------------

DOSSIERS_IGNORES = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                    "Claude outputs", "node_modules"}
SUFFIXES_TEXTE = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ipynb", ".example", ""}
MOTIFS_SECRETS = {
    "clé AWS": re.compile(r"AKIA[0-9A-Z]{16}"),
    "clé Alpaca": re.compile(r"\bPK[A-Z0-9]{18}\b"),
    "clé de type sk-": re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    "jeton GitHub": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "clé privée": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "affectation d'un secret": re.compile(
        r"(?i)\b(api[_-]?key|api[_-]?secret|secret[_-]?key|password|passwd|access[_-]?token)\b"
        r"\s*[=:]\s*['\"]?[A-Za-z0-9/+_\-]{16,}"),
}


def _fichiers_texte_du_depot():
    for chemin in sorted(RACINE.rglob("*")):
        if not chemin.is_file() or DOSSIERS_IGNORES & set(chemin.relative_to(RACINE).parts):
            continue
        if chemin.name in (".env",) or chemin.suffix.lower() not in SUFFIXES_TEXTE:
            continue
        yield chemin


def test_env_est_ignore_et_l_exemple_ne_contient_aucune_cle():
    ignore = (RACINE / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in [l.strip() for l in ignore], ".env doit figurer dans .gitignore"
    exemple = RACINE / ".env.example"
    assert exemple.exists(), ".env.example manquant"
    affectations = [l.strip() for l in exemple.read_text(encoding="utf-8").splitlines()
                    if l.strip() and not l.strip().startswith("#")]
    assert affectations == ["DEMO_MODE=1"], f"Seule DEMO_MODE=1 est attendue, trouvé : {affectations}"


def test_aucun_secret_dans_les_fichiers_du_depot():
    trouvailles = []
    for chemin in _fichiers_texte_du_depot():
        texte = chemin.read_text(encoding="utf-8", errors="ignore")
        for nom, motif in MOTIFS_SECRETS.items():
            for m in motif.finditer(texte):
                trouvailles.append(f"{chemin.relative_to(RACINE).as_posix()} : {nom}")
                break
    assert not trouvailles, "Secrets possibles :\n" + "\n".join(trouvailles)


def test_le_guide_utilisateur_donne_installation_lancement_et_tests():
    guide = (RACINE / "GUIDE_UTILISATEUR.md").read_text(encoding="utf-8")
    for attendu in ("pip install -r requirements.txt", "streamlit run app.py", "DEMO_MODE",
                    "python -m pytest", "src.reproductibilite", "src.paper_trading jour", ".env.example"):
        assert attendu in guide, f"Le guide ne mentionne pas : {attendu}"
