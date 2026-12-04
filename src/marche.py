"""Vue Market Data (D07) : séries à afficher, jours extrêmes, provenance, mise à jour contrôlée.

Fonctions sans streamlit, qui renvoient des DataFrames ou des dict. Les
rendements suivent la convention du projet : log, × 100, en % par jour
(``features.log_returns``).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data as data_mod
from .features import log_returns
from .quality import audit

RACINE = Path(__file__).resolve().parent.parent
_CONFIG_PATH = RACINE / "configs" / "frozen.yaml"
README_DONNEES = RACINE / "data" / "README.md"

MODES = {"prix": "Prix ajusté (USD)", "base100": "Base 100", "rendements": "Rendement journalier (% par jour)"}
LIBELLES_FENETRES = {"train": "Apprentissage", "validation": "Validation", "test": "Test"}


def _load_config() -> dict:
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fenetres(config: dict | None = None) -> pd.DataFrame:
    """Fenêtres gelées de frozen.yaml : fenetre, libelle, debut, fin."""
    cfg = config or _load_config()
    return pd.DataFrame([
        {"fenetre": k, "libelle": LIBELLES_FENETRES.get(k, k),
         "debut": pd.Timestamp(a), "fin": pd.Timestamp(b)}
        for k, (a, b) in cfg["windows"].items()
    ])


def serie_affichage(ohlcv: pd.DataFrame, tickers: list[str], debut=None, fin=None,
                    mode: str = "prix") -> pd.DataFrame:
    """Série à tracer, une colonne par ticker, indexée par séance.

    mode :
    - ``"prix"`` : clôture ajustée, en USD ;
    - ``"base100"`` : clôture / clôture de la première séance de la période × 100 ;
    - ``"rendements"`` : 100 × ln(C_t / C_{t−1}), en % par jour ; le rendement de
      la première séance de la période utilise la clôture de la veille.

    ``ohlcv`` : format long (``data.load_ohlcv``). ``debut`` / ``fin`` : bornes incluses.
    """
    if mode not in MODES:
        raise ValueError(f"Mode inconnu : {mode} (attendus : {list(MODES)})")
    larges = ohlcv[ohlcv["ticker"].isin(tickers)].pivot(index="date", columns="ticker", values="close")
    larges = larges[[t for t in tickers if t in larges.columns]].sort_index()
    if mode == "rendements":
        larges = 100 * log_returns(larges)
    debut = pd.Timestamp(debut) if debut is not None else larges.index.min()
    fin = pd.Timestamp(fin) if fin is not None else larges.index.max()
    out = larges.loc[(larges.index >= debut) & (larges.index <= fin)]
    if mode == "base100":
        out = 100 * out / out.iloc[0]
    out = out.dropna(how="all")
    out.columns.name = None
    out.attrs["unite"] = MODES[mode]
    return out


def ohlcv_ticker(ohlcv: pd.DataFrame, ticker: str, debut=None, fin=None) -> pd.DataFrame:
    """OHLCV d'un ticker sur une période, indexé par séance (chandeliers, volume)."""
    g = ohlcv[ohlcv["ticker"] == ticker].set_index("date").sort_index()
    debut = pd.Timestamp(debut) if debut is not None else g.index.min()
    fin = pd.Timestamp(fin) if fin is not None else g.index.max()
    return g.loc[(g.index >= debut) & (g.index <= fin), ["open", "high", "low", "close", "volume"]]


def jours_extremes(ohlcv: pd.DataFrame, k: float = 5.0) -> pd.DataFrame:
    """Séances dont |rendement log| dépasse k écarts-types (même règle que ``quality.audit``).

    L'écart-type est celui de tout le snapshot, par ticker. Retourne un DataFrame
    (ticker, date, rendement_pct, seuil_pct), trié par date. Ces jours sont à
    expliquer (ex. mars 2020), jamais à supprimer.
    """
    lignes = []
    for ticker in sorted(ohlcv["ticker"].unique()):
        g = ohlcv[ohlcv["ticker"] == ticker].sort_values("date")
        r = np.log(g["close"] / g["close"].shift(1))
        seuil = k * r.std()
        masque = r.abs() > seuil
        for d, v in zip(g.loc[masque, "date"], r[masque]):
            lignes.append({"ticker": ticker, "date": pd.Timestamp(d), "rendement_pct": 100 * float(v),
                           "seuil_pct": 100 * float(seuil)})
    out = pd.DataFrame(lignes, columns=["ticker", "date", "rendement_pct", "seuil_pct"])
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def provenance(chemin: str | Path | None = None) -> pd.DataFrame:
    """Tableau « Provenance » de data/README.md : champ, valeur (texte, sans balises Markdown)."""
    texte = Path(chemin or README_DONNEES).read_text(encoding="utf-8")
    bloc = texte.split("## Provenance", 1)[1].split("\n## ", 1)[0]
    lignes = []
    for ligne in bloc.splitlines():
        cellules = [c.strip() for c in ligne.strip().strip("|").split("|")]
        if len(cellules) != 2 or set(cellules[0]) <= {":", "-", " "} or cellules[0] == "Champ":
            continue
        valeur = re.sub(r"[*`]", "", cellules[1])
        lignes.append({"champ": cellules[0], "valeur": valeur})
    return pd.DataFrame(lignes)


def snapshots_disponibles() -> pd.DataFrame:
    """Snapshots datés présents dans data/ : fichier, taille_mo, le plus récent en dernier."""
    fichiers = sorted((RACINE / "data").glob("dia_spy_*.parquet"))
    return pd.DataFrame([{"fichier": f.name, "taille_mo": f.stat().st_size / 1e6} for f in fichiers])


def mettre_a_jour_snapshot() -> dict:
    """Mise à jour contrôlée : télécharge un NOUVEAU snapshot daté puis l'audite aussitôt.

    - Refusée en mode démonstration (``DEMO_MODE=1``) : RuntimeError, aucune requête.
    - Un snapshot existant n'est jamais écrasé (FileExistsError, aucune requête).
    - Les modèles gelés de models/ ne sont PAS ré-entraînés.

    Retourne un dict : chemin (Path), lignes, premiere_seance, derniere_seance,
    audit (DataFrame de ``quality.audit``), anomalies (contrôles avec anomalies).
    """
    chemin = data_mod.download_snapshot()
    ohlcv = data_mod.load_ohlcv(chemin)
    rapport = audit(ohlcv)
    return {
        "chemin": chemin,
        "lignes": int(len(ohlcv)),
        "premiere_seance": ohlcv["date"].min().date(),
        "derniere_seance": ohlcv["date"].max().date(),
        "audit": rapport,
        "anomalies": int((rapport["nb_anomalies"] > 0).sum()),
    }


def resume_qualite(rapport: pd.DataFrame, extremes: pd.DataFrame) -> dict:
    """Synthèse de l'audit pour l'encadré « À retenir » de la vue Market Data.

    ``rapport`` : sortie de ``quality.audit`` ; ``extremes`` : sortie de ``jours_extremes``.
    Retourne un dict : n_controles, n_avec_anomalies, anomalies (liste de
    « contrôle (ticker) : n »), n_jours_extremes (séances distinctes),
    mois_extremes (mois AAAA-MM concernés, triés).
    """
    avec = rapport[rapport["nb_anomalies"] > 0]
    return {
        "n_controles": int(len(rapport)),
        "n_avec_anomalies": int(len(avec)),
        "anomalies": [f"{l['contrôle']} ({l['ticker']}) : {int(l['nb_anomalies'])}" for _, l in avec.iterrows()],
        "n_jours_extremes": int(extremes["date"].nunique()),
        "mois_extremes": sorted(extremes["date"].dt.strftime("%Y-%m").unique().tolist()),
    }
