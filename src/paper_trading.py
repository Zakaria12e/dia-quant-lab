"""Lecture du journal de paper trading (vue 06 de l'application, D07).

Le moteur de paper trading est le livrable D08 : c'est lui qui écrira, séance
après séance, ``reports/d08/journal_paper_trading.csv``. Ce module ne fait que
LIRE ce journal s'il existe. Il n'invente aucune séance : sans journal, il
renvoie None et l'application le dit.

Format attendu du journal (une ligne par séance réelle suivie)
--------------------------------------------------------------
date_seance, date_decision, source, prevision_pct, sens (acheter / vendre /
rien), quantite_echangee, prix_execute, frais_usd, glissement_usd, cash,
quantite, valeur, w, motif. Montants en USD (argent fictif), w dans [0, 1].
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
JOURNAL = RACINE / "reports" / "d08" / "journal_paper_trading.csv"
COLONNES = ["date_seance", "date_decision", "source", "prevision_pct", "sens", "quantite_echangee",
            "prix_execute", "frais_usd", "glissement_usd", "cash", "quantite", "valeur", "w", "motif"]


def charger_journal(chemin: str | Path | None = None) -> pd.DataFrame | None:
    """Journal de paper trading trié par séance, ou None s'il n'existe pas encore.

    Lève ValueError si le fichier existe mais qu'il lui manque des colonnes attendues.
    """
    p = Path(chemin) if chemin is not None else JOURNAL
    if not p.exists():
        return None
    j = pd.read_csv(p, parse_dates=["date_seance", "date_decision"])
    manquantes = [c for c in COLONNES if c not in j.columns]
    if manquantes:
        raise ValueError(f"Journal de paper trading incomplet, colonnes absentes : {manquantes}")
    return j.sort_values("date_seance").reset_index(drop=True)


def etat_portefeuille(journal: pd.DataFrame, capital_initial: float) -> dict:
    """État du portefeuille fictif après la dernière séance du journal.

    Retourne un dict : date, cash, quantite, valeur, w, n_seances, n_ordres
    (séances avec un ordre), performance_pct (valeur / capital initial − 1, en %).
    """
    d = journal.iloc[-1]
    return {
        "date": pd.Timestamp(d["date_seance"]), "cash": float(d["cash"]), "quantite": float(d["quantite"]),
        "valeur": float(d["valeur"]), "w": float(d["w"]), "n_seances": int(len(journal)),
        "n_ordres": int((journal["sens"] != "rien").sum()),
        "performance_pct": 100 * (float(d["valeur"]) / capital_initial - 1),
    }
