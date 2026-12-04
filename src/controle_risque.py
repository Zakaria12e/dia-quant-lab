"""Vue Risk Management (D07) : risque prévu contre réalisé, vérification, contraintes d'exposition.

Fonctions sans streamlit. Le risque vient du modèle gelé de D04
(``risk.risk_series`` / ``risk.risk_today`` avec models/risk_params.json) ;
les plafonds de position viennent de la règle de D06 (``strategy.poids_risque``).
Unités : % par jour (σ, VaR, ES), % par an (σ annualisée), USD sur le capital.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import risk_backtest as rb
from . import strategy as strat

RACINE = Path(__file__).resolve().parent.parent
RAPPORTS = RACINE / "reports"


def serie_risque_affichage(r_pct: pd.Series, serie: pd.DataFrame, debut=None, fin=None) -> pd.DataFrame:
    """Risque prévu la veille et rendement réalisé, par séance prévue.

    ``r_pct`` : rendements en % par jour (``risk.rendements_pct``) ;
    ``serie`` : ``risk.risk_series`` (indexée par date cible).
    Seules les séances dont le rendement est déjà connu sont gardées.

    Retourne un DataFrame : date_cible, date_prevision, rendement_pct,
    abs_rendement_pct, sigma_pct, var95_pct, es95_pct, var99_pct, es99_pct,
    violation95, violation99 (1 si r < −VaR, ``risk_backtest.violations``).
    """
    s = serie.copy()
    r = pd.Series(r_pct, dtype=float)
    commun = s.index.intersection(r.index)
    s, r = s.loc[commun], r.loc[commun]
    out = pd.DataFrame({
        "date_cible": commun,
        "date_prevision": pd.to_datetime(s["date_prevision"]).to_numpy(),
        "rendement_pct": r.to_numpy(),
        "abs_rendement_pct": r.abs().to_numpy(),
        **{c: s[c].to_numpy() for c in ("sigma_pct", "var95_pct", "es95_pct", "var99_pct", "es99_pct")},
        "violation95": rb.violations(r, s["var95_pct"]).reindex(commun).to_numpy(),
        "violation99": rb.violations(r, s["var99_pct"]).reindex(commun).to_numpy(),
    })
    if debut is not None:
        out = out[out["date_cible"] >= pd.Timestamp(debut)]
    if fin is not None:
        out = out[out["date_cible"] <= pd.Timestamp(fin)]
    return out.reset_index(drop=True)


def verification(dossier: str | Path | None = None) -> pd.DataFrame:
    """Tableau de vérification de D04 (Kupiec, Christoffersen, Acerbi-Székely), tel qu'enregistré."""
    d = Path(dossier) if dossier is not None else RAPPORTS / "d04"
    return pd.read_csv(d / "verification_var_es.csv")


def modele_gele(modele: dict) -> pd.DataFrame:
    """Paramètres gelés du modèle de risque (``risk.load_risk_model``) : parametre, valeur, role."""
    roles = {"mu": "rendement moyen (% par jour)", "omega": "niveau de base de la variance",
             "alpha[1]": "réaction à un choc", "gamma[1]": "asymétrie (γ < 0 : les baisses pèsent plus)",
             "beta[1]": "mémoire du risque (persistance)", "eta": "épaisseur des queues (petit = krachs fréquents)",
             "lambda": "asymétrie de la loi (λ < 0 : grosses baisses plus fréquentes)", "nu": "degrés de liberté"}
    p = pd.Series(modele["params"], dtype=float)
    return pd.DataFrame({"parametre": p.index, "valeur": p.to_numpy(),
                         "role": [roles.get(k, "") for k in p.index]})


def exposition_actuelle(courbes: pd.DataFrame, source: str, fenetre: str = "test") -> dict:
    """Dernier poids investi de la stratégie dans le backtest (reports/d06/courbe_capital.csv).

    Retourne un dict : date (dernière séance valorisée), w (fraction investie à
    la clôture), valeur_usd, cash_usd, quantite.
    """
    c = courbes[(courbes["strategie"] == source) & (courbes["fenetre"] == fenetre)]
    if c.empty:
        raise KeyError(f"Aucune courbe de capital pour {source} ({fenetre}).")
    d = c.iloc[-1]
    return {"date": pd.Timestamp(d["date"]), "w": float(d["w"]), "valeur_usd": float(d["valeur"]),
            "cash_usd": float(d["cash"]), "quantite": float(d["quantite"])}


def contraintes_exposition(risque: dict, parametres: dict, budget_var95_usd: float) -> dict:
    """Plafonds de position pour la séance prévue par ``risque`` (sortie de ``risk.risk_today``).

    Même calcul que la règle de D06 (``strategy.poids_risque``) :
    - plafond de VaR : min(1, budget / VaR 95 % en USD sur le capital) ;
    - plafond de volatilité : min(1, vol cible / σ prévu), si la source retenue en a une ;
    - poids maximal autorisé = le plus petit des deux, dans [0, 1].

    Retourne un dict : date_cible, var95_usd, budget_var95_usd, poids_max_var,
    vol_cible_pct, poids_max_vol, poids_max.
    """
    sigma, var95 = risque["sigma_pct"], risque["var95_usd"]
    vol_cible = parametres.get("vol_cible_pct")
    return {
        "date_cible": pd.Timestamp(risque["date_cible"]),
        "var95_usd": float(var95),
        "budget_var95_usd": float(budget_var95_usd),
        "poids_max_var": strat.poids_risque(sigma, var95, None, budget_var95_usd),
        "vol_cible_pct": vol_cible,
        "poids_max_vol": strat.poids_risque(sigma, var95, vol_cible, None),
        "poids_max": strat.poids_risque(sigma, var95, vol_cible, budget_var95_usd),
    }


def resume_violations(df: pd.DataFrame, niveau: int) -> dict:
    """Violations de la VaR sur les séances de ``df`` (sortie de ``serie_risque_affichage``).

    Retourne un dict : niveau, jours, violations, taux_pct (observé), attendu_pct (100 − niveau).
    """
    v = df[f"violation{niveau}"]
    return {"niveau": niveau, "jours": int(len(v)), "violations": int(v.sum()),
            "taux_pct": 100 * float(v.mean()) if len(v) else float("nan"),
            "attendu_pct": float(100 - niveau)}
