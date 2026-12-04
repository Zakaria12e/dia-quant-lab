"""Moteur de backtest D06 : ordres simulés, coûts, journal des trades, métriques.

Ce module est consommé par le notebook D06, par l'application (vue
Backtesting, D07) et par le paper trading (D08). Les fonctions renvoient des
DataFrames ou des dict, sans print ni graphique.

Hypothèses du moteur (écrites une fois, appliquées partout)
-----------------------------------------------------------
- Décision après la clôture t (``strategy.decider``) ; exécution à
  l'OUVERTURE de la séance suivante réelle t+1. Une décision exécutée le jour
  même, ou à une autre date que la séance suivante du calendrier, lève une
  erreur.
- Achat au prix ouverture × (1 + glissement), vente au prix
  ouverture × (1 − glissement) ; frais = frais_pct × montant, où le montant
  est la quantité échangée × prix d'ouverture. Avec 0,05 % + 0,05 %, un
  achat de 10 000 $ coûte 5 $ de frais et 5 $ de glissement.
- Le moteur ne trade QUE lorsque la décision porte un ordre (``ordre`` vrai) :
  entre deux ordres, la quantité détenue ne bouge pas et le poids dérive avec
  les prix (c'est le rôle de la bande de rebalancement).
- La quantité achetée est calculée NETTE des coûts : après l'ordre, la part
  investie vaut exactement w_execute de la valeur du portefeuille, et le cash
  ne devient jamais négatif (pas d'emprunt). Pas de vente à découvert.
- Quantités fractionnaires si ``strategy.fractions_actions`` (sinon arrondi à
  l'action entière inférieure).
- Portefeuille valorisé à la CLÔTURE de chaque séance ; rendements SIMPLES en
  dollars. Le cash n'est pas rémunéré ; le Sharpe utilise
  ``strategy.taux_sans_risque_annuel``.
- Prix ajustés (dividendes et splits) : le dividende est implicitement
  réinvesti, pour la stratégie comme pour le buy-and-hold.
- Chaque fenêtre (validation, test) est un backtest indépendant qui commence
  avec le capital de la config, entièrement en cash.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import strategy as strat

RACINE = Path(__file__).resolve().parent.parent
JOURS_PAR_AN = 252
_TOL = 1e-9

NOM_BUY_AND_HOLD = "Buy-and-hold"
NOM_CASH = "Cash"
NOM_MOYENNE_MOBILE = "Moyenne mobile"


# ---------------------------------------------------------------------------
# Coûts et exécution d'un ordre
# ---------------------------------------------------------------------------

def taux_couts(config: dict | None = None, couts_multiplicateur: float = 1) -> tuple[float, float]:
    """(frais, glissement) en fraction par côté, multipliés par le scénario de coûts."""
    scfg = strat.strategy_config(config)
    m = float(couts_multiplicateur)
    return scfg["frais_pct"] / 100 * m, scfg["glissement_pct"] / 100 * m


def couts_transaction(montant_usd: float, config: dict | None = None,
                      couts_multiplicateur: float = 1) -> dict:
    """Frais et glissement en USD pour un montant échangé (au prix d'ouverture).

    Retourne {frais_usd, glissement_usd, total_usd}.
    """
    f, g = taux_couts(config, couts_multiplicateur)
    montant = abs(float(montant_usd))
    return {"frais_usd": f * montant, "glissement_usd": g * montant,
            "total_usd": (f + g) * montant}


def executer_ordre(cash: float, quantite: float, prix_ouverture: float, w_cible: float,
                   frais: float, glissement: float, fractions: bool = True) -> dict:
    """Exécute à l'ouverture l'ordre qui porte le poids investi à ``w_cible``.

    Soit V = cash + q × o la valeur à l'ouverture et c = frais + glissement.
    Le montant échangé a (en USD au prix d'ouverture, signé) vérifie
    q × o + a = w × (V − |a| × c) : après coûts, la part investie vaut w.
    Achat : a = (w V − q o) / (1 + w c) ; vente : a = (w V − q o) / (1 − w c).
    ``w_cible`` est borné dans [0, 1] (pas de levier, pas de vente à découvert).

    Retourne un dict : cash, quantite (après l'ordre), delta_quantite (signé),
    prix_execute, montant_usd, frais_usd, glissement_usd, w_avant, w_apres.
    """
    o = float(prix_ouverture)
    w = float(np.clip(w_cible, 0.0, 1.0))
    c = frais + glissement
    valeur = cash + quantite * o
    investi = quantite * o
    if w * valeur >= investi:
        a = (w * valeur - investi) / (1 + w * c)
    else:
        a = (w * valeur - investi) / (1 - w * c)
    dq = a / o
    if w == 0.0:
        dq = -quantite                       # sortie complète : on vend tout
    elif not fractions:
        dq = math.floor(dq) if dq > 0 else -math.floor(-dq)
    montant = abs(dq) * o
    if dq > 0:
        prix_exec = o * (1 + glissement)
        cash = cash - dq * prix_exec - frais * montant
    else:
        prix_exec = o * (1 - glissement)
        cash = cash + abs(dq) * prix_exec - frais * montant
    quantite = quantite + dq
    if -_TOL * max(1.0, valeur) < cash < 0:
        cash = 0.0                           # résidu d'arrondi flottant
    if -_TOL < quantite < 0:
        quantite = 0.0
    valeur_apres = cash + quantite * o
    return {
        "cash": cash, "quantite": quantite, "delta_quantite": dq,
        "prix_execute": prix_exec, "montant_usd": montant,
        "frais_usd": frais * montant, "glissement_usd": glissement * montant,
        "w_avant": investi / valeur if valeur > 0 else 0.0,
        "w_apres": quantite * o / valeur_apres if valeur_apres > 0 else 0.0,
    }


def couts_journal(journal: pd.DataFrame, config: dict | None = None,
                  couts_multiplicateur: float = 1) -> dict:
    """Frais et glissement d'une séquence de trades FIXÉE, repricée à un taux de coûts.

    Les montants échangés du journal sont gardés tels quels : seuls les taux
    changent. Doubler les coûts double donc exactement le total. Re-simuler
    avec des coûts doublés donne un total un peu inférieur au double, car les
    quantités sont calculées nettes des coûts et le capital disponible baisse.

    Retourne {frais_usd, glissement_usd, total_usd}.
    """
    montant = float(journal["montant_usd"].abs().sum()) if len(journal) else 0.0
    return couts_transaction(montant, config, couts_multiplicateur)


def _verifier_etat(date, cash: float, quantite: float, w: float) -> None:
    """Invariants d'exposition : cash ≥ 0, quantité ≥ 0, 0 ≤ w ≤ 1."""
    if cash < 0:
        raise ValueError(f"{date.date()} : cash négatif ({cash:.6f} $) — emprunt interdit.")
    if quantite < 0:
        raise ValueError(f"{date.date()} : quantité négative ({quantite:.6f}) — vente à découvert interdite.")
    if not (-_TOL <= w <= 1 + _TOL):
        raise ValueError(f"{date.date()} : poids investi hors de [0, 1] ({w:.6f}).")


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def simuler(decisions: pd.DataFrame, ohlc: pd.DataFrame, config: dict | None = None,
            couts_multiplicateur: float = 1, debut=None, fin=None,
            capital: float | None = None) -> dict:
    """Moteur d'ordres simulés.

    Paramètres
    ----------
    decisions : sortie de ``strategy.decider`` (index date_decision ; colonnes
                date_execution, w_execute, ordre, motif).
    ohlc      : prix (``strategy.charger_ohlc``) ; son index est le calendrier.
    couts_multiplicateur : 1 = coûts de référence ; 2 = scénario de sensibilité.
    debut, fin : première et dernière séance simulées (défaut : première et
                dernière date d'exécution des décisions).
    capital   : capital initial en USD (défaut : ``strategy.capital``).

    À chaque séance d : exécution à l'ouverture de l'ordre décidé la veille,
    mise à jour du cash et de la quantité, valorisation à la clôture ; les
    invariants d'exposition sont vérifiés à chaque pas (erreur sinon).

    Retourne un dict :
    - ``courbe`` : DataFrame indexé par date (cash, quantite, prix_cloture,
      valeur, w, rendement) ; ``rendement`` = rendement simple de la séance
      (la première séance est rapportée au capital initial) ;
    - ``journal`` : un trade par ligne (date_decision, date_execution, sens,
      quantite, prix_ouverture, prix_execute, montant_usd, frais_usd,
      glissement_usd, w_avant, w_apres, motif).
    """
    scfg = strat.strategy_config(config)
    capital = float(capital if capital is not None else scfg["capital"])
    frais, glissement = taux_couts(config, couts_multiplicateur)
    fractions = bool(scfg.get("fractions_actions", True))

    px = ohlc.copy()
    px.index = strat._index_dates(px.index)
    cal = px.index
    dec = decisions.copy()
    dec.index = strat._index_dates(dec.index)
    dec["date_execution"] = strat._index_dates(dec["date_execution"])

    debut = pd.Timestamp(debut) if debut is not None else dec["date_execution"].min()
    fin = pd.Timestamp(fin) if fin is not None else dec["date_execution"].max()
    jours = cal[(cal >= debut) & (cal <= fin)]
    if len(jours) == 0:
        raise ValueError("Aucune séance à simuler sur la période demandée.")

    dans = (dec["date_execution"] >= jours[0]) & (dec["date_execution"] <= jours[-1])
    dec = dec.loc[dans]
    # Calendrier : exécution à la séance suivante réelle, jamais le jour même.
    for t, d in dec["date_execution"].items():
        if d <= t:
            raise ValueError(f"Décision du {t.date()} exécutée le {d.date()} : jamais le jour même.")
        if d not in cal:
            raise ValueError(f"Date d'exécution {d.date()} absente du calendrier.")
        if t not in cal or cal[cal.get_loc(t) + 1] != d:
            raise ValueError(f"Décision du {t.date()} : l'exécution doit avoir lieu à la séance "
                             f"suivante, pas le {d.date()}.")
    ordres = dec.loc[dec["ordre"].astype(bool)]
    if ordres["date_execution"].duplicated().any():
        raise ValueError("Plusieurs ordres pour la même séance d'exécution.")
    ordres = ordres.reset_index().set_index("date_execution")

    ouv = px["open"].to_numpy(float)
    clo = px["close"].to_numpy(float)
    pos = {d: i for i, d in enumerate(cal)}

    cash, q, v_prec = capital, 0.0, capital
    lignes, trades = [], []
    for d in jours:
        i = pos[d]
        if d in ordres.index:
            o_ = ordres.loc[d]
            ex = executer_ordre(cash, q, ouv[i], float(o_["w_execute"]), frais, glissement, fractions)
            cash, q = ex["cash"], ex["quantite"]
            _verifier_etat(d, cash, q, ex["w_apres"])
            if abs(ex["delta_quantite"]) > 0:
                trades.append({
                    "date_decision": o_["date_decision"], "date_execution": d,
                    "sens": "achat" if ex["delta_quantite"] > 0 else "vente",
                    "quantite": abs(ex["delta_quantite"]), "prix_ouverture": ouv[i],
                    "prix_execute": ex["prix_execute"], "montant_usd": ex["montant_usd"],
                    "frais_usd": ex["frais_usd"], "glissement_usd": ex["glissement_usd"],
                    "w_avant": ex["w_avant"], "w_apres": ex["w_apres"],
                    "motif": o_.get("motif", ""),
                })
        valeur = cash + q * clo[i]
        w = q * clo[i] / valeur if valeur > 0 else 0.0
        _verifier_etat(d, cash, q, w)
        lignes.append({"date": d, "cash": cash, "quantite": q, "prix_cloture": clo[i],
                       "valeur": valeur, "w": w, "rendement": valeur / v_prec - 1})
        v_prec = valeur

    courbe = pd.DataFrame(lignes).set_index("date")
    colonnes_journal = ["date_decision", "date_execution", "sens", "quantite", "prix_ouverture",
                        "prix_execute", "montant_usd", "frais_usd", "glissement_usd",
                        "w_avant", "w_apres", "motif"]
    journal = pd.DataFrame(trades, columns=colonnes_journal)
    for df in (courbe, journal):
        df.attrs.update({"capital": capital, "couts_multiplicateur": couts_multiplicateur})
    return {"courbe": courbe, "journal": journal}


# ---------------------------------------------------------------------------
# Fenêtres et stratégies de référence
# ---------------------------------------------------------------------------

def periode(fenetre: str, signaux: pd.DataFrame | pd.Series, config: dict | None = None) -> tuple:
    """(première, dernière) séance d'exécution de la fenêtre pour laquelle une
    prévision existe. Toutes les stratégies d'une fenêtre (sources, moyenne
    mobile, buy-and-hold, cash) sont simulées sur exactement ces séances."""
    cfg = config if config is not None else strat._load_config()
    a, b = (pd.Timestamp(x) for x in cfg["windows"][fenetre])
    idx = strat._index_dates(signaux.dropna(how="all").index)
    idx = idx[(idx >= a) & (idx <= b)]
    if len(idx) == 0:
        raise ValueError(f"Aucune prévision dans la fenêtre {fenetre}.")
    return idx.min(), idx.max()


def strategies_reference(ohlc: pd.DataFrame, periode: tuple, config: dict | None = None,
                         couts_multiplicateur: float = 1) -> dict:
    """Buy-and-hold et cash sur la période (debut, fin).

    - Buy-and-hold : achat de 100 % à l'OUVERTURE de la première séance (décision
      prise la veille), mêmes frais et glissement, puis aucune transaction.
    - Cash : capital constant, aucune transaction.

    Retourne {"Buy-and-hold": {courbe, journal}, "Cash": {courbe, journal}}.
    """
    debut, fin = (pd.Timestamp(x) for x in periode)
    cal = strat._index_dates(ohlc.index)
    i0 = cal.get_loc(cal[cal >= debut][0])
    if i0 == 0:
        raise ValueError("Le buy-and-hold a besoin d'une séance avant le début (date de décision).")
    achat = pd.DataFrame([{
        "date_decision": cal[i0 - 1], "date_execution": cal[i0], "w_execute": 1.0,
        "ordre": True, "motif": "buy-and-hold : achat initial de 100 %, conservé jusqu'à la fin",
    }]).set_index("date_decision")
    bh = simuler(achat, ohlc, config, couts_multiplicateur, debut=cal[i0], fin=fin)
    sans_ordre = achat.assign(w_execute=0.0, ordre=False, motif="cash permanent")
    cash = simuler(sans_ordre, ohlc, config, couts_multiplicateur, debut=cal[i0], fin=fin)
    return {NOM_BUY_AND_HOLD: bh, NOM_CASH: cash}


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------

def _sharpe(r: pd.Series, rf_annuel: float) -> float:
    rf_j = (1 + rf_annuel) ** (1 / JOURS_PAR_AN) - 1
    ecart = r.std(ddof=1)
    if len(r) < 2 or not np.isfinite(ecart) or ecart < 1e-12:
        return float("nan")
    return float((r.mean() - rf_j) / ecart * np.sqrt(JOURS_PAR_AN))


def stabilite(courbe: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Sharpe et rendement par année civile (stabilité de la stratégie).

    Retourne un DataFrame indexé par année : n_seances, rendement_pct
    (rendement simple cumulé de l'année, en %), sharpe.
    """
    rf = strat.strategy_config(config)["taux_sans_risque_annuel"]
    r = courbe["rendement"]
    lignes = {}
    for annee, ra in r.groupby(r.index.year):
        lignes[int(annee)] = {"n_seances": len(ra),
                              "rendement_pct": 100 * ((1 + ra).prod() - 1),
                              "sharpe": _sharpe(ra, rf)}
    out = pd.DataFrame.from_dict(lignes, orient="index")
    out.index.name = "annee"
    return out


def metriques(courbe: pd.DataFrame, journal: pd.DataFrame, config: dict | None = None) -> dict:
    """Métriques nettes d'une simulation.

    Unités : rendements, volatilité, drawdown, pire séance, VaR et ES en % ;
    montants en USD ; Sharpe et turnover sans unité.

    - rendement_total_pct, rendement_annuel_pct = (V_fin / V_0)^(252/n) − 1 ;
    - volatilite_annuelle_pct = écart-type des rendements journaliers × √252 ;
    - sharpe = (moyenne − r_f journalier) / écart-type × √252, r_f =
      ``taux_sans_risque_annuel`` (NaN pour un écart-type nul : cash) ;
    - drawdown_max_pct : plus forte baisse depuis un sommet (négatif), capital
      initial compris ;
    - turnover = Σ |w_après − w_avant| des trades ; turnover_annuel ;
    - frais_usd, glissement_usd, couts_usd (somme) ; n_transactions ;
    - temps_investi_pct : part des séances terminées avec une position > 0 ;
    - pire_seance_pct : plus mauvais rendement journalier (perte extrême) ;
    - var95_pct, es95_pct : VaR et ES historiques à 95 % des rendements
      journaliers de la stratégie (perte positive) ;
    - sharpe_annuel_min, sharpe_annuel_max : stabilité (voir ``stabilite``).
    """
    scfg = strat.strategy_config(config)
    capital = float(courbe.attrs.get("capital", scfg["capital"]))
    r = courbe["rendement"]
    n = len(r)
    v_fin = float(courbe["valeur"].iloc[-1])
    valeurs = np.r_[capital, courbe["valeur"].to_numpy(float)]
    dd = valeurs / np.maximum.accumulate(valeurs) - 1
    q05 = float(r.quantile(0.05))
    turnover = float((journal["w_apres"] - journal["w_avant"]).abs().sum()) if len(journal) else 0.0
    frais = float(journal["frais_usd"].sum()) if len(journal) else 0.0
    gliss = float(journal["glissement_usd"].sum()) if len(journal) else 0.0
    stab = stabilite(courbe, config)
    return {
        "valeur_finale_usd": v_fin,
        "rendement_total_pct": 100 * (v_fin / capital - 1),
        "rendement_annuel_pct": 100 * ((v_fin / capital) ** (JOURS_PAR_AN / n) - 1),
        "volatilite_annuelle_pct": 100 * float(r.std(ddof=1)) * np.sqrt(JOURS_PAR_AN),
        "sharpe": _sharpe(r, scfg["taux_sans_risque_annuel"]),
        "drawdown_max_pct": 100 * float(dd.min()),
        "turnover": turnover,
        "turnover_annuel": turnover * JOURS_PAR_AN / n,
        "frais_usd": frais,
        "glissement_usd": gliss,
        "couts_usd": frais + gliss,
        "n_transactions": int(len(journal)),
        "temps_investi_pct": 100 * float((courbe["w"] > _TOL).mean()),
        "pire_seance_pct": 100 * float(r.min()),
        "var95_pct": -100 * q05 + 0.0,              # + 0.0 : pas de « -0 » pour le cash
        "es95_pct": -100 * float(r[r <= q05].mean()) + 0.0,
        "sharpe_annuel_min": float(stab["sharpe"].min()),
        "sharpe_annuel_max": float(stab["sharpe"].max()),
        "n_seances": n,
    }


# ---------------------------------------------------------------------------
# Sélection des paramètres (VALIDATION uniquement) et évaluation
# ---------------------------------------------------------------------------

def combinaisons_grille(config: dict | None = None) -> list[dict]:
    """Toutes les combinaisons de la grille de frozen.yaml, sans celles dont le
    seuil de sortie dépasserait le seuil d'entrée."""
    g = strat.strategy_config(config)["grille"]
    out = []
    for se, ss, vc, b in itertools.product(g["seuil_entree_pct"], g["seuil_sortie_pct"],
                                           g["vol_cible_pct"], g["bande_rebalancement"]):
        if ss <= se:
            out.append({"seuil_entree_pct": se, "seuil_sortie_pct": ss,
                        "vol_cible_pct": vc, "bande_rebalancement": b})
    return out


def simuler_source(signal: pd.Series, ohlc: pd.DataFrame, risque: pd.DataFrame,
                   params: dict, fenetre: str, config: dict | None = None,
                   couts_multiplicateur: float = 1) -> dict:
    """Décisions puis simulation d'une source sur une fenêtre, en partant du cash.

    Retourne {decisions, courbe, journal, metriques}.
    """
    scfg = strat.strategy_config(config)
    debut, fin = periode(fenetre, signal, config)
    s = signal.copy()
    s.index = strat._index_dates(s.index)
    s = s[(s.index >= debut) & (s.index <= fin)]
    regle = {k: params[k] for k in strat.PARAMETRES_REGLE}
    dec = strat.decider(s, risque, ohlc.index, **regle,
                        budget_var95_usd=scfg["budget_var95_usd"])
    sim = simuler(dec, ohlc, config, couts_multiplicateur, debut=debut, fin=fin)
    return {"decisions": dec, **sim, "metriques": metriques(sim["courbe"], sim["journal"], config)}


def selectionner_parametres(signaux: pd.DataFrame, ohlc: pd.DataFrame, risque: pd.DataFrame,
                            config: dict | None = None) -> pd.DataFrame:
    """Teste la grille sur la VALIDATION, pour chaque source, coûts de référence.

    Règle fixée avant de voir le test (``strategy.regle_choix`` =
    sharpe_net_validation) : on garde la combinaison au meilleur Sharpe net ;
    à égalité, la plus petite rotation (turnover), puis l'ordre de la grille.
    La fenêtre de test n'est jamais lue ici.

    Retourne le tableau complet de la grille : une ligne par (source,
    combinaison), paramètres, métriques de validation, colonne ``retenu``.
    """
    scfg = strat.strategy_config(config)
    if scfg["regle_choix"] != "sharpe_net_validation":
        raise ValueError(f"Règle de choix inconnue : {scfg['regle_choix']}")
    lignes = []
    for source in signaux.columns:
        for k, params in enumerate(combinaisons_grille(config)):
            res = simuler_source(signaux[source], ohlc, risque, params, "validation", config)
            lignes.append({"source": source, "combinaison": k, **params, **res["metriques"]})
    grille = pd.DataFrame(lignes)
    cle = grille["sharpe"].fillna(-np.inf)
    grille["retenu"] = False
    for source, g in grille.assign(_cle=cle).groupby("source", sort=False):
        meilleur = g.sort_values(["_cle", "turnover", "combinaison"],
                                 ascending=[False, True, True]).index[0]
        grille.loc[meilleur, "retenu"] = True
    return grille


def parametres_retenus(grille: pd.DataFrame) -> dict:
    """{source: paramètres} des lignes ``retenu`` de ``selectionner_parametres``."""
    out = {}
    for _, ligne in grille[grille["retenu"]].iterrows():
        out[ligne["source"]] = {k: (None if pd.isna(ligne[k]) else float(ligne[k]))
                                for k in strat.PARAMETRES_REGLE}
    return out


def source_retenue(grille: pd.DataFrame) -> str:
    """Source au meilleur Sharpe net de VALIDATION parmi les combinaisons retenues."""
    r = grille[grille["retenu"]].sort_values(["sharpe", "turnover"], ascending=[False, True])
    return str(r["source"].iloc[0])


def evaluer(signaux: pd.DataFrame, ohlc: pd.DataFrame, risque: pd.DataFrame,
            params_par_source: dict, config: dict | None = None,
            fenetres=("validation", "test"), multiplicateurs=None) -> dict:
    """Applique les paramètres GELÉS à chaque fenêtre, aux coûts normaux et doublés.

    Stratégies : chaque source, la moyenne mobile, le buy-and-hold et le cash,
    toutes sur les mêmes séances d'une fenêtre.

    Retourne un dict :
    - ``resultats`` : DataFrame (strategie, type, fenetre, couts_x, métriques) ;
    - ``simulations`` : {(strategie, fenetre, couts_x): {courbe, journal, decisions?}}.
    """
    scfg = strat.strategy_config(config)
    if multiplicateurs is None:
        multiplicateurs = (1, scfg["multiplicateur_couts_sensibilite"])
    mm = scfg["moyenne_mobile"]
    lignes, sims = [], {}
    for fenetre in fenetres:
        debut, fin = periode(fenetre, signaux, config)
        for m in multiplicateurs:
            for source, params in params_par_source.items():
                res = simuler_source(signaux[source], ohlc, risque, params, fenetre, config, m)
                sims[(source, fenetre, m)] = res
                lignes.append({"strategie": source, "type": "source", "fenetre": fenetre,
                               "couts_x": m, **res["metriques"]})
            dec_mm = strat.decider_moyenne_mobile(ohlc["close"], ohlc.index, mm["courte"],
                                                  mm["longue"], debut=debut, fin=fin)
            res = simuler(dec_mm, ohlc, config, m, debut=debut, fin=fin)
            res["decisions"] = dec_mm
            sims[(NOM_MOYENNE_MOBILE, fenetre, m)] = res
            lignes.append({"strategie": NOM_MOYENNE_MOBILE, "type": "référence", "fenetre": fenetre,
                           "couts_x": m, **metriques(res["courbe"], res["journal"], config)})
            for nom, ref in strategies_reference(ohlc, (debut, fin), config, m).items():
                sims[(nom, fenetre, m)] = ref
                lignes.append({"strategie": nom, "type": "référence", "fenetre": fenetre,
                               "couts_x": m, **metriques(ref["courbe"], ref["journal"], config)})
    return {"resultats": pd.DataFrame(lignes), "simulations": sims}


# ---------------------------------------------------------------------------
# Expérience distinctive B09 : gain hors échantillon vs coût de calcul vs turnover
# ---------------------------------------------------------------------------

def _lire_ligne_modele(fichiers: list[Path], source: str, colonnes: dict) -> dict:
    """Première ligne correspondant à ``source`` (nom court) dans les CSV donnés."""
    for f in fichiers:
        df = pd.read_csv(f)
        nom = strat._colonne_source(df["modele"], source)
        if nom is not None:
            ligne = df.loc[df["modele"] == nom].iloc[0]
            return {cible: float(ligne[col]) for cible, col in colonnes.items() if col in ligne}
    return {}


def tableau_efficience_b09(resultats: pd.DataFrame, config: dict | None = None,
                           dossier_d03: str | Path | None = None,
                           dossier_d05: str | Path | None = None) -> pd.DataFrame:
    """Une ligne par source de prévision, sur le TEST et aux coûts de référence.

    Colonnes : sharpe, rendement_annuel_pct (nets), turnover, couts_usd,
    n_transactions (D06) ; temps_calcul_s (estimation + prévision, lu dans
    reports/d03 et d05/temps_calcul.csv) ; RMSE (%) et R2_oos de test (lus dans
    les comparatif_test.csv de D03 et D05, D05 d'abord, comme les prévisions).
    """
    d03 = Path(dossier_d03) if dossier_d03 is not None else strat.DOSSIER_D03
    d05 = Path(dossier_d05) if dossier_d05 is not None else strat.DOSSIER_D05
    r = resultats[(resultats["type"] == "source") & (resultats["fenetre"] == "test")
                  & (resultats["couts_x"] == 1)]
    lignes = []
    for _, ligne in r.iterrows():
        s = ligne["strategie"]
        temps = _lire_ligne_modele([d05 / "temps_calcul.csv"], s, {"temps_calcul_s": "total_s"}) \
            or _lire_ligne_modele([d03 / "temps_calcul.csv"], s, {"temps_calcul_s": "total_secondes"})
        prec = _lire_ligne_modele([d05 / "comparatif_test.csv", d03 / "comparatif_test.csv"], s,
                                  {"rmse_pct": "RMSE (%)", "r2_oos": "R2_oos"})
        lignes.append({
            "source": s,
            "sharpe": ligne["sharpe"],
            "rendement_annuel_pct": ligne["rendement_annuel_pct"],
            "turnover": ligne["turnover"],
            "couts_usd": ligne["couts_usd"],
            "n_transactions": int(ligne["n_transactions"]),
            "temps_calcul_s": temps.get("temps_calcul_s", np.nan),
            "rmse_pct": prec.get("rmse_pct", np.nan),
            "r2_oos": prec.get("r2_oos", np.nan),
        })
    return pd.DataFrame(lignes)



# ---------------------------------------------------------------------------
# Tableaux et séries pour l'affichage (notebook D06, application D07)
# ---------------------------------------------------------------------------

def serie_drawdown(courbe: pd.DataFrame) -> pd.Series:
    """Drawdown de chaque séance, en % (≤ 0) : baisse depuis le plus haut atteint,
    capital initial compris."""
    capital = float(courbe.attrs.get("capital", courbe["valeur"].iloc[0]))
    v = courbe["valeur"]
    sommet = np.maximum.accumulate(np.r_[capital, v.to_numpy(float)])[1:]
    return pd.Series(100 * (v.to_numpy(float) / sommet - 1), index=courbe.index, name="drawdown_pct")


def tableau_sensibilite(resultats: pd.DataFrame, fenetre: str = "test",
                        strategies: list[str] | None = None) -> pd.DataFrame:
    """Sharpe, rendement annualisé net et coûts, aux coûts ×1 et ×k, une ligne par stratégie.

    Colonnes : strategie, puis {sharpe, rendement_annuel_pct, couts_usd}_x{m}
    pour chaque multiplicateur présent dans ``resultats`` (sortie de ``evaluer``).
    """
    r = resultats[resultats["fenetre"] == fenetre]
    if strategies is not None:
        r = r[r["strategie"].isin(strategies)]
    t = r.pivot_table(index="strategie", columns="couts_x", sort=False,
                      values=["sharpe", "rendement_annuel_pct", "couts_usd"])
    t.columns = [f"{m}_x{int(x)}" for m, x in t.columns]
    ordre = [f"{m}_x{int(x)}" for m in ("sharpe", "rendement_annuel_pct", "couts_usd")
             for x in sorted(r["couts_x"].unique())]
    return t[ordre].reset_index()


def tableau_courbes(simulations: dict, strategies: list[str], couts_x: float = 1) -> pd.DataFrame:
    """Courbes de capital au format long (date, fenetre, strategie, cash,
    quantite, valeur, w, rendement) pour les stratégies demandées."""
    morceaux = []
    for (nom, fenetre, m), sim in simulations.items():
        if nom in strategies and m == couts_x:
            c = sim["courbe"].reset_index()
            c.insert(1, "fenetre", fenetre)
            c.insert(2, "strategie", nom)
            morceaux.append(c)
    return pd.concat(morceaux, ignore_index=True)


def decomposition_nuit(ohlc: pd.DataFrame, debut, fin) -> dict:
    """Décomposition DESCRIPTIVE du rendement de l'actif : nuit + séance.

    r_clôture→clôture(t) = r_nuit(t) + r_séance(t), en log × 100 (% par jour),
    avec r_nuit(t) = ln(O_t / C_{t−1}) et r_séance(t) = ln(C_t / O_t).
    Une stratégie qui entre et sort à l'ouverture ne capte pas la nuit qui
    précède son entrée, alors que la cible des modèles (D03, D05) est le
    rendement clôture→clôture. Mesure descriptive sur l'actif, sans aucun
    paramètre ajusté.

    Retourne un dict : seances, rendement_cc_cumule_pct, rendement_nuit_cumule_pct,
    rendement_seance_cumule_pct (sommes de rendements log, en %),
    part_variance_nuit_pct = 100 × Var(r_nuit) / Var(r_cc).
    """
    px = ohlc.copy()
    px.index = strat._index_dates(px.index)
    c, o = px["close"], px["open"]
    r_cc = 100 * np.log(c / c.shift(1))
    r_nuit = 100 * np.log(o / c.shift(1))
    r_seance = 100 * np.log(c / o)
    m = (px.index >= pd.Timestamp(debut)) & (px.index <= pd.Timestamp(fin))
    return {
        "seances": int(m.sum()),
        "rendement_cc_cumule_pct": float(r_cc[m].sum()),
        "rendement_nuit_cumule_pct": float(r_nuit[m].sum()),
        "rendement_seance_cumule_pct": float(r_seance[m].sum()),
        "part_variance_nuit_pct": float(100 * r_nuit[m].var() / r_cc[m].var()),
    }


# ---------------------------------------------------------------------------
# Vue Backtesting (application D07)
# ---------------------------------------------------------------------------

def executer_backtest(source: str, parametres: dict, fenetre: str, couts_multiplicateur: float = 1,
                      signaux: pd.DataFrame | None = None, ohlc: pd.DataFrame | None = None,
                      risque: pd.DataFrame | None = None, config: dict | None = None) -> dict:
    """Backtest d'une source avec ses paramètres GELÉS, contre buy-and-hold et cash.

    Mêmes fonctions et mêmes séances que ``evaluer`` (notebook D06) : les
    métriques sont donc identiques à reports/d06/resultats_nets.csv.

    Retourne un dict : source, fenetre, couts_x, debut, fin, strategie
    (decisions, courbe, journal, metriques), references ({nom: courbe, journal,
    metriques} pour le buy-and-hold et le cash), tableau (une ligne par
    stratégie, toutes les métriques), drawdowns ({nom: Series en %}).
    """
    from . import risk as risk_mod
    from . import data as data_mod
    if signaux is None:
        signaux = strat.charger_signaux(config=config)
    if ohlc is None:
        ohlc = strat.charger_ohlc()
    if risque is None:
        risque = risk_mod.risk_series(risk_mod.rendements_pct(data_mod.load_closes()))
    debut, fin = periode(fenetre, signaux, config)
    res = simuler_source(signaux[source], ohlc, risque, parametres, fenetre, config, couts_multiplicateur)
    refs = strategies_reference(ohlc, (debut, fin), config, couts_multiplicateur)
    for r in refs.values():
        r["metriques"] = metriques(r["courbe"], r["journal"], config)
    lignes = [{"strategie": source, **res["metriques"]}]
    lignes += [{"strategie": nom, **r["metriques"]} for nom, r in refs.items()]
    return {
        "source": source, "fenetre": fenetre, "couts_x": couts_multiplicateur, "debut": debut, "fin": fin,
        "strategie": res, "references": refs, "tableau": pd.DataFrame(lignes),
        "drawdowns": {source: serie_drawdown(res["courbe"]),
                      NOM_BUY_AND_HOLD: serie_drawdown(refs[NOM_BUY_AND_HOLD]["courbe"])},
    }


def resume_b09(efficience: pd.DataFrame, resultats: pd.DataFrame) -> dict:
    """Synthèse de l'expérience B09 (test, coûts de référence) pour l'encadré « À retenir ».

    ``efficience`` : reports/d06/efficience_b09.csv ; ``resultats`` : resultats_nets.csv.
    Retourne un dict : meilleure (source au plus haut Sharpe net), sharpe_meilleure,
    sharpe_buy_and_hold, n_sous_buy_and_hold, plus_forte_rotation (source au plus
    grand turnover), turnover_max, couts_max_usd, sharpe_rotation_max,
    r2_oos_max_pct (meilleur R²_oos de test, en %), source_r2_max.
    """
    bh = resultats[(resultats["strategie"] == NOM_BUY_AND_HOLD) & (resultats["fenetre"] == "test")
                   & (resultats["couts_x"] == 1)]["sharpe"].iloc[0]
    m = efficience.loc[efficience["sharpe"].idxmax()]
    rot = efficience.loc[efficience["turnover"].idxmax()]
    r2 = efficience.loc[efficience["r2_oos"].idxmax()]
    return {
        "meilleure": m["source"], "sharpe_meilleure": float(m["sharpe"]), "sharpe_buy_and_hold": float(bh),
        "n_sous_buy_and_hold": int((efficience["sharpe"] < bh).sum()), "n_sources": int(len(efficience)),
        "plus_forte_rotation": rot["source"], "turnover_max": float(rot["turnover"]),
        "couts_max_usd": float(rot["couts_usd"]), "sharpe_rotation_max": float(rot["sharpe"]),
        "r2_oos_max_pct": 100 * float(r2["r2_oos"]), "source_r2_max": r2["source"],
    }


def efficience_affichage(efficience: pd.DataFrame) -> pd.DataFrame:
    """Tableau d'efficience B09 dans les unités d'affichage : R²_oos en % (``r2_oos_pct``) et
    RMSE de test en % par jour (``rmse``). Mêmes valeurs, seules les unités changent."""
    return efficience.assign(rmse=efficience["rmse_pct"], r2_oos_pct=100 * efficience["r2_oos"])
