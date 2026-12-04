"""Règle de décision D06 : de la prévision de rendement à la fraction investie.

Ce module est consommé par le notebook D06, par le moteur de backtest
(``src/backtest.py``), par l'application (vues Trading Strategy et Backtesting,
D07) et par le paper trading (D08). En conséquence :

- les fonctions renvoient des DataFrames, des Series ou des dict, jamais de
  print ni de graphique ;
- aucune fonction ne dépend du notebook ni d'une variable globale ;
- tous les paramètres viennent de la section ``strategy`` de
  configs/frozen.yaml (ou d'un dict explicite passé en argument).

La règle, en quatre lignes
--------------------------
1. Signal : on ENTRE si la prévision du rendement du lendemain dépasse
   ``seuil_entree_pct`` ; une fois investi, on ne SORT que si elle passe sous
   ``seuil_sortie_pct`` (≤ seuil d'entrée : hystérésis).
2. Sizing par le risque (D04) : w = min(1, vol_cible / σ prévu) si une volatilité
   cible est fixée, puis w ≤ budget_VaR95 / VaR95_usd ; toujours dans [0, 1].
3. Cible : w_cible = poids_signal × poids_risque.
4. Bande de rebalancement : pas d'ordre si |w_cible − w_actuel| < bande ; une
   sortie complète (w_cible = 0) est toujours exécutée.

Conventions de temps (anti-fuite)
---------------------------------
- Une ligne de décision = une date de décision t (après la clôture de t) et une
  date d'exécution t+1 = séance SUIVANTE du calendrier réel tiré des données
  (week-ends et jours fériés sautés).
- La prévision utilisée à t est celle dont la DATE CIBLE est t+1. Les CSV de
  D03 (colonne ``date_cible``) et de D05 (colonne ``date``, qui est aussi la
  date cible : ``y_vrai`` y est le rendement de cette séance) sont donc indexés
  par date d'exécution.
- Le risque utilisé à t est la ligne de ``risk.risk_series`` de date cible t+1,
  dont ``date_prevision`` doit valoir t (vérifié, sinon erreur).
- Rien de postérieur à la clôture t n'entre dans la décision de t.

Unités
------
- Prévisions, seuils, σ et volatilité cible : en % par jour (rendement log × 100).
- VaR95 et budget : perte positive en USD sur le capital de frozen.yaml
  (100 000 $), comme dans ``risk.risk_series``.
- Poids w : fraction du portefeuille investie dans le DIA, dans [0, 1].
"""

from __future__ import annotations

import json
import math
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data as data_mod
from . import risk as risk_mod
from .affichage import formater_nombre

RACINE = Path(__file__).resolve().parent.parent
_CONFIG_PATH = RACINE / "configs" / "frozen.yaml"
DOSSIER_D03 = RACINE / "reports" / "d03"
DOSSIER_D05 = RACINE / "reports" / "d05"
PARAMS_PATH = RACINE / "models" / "strategy_params.json"

ECHELLE_PCT = 100          # rendement log décimal → % par jour
PARAMETRES_REGLE = ("seuil_entree_pct", "seuil_sortie_pct", "vol_cible_pct", "bande_rebalancement")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    with open(_CONFIG_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def strategy_config(config: dict | None = None) -> dict:
    """Section ``strategy`` de la configuration.

    Accepte la configuration complète, la section ``strategy`` seule, ou None
    (lecture de configs/frozen.yaml).
    """
    if config is None:
        config = _load_config()
    return config.get("strategy", config)


def _index_dates(index) -> pd.DatetimeIndex:
    """Index de dates normalisé (minuit, résolution ns) : les CSV et le
    snapshot Parquet n'ont pas la même résolution, ce qui fausserait les
    alignements par date."""
    return pd.DatetimeIndex(pd.to_datetime(index)).normalize().as_unit("ns")


# ---------------------------------------------------------------------------
# Données : prix et signaux
# ---------------------------------------------------------------------------

def charger_ohlc(path: str | Path | None = None, ticker: str | None = None) -> pd.DataFrame:
    """Prix OHLCV ajustés de l'actif (DIA par défaut), indexés par date de séance.

    L'index de ce DataFrame EST le calendrier de bourse réel utilisé partout
    dans D06 : la séance suivante d'une date t est la ligne suivante de l'index.

    Retourne un DataFrame (open, high, low, close, volume), trié par date.
    """
    ticker = ticker or _load_config()["tickers"]["asset"]
    df = data_mod.load_ohlcv(path)
    df = df.loc[df["ticker"] == ticker].set_index("date")
    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    df.index = _index_dates(df.index)
    df.index.name = "date"
    if df.index.has_duplicates:
        raise ValueError("Le snapshot contient des séances en double.")
    return df


def _cle_source(nom: str) -> str:
    """Nom court d'une colonne de prévisions : partie avant « ( », sans accent,
    en minuscules. « Forêt(500, prof=8) » → « foret » ;
    « SARIMAX(0,0,3)+SPY(t-1) » → « sarimax »."""
    court = str(nom).split("(")[0].strip()
    sans_accent = unicodedata.normalize("NFKD", court).encode("ascii", "ignore").decode()
    return sans_accent.lower()


def _colonne_source(colonnes, source: str) -> str | None:
    """Colonne correspondant à ``source`` (None si absente, erreur si ambiguë)."""
    trouvees = [c for c in colonnes if _cle_source(c) == _cle_source(source)]
    if len(trouvees) > 1:
        raise ValueError(f"Source « {source} » ambiguë : {trouvees}")
    return trouvees[0] if trouvees else None


def charger_signaux(sources: list[str] | None = None,
                    dossier_d03: str | Path | None = None,
                    dossier_d05: str | Path | None = None,
                    config: dict | None = None) -> pd.DataFrame:
    """Prévisions du rendement du lendemain, une colonne par source, en % par jour.

    Lecture :
    - D05 : ``previsions_datees_validation.csv`` + ``previsions_datees_test.csv``
      (colonne ``date`` = date CIBLE) — Ridge, Forêt, Boosting, MLP,
      historical_mean ;
    - D03 : ``previsions_datees.csv`` (colonne ``date_cible``) — SARIMAX.
    Une source est cherchée d'abord dans D05, puis dans D03 ; la colonne est
    reconnue par son nom court (``_cle_source``), sans dépendre des
    hyperparamètres écrits dans l'en-tête.

    Paramètres
    ----------
    sources : noms courts (défaut : ``strategy.sources_signal`` de frozen.yaml).

    Retourne un DataFrame indexé par ``date_cible`` (séance prévue = séance
    d'exécution), valeurs = rendement log prévu × 100. ``attrs["colonnes"]``
    donne, pour chaque source, le fichier et la colonne d'origine.
    """
    scfg = strategy_config(config)
    sources = list(sources or scfg["sources_signal"])
    d03 = Path(dossier_d03) if dossier_d03 is not None else DOSSIER_D03
    d05 = Path(dossier_d05) if dossier_d05 is not None else DOSSIER_D05

    morceaux = [pd.read_csv(d05 / f"previsions_datees_{f}.csv", index_col="date")
                for f in ("validation", "test")]
    prev_d05 = pd.concat(morceaux)
    prev_d05.index = _index_dates(prev_d05.index)
    prev_d03 = pd.read_csv(d03 / "previsions_datees.csv", index_col="date_cible")
    prev_d03.index = _index_dates(prev_d03.index)
    for nom, df in (("D05", prev_d05), ("D03", prev_d03)):
        if df.index.has_duplicates:
            raise ValueError(f"Prévisions {nom} : dates cibles en double.")

    colonnes, origine = {}, {}
    for source in sources:
        for nom, df in (("D05", prev_d05), ("D03", prev_d03)):
            col = _colonne_source(df.columns, source)
            if col is not None:
                colonnes[source] = df[col].astype(float) * ECHELLE_PCT
                origine[source] = f"{nom} : {col}"
                break
        else:
            raise KeyError(f"Source « {source} » introuvable dans D03 ni D05.")

    out = pd.DataFrame(colonnes).sort_index()
    out.index.name = "date_cible"
    out.attrs["colonnes"] = origine
    return out


# ---------------------------------------------------------------------------
# Briques de la règle
# ---------------------------------------------------------------------------

def poids_signal(mu_pct: float, seuil_entree: float, seuil_sortie: float,
                 etat_precedent: int) -> int:
    """Signal binaire avec HYSTÉRÉSIS : 1 = être investi, 0 = être en cash.

    - Hors marché (état 0) : on entre si mu_pct > seuil_entree.
    - Investi (état 1) : on reste tant que mu_pct ≥ seuil_sortie ; on sort si
      mu_pct < seuil_sortie.
    Sans prévision (NaN), on reste en cash : rester liquide est toujours
    légitime.

    Paramètres en % par jour ; ``seuil_sortie`` doit être ≤ ``seuil_entree``.
    """
    if seuil_sortie > seuil_entree:
        raise ValueError("Le seuil de sortie doit être ≤ au seuil d'entrée (hystérésis).")
    if mu_pct is None or not math.isfinite(float(mu_pct)):
        return 0
    if int(etat_precedent) == 0:
        return int(mu_pct > seuil_entree)
    return int(not (mu_pct < seuil_sortie))


def _poids_risque_detail(sigma_pct: float, var95_usd: float, vol_cible_pct: float | None,
                         budget_var95_usd: float | None) -> tuple[float, float, float]:
    """(w, plafond volatilité, plafond VaR) ; chaque plafond vaut 1 s'il ne s'applique pas."""
    w_vol = w_var = 1.0
    if vol_cible_pct is not None:
        if sigma_pct is None or not math.isfinite(sigma_pct) or sigma_pct <= 0:
            w_vol = 0.0                      # risque inconnu → pas de position
        else:
            w_vol = min(1.0, vol_cible_pct / sigma_pct)
    if budget_var95_usd is not None:
        if var95_usd is None or not math.isfinite(var95_usd):
            w_var = 0.0
        elif var95_usd > 0:
            w_var = min(1.0, budget_var95_usd / var95_usd)
    w = float(np.clip(min(w_vol, w_var), 0.0, 1.0))
    return w, w_vol, w_var


def poids_risque(sigma_pct: float, var95_usd: float, vol_cible_pct: float | None = None,
                 budget_var95_usd: float | None = None) -> float:
    """Fraction maximale investie compte tenu du risque prévu par D04, dans [0, 1].

    1. Ciblage de volatilité (si ``vol_cible_pct`` n'est pas None) :
       w = min(1, vol_cible_pct / sigma_pct) — la position se réduit quand σ monte.
    2. Plafond de VaR (si ``budget_var95_usd`` n'est pas None) :
       w ≤ budget_var95_usd / var95_usd.

    ``sigma_pct`` (% par jour) et ``var95_usd`` viennent de ``risk.risk_series``.
    ``var95_usd`` est la perte à 95 % d'une position de 100 % sur le capital
    fixe de frozen.yaml : le plafond est donc exprimé sur ce capital.
    Un σ ou une VaR manquant (NaN) donne w = 0 pour la contrainte concernée.
    """
    return _poids_risque_detail(sigma_pct, var95_usd, vol_cible_pct, budget_var95_usd)[0]


# ---------------------------------------------------------------------------
# Motif lisible
# ---------------------------------------------------------------------------

def _pct(x: float, decimales: int = 2) -> str:
    return formater_nombre(float(x), decimales=decimales)


def _poids(w: float) -> str:
    return formater_nombre(100 * float(w), decimales=0) + " %"


def _usd(x: float) -> str:
    return formater_nombre(float(x), "usd") + " $"


def _motif(mu, seuil_entree, seuil_sortie, etat_prec, ps, sigma, var95, vol_cible,
           budget, w_risque, w_vol, w_var, w_avant, w_cible, ordre, bande) -> str:
    """Phrase qui explique la décision : signal, sizing par le risque, ordre."""
    p = _pct(mu, 3)
    if etat_prec == 0:
        partie_signal = (f"prévision {p} % > seuil d'entrée {_pct(seuil_entree)} % → signal d'achat"
                         if ps else
                         f"prévision {p} % ≤ seuil d'entrée {_pct(seuil_entree)} % → rester en cash")
    else:
        partie_signal = (f"prévision {p} % ≥ seuil de sortie {_pct(seuil_sortie)} % → rester investi"
                         if ps else
                         f"prévision {p} % < seuil de sortie {_pct(seuil_sortie)} % → signal de sortie")
    parties = [partie_signal]

    if ps:
        if w_vol < 1 and w_vol <= w_var:
            parties.append(f"σ prévu {_pct(sigma)} % > cible {_pct(vol_cible)} % "
                           f"→ position réduite à {_poids(w_risque)}")
        elif w_var < 1:
            parties.append(f"VaR 95 % prévue {_usd(var95)} > budget {_usd(budget)} "
                           f"→ position plafonnée à {_poids(w_risque)}")
        else:
            parties.append(f"risque dans les limites (σ prévu {_pct(sigma)} %) → position 100 %")

    if ordre:
        parties.append(f"ordre : {_poids(w_avant)} → {_poids(w_cible)}")
    elif w_cible == w_avant:
        parties.append("pas d'ordre (déjà en cash)" if w_avant == 0
                       else f"pas d'ordre (position inchangée à {_poids(w_avant)})")
    else:
        ecart = formater_nombre(100 * abs(w_cible - w_avant), decimales=0)
        parties.append(f"écart {ecart} pts < bande {formater_nombre(100 * bande, decimales=0)} pts "
                       f"→ pas d'ordre (position maintenue à {_poids(w_avant)})")
    return " ; ".join(parties)


# ---------------------------------------------------------------------------
# Décision sur toute une série
# ---------------------------------------------------------------------------

def _dates_decision(dates_cibles: pd.DatetimeIndex, calendrier: pd.DatetimeIndex) -> pd.Series:
    """Date de décision t de chaque date cible (= date d'exécution t+1).

    t est la séance PRÉCÉDENTE dans le calendrier réel des données. Une date
    cible postérieure à la dernière séance connue (paper trading) n'est admise
    que si c'est la première : sa date de décision est alors la dernière séance.
    Une date cible qui n'est pas une séance du calendrier lève une erreur
    (alignement faux des prévisions).
    """
    out = {}
    futures = dates_cibles[dates_cibles > calendrier[-1]]
    for d in dates_cibles:
        if d > calendrier[-1]:
            if d == futures.min():
                out[d] = calendrier[-1]
            continue
        if d not in calendrier:
            raise ValueError(f"Date cible {d.date()} absente du calendrier de bourse des données.")
        pos = calendrier.get_loc(d)
        if pos > 0:
            out[d] = calendrier[pos - 1]
    return pd.Series(out, dtype="datetime64[ns]")


def decider(signal_pct: pd.Series, risque: pd.DataFrame, calendrier,
            seuil_entree_pct: float, seuil_sortie_pct: float,
            vol_cible_pct: float | None = None, bande_rebalancement: float = 0.0,
            budget_var95_usd: float | None = None,
            etat_initial: int = 0, w_initial: float = 0.0) -> pd.DataFrame:
    """Applique la règle de décision à chaque date t, dans l'ordre chronologique.

    Paramètres
    ----------
    signal_pct : prévision du rendement en % par jour, indexée par date CIBLE
                 (une colonne de ``charger_signaux``).
    risque     : sortie de ``risk.risk_series`` (indexée par date cible ;
                 colonnes date_prevision, sigma_pct, var95_usd).
    calendrier : séances de bourse réelles (index de ``charger_ohlc``).
    seuil_entree_pct, seuil_sortie_pct, vol_cible_pct, bande_rebalancement :
                 paramètres de la règle (voir la docstring du module) ;
                 ``bande_rebalancement`` est une fraction (0,10 = 10 points).
    budget_var95_usd : plafond de VaR (None = pas de plafond).
    etat_initial, w_initial : état du signal et poids détenu avant la première
                 décision (défaut : cash).

    Retourne un DataFrame indexé par ``date_decision`` (t), avec :
    date_execution (t+1), prevision_pct, sigma_pct, var95_usd, etat_signal,
    poids_signal, poids_risque, w_cible, w_avant, w_execute, ordre (bool) et
    motif (texte). ``w_execute`` est le poids visé après l'ordre de t+1
    (= w_avant s'il n'y a pas d'ordre).

    Les lignes sans prévision sont ignorées. Lève une erreur si le risque de
    la date cible manque ou n'a pas été prévu à la date de décision t.
    """
    cal = _index_dates(calendrier).unique().sort_values()
    sig = pd.Series(signal_pct, dtype=float).copy()
    sig.index = _index_dates(sig.index)
    sig = sig.dropna().sort_index()
    rq = risque.copy()
    rq.index = _index_dates(rq.index)

    dates_t = _dates_decision(sig.index, cal)
    sig = sig.loc[dates_t.index]
    manquantes = sig.index.difference(rq.index)
    if len(manquantes):
        raise KeyError(f"Risque D04 absent pour {len(manquantes)} date(s) cible(s), "
                       f"ex. {manquantes[0].date()}.")
    rq = rq.loc[sig.index]
    prevues_a = _index_dates(rq["date_prevision"])
    if not (prevues_a == _index_dates(dates_t.values)).all():
        raise ValueError("Le risque d'une date cible n'a pas été prévu à la date de décision t.")

    lignes = []
    etat, w_act = int(etat_initial), float(w_initial)
    for d_cible, t in dates_t.items():
        mu = float(sig.loc[d_cible])
        sigma = float(rq.at[d_cible, "sigma_pct"])
        var95 = float(rq.at[d_cible, "var95_usd"])
        ps = poids_signal(mu, seuil_entree_pct, seuil_sortie_pct, etat)
        w_risque, w_vol, w_var = _poids_risque_detail(sigma, var95, vol_cible_pct, budget_var95_usd)
        w_cible = float(ps * w_risque)
        ecart = abs(w_cible - w_act)
        if w_cible == w_act:
            ordre = False
        elif w_cible == 0.0:
            ordre = True                     # une sortie complète est toujours exécutée
        else:
            ordre = ecart >= bande_rebalancement
        w_exec = w_cible if ordre else w_act
        lignes.append({
            "date_decision": t,
            "date_execution": d_cible,
            "prevision_pct": mu,
            "sigma_pct": sigma,
            "var95_usd": var95,
            "etat_signal": ps,
            "poids_signal": ps,
            "poids_risque": w_risque,
            "w_cible": w_cible,
            "w_avant": w_act,
            "w_execute": w_exec,
            "ordre": bool(ordre),
            "motif": _motif(mu, seuil_entree_pct, seuil_sortie_pct, etat, ps, sigma, var95,
                            vol_cible_pct, budget_var95_usd, w_risque, w_vol, w_var,
                            w_act, w_cible, ordre, bande_rebalancement),
        })
        etat, w_act = ps, w_exec

    colonnes = ["date_decision", "date_execution", "prevision_pct", "sigma_pct", "var95_usd",
                "etat_signal", "poids_signal", "poids_risque", "w_cible", "w_avant",
                "w_execute", "ordre", "motif"]
    out = pd.DataFrame(lignes, columns=colonnes).set_index("date_decision")
    out.attrs["parametres"] = {
        "seuil_entree_pct": seuil_entree_pct, "seuil_sortie_pct": seuil_sortie_pct,
        "vol_cible_pct": vol_cible_pct, "bande_rebalancement": bande_rebalancement,
        "budget_var95_usd": budget_var95_usd,
    }
    return out


# ---------------------------------------------------------------------------
# Règle transparente de référence : croisement de moyennes mobiles
# ---------------------------------------------------------------------------

def regle_moyenne_mobile(closes: pd.Series | pd.DataFrame, courte: int | None = None,
                         longue: int | None = None) -> pd.Series:
    """Poids 1 si MM(courte) > MM(longue) des clôtures, sinon 0.

    Les moyennes de la ligne t n'utilisent que les clôtures ≤ t : la valeur de
    t est une décision prise après la clôture de t (exécutée en t+1). Tant que
    l'historique est plus court que ``longue`` séances, le poids vaut 0 (cash).

    Paramètres par défaut : ``strategy.moyenne_mobile`` de frozen.yaml.
    Retourne une Series d'entiers 0/1 indexée par date de décision.
    """
    mm = strategy_config()["moyenne_mobile"]
    courte = courte or mm["courte"]
    longue = longue or mm["longue"]
    if isinstance(closes, pd.DataFrame):
        closes = closes[_load_config()["tickers"]["asset"]] if "close" not in closes else closes["close"]
    mm_c = closes.rolling(courte, min_periods=courte).mean()
    mm_l = closes.rolling(longue, min_periods=longue).mean()
    w = (mm_c > mm_l).astype(int)
    w.index = _index_dates(w.index)
    w.index.name = "date_decision"
    return w.rename("w_moyenne_mobile")


def decider_moyenne_mobile(closes: pd.Series | pd.DataFrame, calendrier,
                           courte: int | None = None, longue: int | None = None,
                           debut=None, fin=None) -> pd.DataFrame:
    """Décisions de la règle des moyennes mobiles, au MÊME format que ``decider``.

    Le moteur de backtest peut ainsi la simuler avec les mêmes coûts. Pas de
    sizing par le risque ni de bande : la règle est 0 % ou 100 %.

    ``debut`` / ``fin`` restreignent les DATES D'EXÉCUTION ; la première
    décision part du cash (w_avant = 0), comme pour ``decider``. Les moyennes
    utilisent tout l'historique antérieur, connu à la date de décision.
    """
    mm = strategy_config()["moyenne_mobile"]
    courte, longue = courte or mm["courte"], longue or mm["longue"]
    w = regle_moyenne_mobile(closes, courte, longue)
    cal = _index_dates(calendrier).unique().sort_values()
    w = w.reindex(cal[:-1]).dropna()
    execution = pd.Series(cal[1:], index=cal[:-1]).reindex(w.index)
    garder = np.ones(len(w), dtype=bool)
    if debut is not None:
        garder &= (execution >= pd.Timestamp(debut)).to_numpy()
    if fin is not None:
        garder &= (execution <= pd.Timestamp(fin)).to_numpy()
    w = w[garder]
    lignes, w_act = [], 0.0
    for t, wt in w.items():
        w_cible = float(wt)
        ordre = w_cible != w_act
        if w_cible:
            texte = f"MM{courte} > MM{longue} → investi 100 %"
        else:
            texte = f"MM{courte} ≤ MM{longue} → cash"
        texte += f" ; ordre : {_poids(w_act)} → {_poids(w_cible)}" if ordre else " ; pas d'ordre"
        lignes.append({
            "date_decision": t, "date_execution": cal[cal.get_loc(t) + 1],
            "prevision_pct": np.nan, "sigma_pct": np.nan, "var95_usd": np.nan,
            "etat_signal": int(wt), "poids_signal": int(wt), "poids_risque": 1.0,
            "w_cible": w_cible, "w_avant": w_act, "w_execute": w_cible,
            "ordre": bool(ordre), "motif": texte,
        })
        w_act = w_cible
    out = pd.DataFrame(lignes).set_index("date_decision")
    out.attrs["parametres"] = {"courte": courte, "longue": longue}
    return out


# ---------------------------------------------------------------------------
# Paramètres gelés de la stratégie retenue
# ---------------------------------------------------------------------------

def sauver_parametres(parametres_par_source: dict, source_retenue: str,
                      path: str | Path | None = None, infos: dict | None = None) -> Path:
    """Écrit models/strategy_params.json : paramètres gelés de chaque source et
    source retenue (règle de choix fixée avant le test). Retourne le chemin."""
    path = Path(path) if path is not None else PARAMS_PATH
    scfg = strategy_config()
    contenu = {
        "source_retenue": source_retenue,
        "regle_choix": scfg["regle_choix"],
        "parametres": {s: {k: (None if p[k] is None else float(p[k])) for k in PARAMETRES_REGLE}
                       for s, p in parametres_par_source.items()},
        "budget_var95_usd": scfg["budget_var95_usd"],
        "date_gel": datetime.now().isoformat(timespec="seconds"),
        **(infos or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(contenu, fh, ensure_ascii=False, indent=2)
    return path


def charger_parametres(source: str | None = None, path: str | Path | None = None) -> dict:
    """Paramètres gelés d'une source (défaut : la source retenue).

    Retourne un dict {seuil_entree_pct, seuil_sortie_pct, vol_cible_pct,
    bande_rebalancement}. Lève FileNotFoundError si le backtest D06 n'a pas
    encore écrit models/strategy_params.json.
    """
    path = Path(path) if path is not None else PARAMS_PATH
    if not path.exists():
        raise FileNotFoundError(f"{path} absent : exécuter d'abord le notebook D06 "
                                "(sélection des paramètres sur la validation).")
    with open(path, encoding="utf-8") as fh:
        contenu = json.load(fh)
    source = source or contenu["source_retenue"]
    return dict(contenu["parametres"][source])


# ---------------------------------------------------------------------------
# Décision du jour (application D07, paper trading D08)
# ---------------------------------------------------------------------------

def decision_today(source: str | None = None, params: dict | None = None,
                   signaux: pd.DataFrame | pd.Series | None = None,
                   ohlc: pd.DataFrame | None = None, risque: pd.DataFrame | None = None,
                   valeur_portefeuille: float | None = None,
                   config: dict | None = None) -> dict:
    """Décision pour la DERNIÈRE date de décision disponible.

    C'est, par construction, la dernière ligne de ``decider`` (mêmes signaux,
    même risque, mêmes paramètres). La date de décision est la dernière séance
    t pour laquelle une prévision de date cible t+1 existe : avec les CSV de
    D03/D05, c'est la veille de leur dernière date cible, pas forcément la
    dernière clôture du snapshot. Le paper trading (D08) fournit ses propres
    prévisions via ``signaux`` (date cible = séance suivant la dernière clôture).

    Paramètres
    ----------
    source : nom court de la source (défaut : source retenue dans
             models/strategy_params.json).
    params : paramètres de la règle (défaut : ``charger_parametres(source)``).
    signaux, ohlc, risque : défaut = ``charger_signaux()``, ``charger_ohlc()``,
             ``risk_series`` sur les rendements du snapshot.
    valeur_portefeuille : valeur en USD servant à la quantité cible
             (défaut : capital de frozen.yaml).

    Retourne un dict : source, date_decision, date_execution, prevision_pct,
    sigma_pct, var95_usd, w_cible, w_avant, w_execute, ordre, sens (« acheter »,
    « vendre » ou « rien »), rester_liquide (w_execute = 0), prix_reference
    (clôture de t ; l'ouverture de t+1 est encore inconnue), valeur_portefeuille,
    quantite_cible (= w_execute × valeur / prix_reference), motif, parametres.
    """
    scfg = strategy_config(config)
    if params is None:
        params = charger_parametres(source)
    if source is None:
        with open(PARAMS_PATH, encoding="utf-8") as fh:
            source = json.load(fh)["source_retenue"]
    if ohlc is None:
        ohlc = charger_ohlc()
    if risque is None:
        risque = risk_mod.risk_series(risk_mod.rendements_pct(data_mod.load_closes()))
    if signaux is None:
        signaux = charger_signaux([source], config=config)
    signal = signaux[source] if isinstance(signaux, pd.DataFrame) else signaux

    regle = {k: params[k] for k in PARAMETRES_REGLE}
    dec = decider(signal, risque, ohlc.index, **regle,
                  budget_var95_usd=scfg["budget_var95_usd"])
    if dec.empty:
        raise ValueError("Aucune décision possible : pas de prévision alignée sur le calendrier.")
    t = dec.index[-1]
    ligne = dec.iloc[-1]
    valeur = float(valeur_portefeuille if valeur_portefeuille is not None else scfg["capital"])
    prix = float(ohlc.loc[_index_dates([t])[0], "close"])
    ordre = bool(ligne["ordre"])
    sens = "rien" if not ordre else ("acheter" if ligne["w_execute"] > ligne["w_avant"] else "vendre")
    return {
        "source": source,
        "date_decision": pd.Timestamp(t),
        "date_execution": pd.Timestamp(ligne["date_execution"]),
        "prevision_pct": float(ligne["prevision_pct"]),
        "sigma_pct": float(ligne["sigma_pct"]),
        "var95_usd": float(ligne["var95_usd"]),
        "w_cible": float(ligne["w_cible"]),
        "w_avant": float(ligne["w_avant"]),
        "w_execute": float(ligne["w_execute"]),
        "ordre": ordre,
        "sens": sens,
        "rester_liquide": float(ligne["w_execute"]) == 0.0,
        "prix_reference": prix,
        "valeur_portefeuille": valeur,
        "quantite_cible": float(ligne["w_execute"]) * valeur / prix,
        "motif": str(ligne["motif"]),
        "parametres": regle,
    }


# ---------------------------------------------------------------------------
# Vue Trading Strategy (application D07)
# ---------------------------------------------------------------------------

def regle_ecrite(parametres: dict, config: dict | None = None) -> pd.DataFrame:
    """La règle en quatre étapes (comme le notebook D06), avec les paramètres GELÉS d'une source.

    Retourne un DataFrame : etape, regle, parametre_gele (texte lisible).
    """
    scfg = strategy_config(config)
    vc = parametres.get("vol_cible_pct")
    return pd.DataFrame({
        "etape": ["1. Signal", "2. Sizing par le risque (D04)", "3. Poids cible", "4. Bande de rebalancement"],
        "regle": [
            "entrer si prévision > seuil d’entrée ; sortir seulement si prévision < seuil de sortie (hystérésis)",
            "w ≤ vol cible / σ prévu, puis w ≤ budget VaR 95 % / VaR 95 % prévue ; w toujours dans [0, 1]",
            "w_cible = signal (0 ou 1) × poids de risque",
            "pas d’ordre si |w_cible − w_actuel| < bande ; une sortie complète passe toujours",
        ],
        "parametre_gele": [
            f"entrée {_pct(parametres['seuil_entree_pct'])} % · sortie {_pct(parametres['seuil_sortie_pct'])} %",
            ("vol cible aucune" if vc is None else f"vol cible {_pct(vc)} %")
            + f" · budget VaR 95 % {_usd(scfg['budget_var95_usd'])}",
            "—",
            f"bande {formater_nombre(100 * float(parametres['bande_rebalancement']), decimales=0)} points",
        ],
    })


def decisions_du_jour(parametres_par_source: dict, source_retenue: str, signaux: pd.DataFrame,
                      ohlc: pd.DataFrame, risque: pd.DataFrame,
                      valeur_portefeuille: float | None = None, config: dict | None = None) -> pd.DataFrame:
    """``decision_today`` pour chaque source, avec ses propres paramètres gelés.

    Retourne un DataFrame, une ligne par source : source, retenue (bool),
    date_decision, date_execution, prevision_pct, w_cible, w_execute, sens,
    quantite_cible, motif.
    """
    lignes = []
    for source, params in parametres_par_source.items():
        d = decision_today(source, params, signaux, ohlc, risque, valeur_portefeuille, config)
        lignes.append({"source": source, "retenue": source == source_retenue,
                       **{k: d[k] for k in ("date_decision", "date_execution", "prevision_pct", "w_cible",
                                            "w_execute", "sens", "quantite_cible", "motif")}})
    return pd.DataFrame(lignes)


def historique_decisions(source: str, parametres: dict, signaux: pd.DataFrame, ohlc: pd.DataFrame,
                         risque: pd.DataFrame, n: int = 20, config: dict | None = None) -> pd.DataFrame:
    """Les ``n`` dernières décisions d'une source (``decider`` sur tout l'historique, comme
    ``decision_today`` : la dernière ligne est la décision du jour).

    Retourne un DataFrame : date_decision, date_execution, prevision_pct,
    w_cible, w_execute, ordre, motif.
    """
    scfg = strategy_config(config)
    dec = decider(signaux[source], risque, ohlc.index, **{k: parametres[k] for k in PARAMETRES_REGLE},
                  budget_var95_usd=scfg["budget_var95_usd"])
    return dec.tail(n).reset_index()[["date_decision", "date_execution", "prevision_pct", "w_cible",
                                      "w_execute", "ordre", "motif"]]
