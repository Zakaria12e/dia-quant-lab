"""Paper trading (D08) : la stratégie GELÉE de D06 suivie sur des séances réelles nouvelles.

Argent fictif (100 000 $ virtuels) : aucun ordre n'est transmis à un courtier.
Ce module est à la fois le MOTEUR de D08 et le lecteur du journal pour la vue 06
de l'application (D07, ``pages/6_Paper_Trading.py``).

Principe : deux fichiers, dont le premier est écrit AVANT la séance
------------------------------------------------------------------
1. ``reports/d08/decisions_paper.csv`` — le REGISTRE des décisions. Après la
   clôture de t, on prévoit le rendement de t+1 avec le modèle gelé
   (``models/prevision_foret.joblib``, jamais ré-ajusté), on applique la règle
   gelée de D06 (``models/strategy_params.json``) et on ajoute UNE ligne : date,
   prévision, risque, poids visé, motif, horodatage UTC, empreintes des données
   et des fichiers gelés. Les lignes existantes ne sont jamais modifiées. Pour
   qu'il serve de preuve, ce fichier se commit et se pousse AVANT l'ouverture de
   t+1 : la date du commit est le seul horodatage que l'on ne fabrique pas soi-même.
2. ``reports/d08/journal_paper_trading.csv`` — le JOURNAL des séances, lu par
   l'application. Il n'est pas saisi : il est RECONSTRUIT à chaque exécution à
   partir du registre et des prix réels, avec le moteur de D06
   (``backtest.simuler`` : exécution à l'ouverture de t+1, 0,05 % de frais et
   0,05 % de glissement par côté, valorisation à la clôture). Le paper trading
   et le backtest partagent donc le même code d'exécution, et un test vérifie
   qu'ils donnent les mêmes chiffres sur les séances du backtest.

Honnêteté du suivi : le champ ``mode``
--------------------------------------
- ``direct`` : la décision a été écrite AVANT l'ouverture de la séance qu'elle
  commande (horodatage UTC antérieur à 09 h 30, heure de New York) ;
- ``rattrapage`` : écrite après l'ouverture (jour manqué). La décision est la
  même — elle n'utilise que des données ≤ t — mais elle n'est pas une preuve
  en direct ;
- ``rejeu`` : rejeu volontaire sur des séances passées, dans un autre dossier.
Seules les séances ``direct`` comptent pour le minimum de séances réelles du cahier.

Données
-------
Le snapshot Parquet de ``data/`` (arrêté au 2026-10-30) n'est JAMAIS modifié :
les notebooks D02 à D06 et l'application le lisent. Les séances nouvelles vont
dans ``data/paper/barres_paper.parquet`` (ajout seulement, une barre n'est
jamais réécrite). Yahoo ré-ajuste tout l'historique à chaque dividende :
chaque barre nouvelle est donc ramenée sur l'échelle de prix déjà stockée avec
le facteur de la dernière séance commune, et le raccord est refusé si les
rendements de la zone de recouvrement diffèrent (``raccorder``).

Utilisation
-----------
    python -m src.paper_trading jour            # données + décision + journal
    python -m src.paper_trading jour --sans-reseau
    python -m src.paper_trading etat
    python -m src.paper_trading rejeu --debut 2024-12-31 --fin 2025-03-31
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "reports" / "d08"
JOURNAL = DOSSIER / "journal_paper_trading.csv"
REGISTRE = DOSSIER / "decisions_paper.csv"
BARRES = RACINE / "data" / "paper" / "barres_paper.parquet"

COLONNES = ["date_seance", "date_decision", "source", "prevision_pct", "sens", "quantite_echangee",
            "prix_execute", "frais_usd", "glissement_usd", "cash", "quantite", "valeur", "w", "motif"]
COLONNES_JOURNAL = COLONNES + ["mode", "horodatage_decision_utc"]
COLONNES_REGISTRE = ["date_decision", "date_execution", "source", "prevision_pct", "sigma_pct", "var95_usd",
                     "etat_signal", "poids_signal", "poids_risque", "w_cible", "w_avant", "w_execute",
                     "ordre", "motif", "horodatage_utc", "mode", "donnees_sha256", "gel_sha256"]
COLONNES_BARRES = ["date", "ticker", "open", "high", "low", "close", "volume"]
SEANCES_DIRECT_MINIMUM = 5            # cahier : au moins cinq séances réelles nouvelles
MODES = ("direct", "rattrapage", "rejeu")
TOLERANCE_RACCORD = 1e-5              # écart max des rendements sur la zone de recouvrement
SOURCES_PRISES_EN_CHARGE = ("ridge", "foret", "boosting")   # modèles sklearn gelables (D06)


class JournalIncomplet(RuntimeError):
    """Une séance suivie n'a pas de décision enregistrée avant elle."""


class GelModifie(RuntimeError):
    """Les fichiers gelés ont changé depuis la dernière décision du registre."""


# ---------------------------------------------------------------------------
# Lecture du journal (vue 06 de l'application) — inchangé depuis D07
# ---------------------------------------------------------------------------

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


def n_seances_directes(journal: pd.DataFrame | None) -> int:
    """Nombre de séances suivies EN DIRECT (décision enregistrée avant l'ouverture)."""
    if journal is None or "mode" not in journal.columns:
        return 0
    return int((journal["mode"] == "direct").sum())


# ---------------------------------------------------------------------------
# Calendrier et horloge
# ---------------------------------------------------------------------------

def ouverture_utc(seance) -> pd.Timestamp:
    """Ouverture de la séance (09 h 30, heure de New York) en UTC, heure d'été ou d'hiver."""
    jour = pd.Timestamp(seance).normalize()
    return pd.Timestamp(f"{jour.date().isoformat()} 09:30", tz="America/New_York").tz_convert("UTC")


def _maintenant(maintenant=None) -> pd.Timestamp:
    t = pd.Timestamp.now(tz="UTC") if maintenant is None else pd.Timestamp(maintenant)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def seance_terminee(seance, maintenant=None) -> bool:
    """Vrai si la séance est close depuis au moins 15 minutes (16 h 15, New York).

    Une barre téléchargée pendant la séance est partielle : on ne la garde pas.
    """
    fin = pd.Timestamp(f"{pd.Timestamp(seance).date().isoformat()} 16:15", tz="America/New_York")
    return _maintenant(maintenant) >= fin.tz_convert("UTC")


# ---------------------------------------------------------------------------
# Données : snapshot gelé + barres nouvelles (ajout seulement)
# ---------------------------------------------------------------------------

def _normaliser_dates(serie) -> pd.DatetimeIndex:
    from . import strategy as S
    return S._index_dates(serie)


def charger_barres(snapshot: str | Path | None = None, chemin_paper: str | Path | None = None) -> pd.DataFrame:
    """Barres OHLCV en format long : snapshot gelé de ``data/`` + barres de ``data/paper/``.

    Colonnes : date, ticker, open, high, low, close, volume (prix ajustés).
    Lève ValueError si une séance apparaît deux fois pour un même ticker.
    """
    from . import data as data_mod
    base = data_mod.load_ohlcv(snapshot)[COLONNES_BARRES]
    p = Path(chemin_paper) if chemin_paper is not None else BARRES
    if p.exists():
        base = pd.concat([base, pd.read_parquet(p)[COLONNES_BARRES]], ignore_index=True)
    base["date"] = _normaliser_dates(base["date"])
    if base.duplicated(["ticker", "date"]).any():
        raise ValueError("Une séance figure deux fois dans les barres (snapshot et barres de paper trading).")
    return base.sort_values(["ticker", "date"]).reset_index(drop=True)


def _vues(barres: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(clôtures DIA et SPY en format large, OHLCV du DIA) — séances communes seulement."""
    from . import strategy as S
    cfg = S._load_config()["tickers"]
    closes = barres.pivot(index="date", columns="ticker", values="close").dropna(how="any").sort_index()
    closes.index = _normaliser_dates(closes.index)
    closes.index.name = "date"
    closes.columns.name = None
    ohlc = barres.loc[barres["ticker"] == cfg["asset"]].set_index("date")[["open", "high", "low", "close", "volume"]]
    ohlc.index = _normaliser_dates(ohlc.index)
    ohlc = ohlc.loc[ohlc.index.isin(closes.index)].sort_index()
    ohlc.index.name = "date"
    return closes, ohlc


def raccorder(reference: pd.DataFrame, telechargement: pd.DataFrame,
              tolerance: float = TOLERANCE_RACCORD) -> pd.DataFrame:
    """Barres du téléchargement postérieures à la dernière séance de la référence, sur son échelle de prix.

    Yahoo renvoie des prix ré-ajustés des dividendes récents : le niveau d'un
    téléchargement ne coïncide pas avec celui du snapshot. On calcule, par
    ticker, le facteur ``clôture_référence / clôture_téléchargée`` à la dernière
    séance commune et on l'applique aux prix (pas aux volumes) des barres
    nouvelles : le rendement entre la dernière séance connue et la première
    nouvelle est celui du téléchargement, et le niveau reste continu.

    Garde-fou : sur les séances communes, les rendements des deux sources
    doivent coïncider à ``tolerance`` près (deux séries ajustées ne diffèrent
    que par un facteur d'échelle) ; sinon ValueError, rien n'est ajouté.
    Retourne les barres nouvelles (format long, mêmes colonnes que la référence).
    """
    ref = reference.pivot(index="date", columns="ticker", values="close").dropna(how="any").sort_index()
    new = telechargement.pivot(index="date", columns="ticker", values="close").dropna(how="any").sort_index()
    ref.index, new.index = _normaliser_dates(ref.index), _normaliser_dates(new.index)
    derniere = ref.index[-1]
    communes = ref.index.intersection(new.index)
    if derniere not in communes or len(communes) < 2:
        raise ValueError("Le téléchargement ne recouvre pas au moins deux séances connues dont la dernière "
                         f"({derniere.date()}) : impossible de raccorder les prix.")
    ecart = (np.log(ref.loc[communes]).diff() - np.log(new.loc[communes]).diff()).abs().max().max()
    if not ecart <= tolerance:
        raise ValueError(f"Les rendements du téléchargement diffèrent de la référence sur la zone commune "
                         f"(écart max {ecart:.2e} > {tolerance:.0e}) : ajustement incohérent, raccord refusé.")
    facteur = ref.loc[derniere] / new.loc[derniere]
    nouvelles = telechargement.copy()
    nouvelles["date"] = _normaliser_dates(nouvelles["date"])
    nouvelles = nouvelles.loc[nouvelles["date"] > derniere, COLONNES_BARRES].copy()
    for col in ("open", "high", "low", "close"):
        nouvelles[col] = nouvelles[col].to_numpy(float) * nouvelles["ticker"].map(facteur).to_numpy(float)
    return nouvelles.sort_values(["ticker", "date"]).reset_index(drop=True)


def _telecharger_yfinance(debut: pd.Timestamp, fin: pd.Timestamp | None = None) -> pd.DataFrame:
    """Barres ajustées DIA et SPY depuis Yahoo Finance (réseau), format long.

    Même extraction que ``data.download_snapshot`` (``auto_adjust=True``). Lève
    RuntimeError en DEMO_MODE=1 ou si Yahoo ne renvoie rien.
    """
    if os.environ.get("DEMO_MODE", "0") == "1":
        raise RuntimeError("DEMO_MODE=1 : le téléchargement réseau est interdit.")
    import yfinance as yf

    from . import strategy as S
    cfg = S._load_config()["tickers"]
    tickers = [cfg["asset"], cfg["benchmark"]]
    brut = yf.download(tickers, start=pd.Timestamp(debut).date().isoformat(),
                       end=None if fin is None else pd.Timestamp(fin).date().isoformat(),
                       auto_adjust=True, progress=False)
    if brut.empty:
        raise RuntimeError("Réponse vide de Yahoo Finance (HTTP 429 possible : attendre quelques minutes).")
    morceaux = []
    for ticker in tickers:
        cols = [c for c in brut.columns if c[1] == ticker]
        if not cols:
            raise RuntimeError(f"Pas de données pour {ticker} dans la réponse yfinance.")
        morceau = brut[cols].copy()
        morceau.columns = [c[0].lower().replace(" ", "_") for c in morceau.columns]
        morceau.index.name = "date"
        morceau["ticker"] = ticker
        morceaux.append(morceau.reset_index()[COLONNES_BARRES])
    out = pd.concat(morceaux, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    return out


def mettre_a_jour_barres(telechargeur=None, chemin_paper: str | Path | None = None,
                         snapshot: str | Path | None = None, maintenant=None) -> dict:
    """Ajoute à ``data/paper/barres_paper.parquet`` les séances closes postérieures aux données connues.

    ``telechargeur(debut, fin)`` renvoie les barres en format long (défaut :
    Yahoo Finance). Les barres déjà stockées ne sont jamais modifiées. Une
    séance n'est ajoutée que si elle est close (``seance_terminee``) et présente
    pour les deux tickers. Retourne {ajoutees, derniere_seance, fichier}.
    """
    telechargeur = telechargeur or _telecharger_yfinance
    chemin = Path(chemin_paper) if chemin_paper is not None else BARRES
    connu = charger_barres(snapshot, chemin)
    derniere = _vues(connu)[0].index[-1]
    recu = telechargeur(derniere - pd.Timedelta(days=7), None)
    nouvelles = raccorder(connu, recu)
    close = nouvelles.pivot(index="date", columns="ticker", values="close")
    gardees = [d for d in close.dropna(how="any").index if seance_terminee(d, maintenant)]
    nouvelles = nouvelles.loc[nouvelles["date"].isin(gardees)]
    if not nouvelles.empty:
        chemin.parent.mkdir(parents=True, exist_ok=True)
        ajout = nouvelles.assign(ajoute_le=_maintenant(maintenant).isoformat())
        if chemin.exists():
            ajout = pd.concat([pd.read_parquet(chemin), ajout], ignore_index=True)
        ajout.to_parquet(chemin, index=False)
    derniere_seance = max(gardees) if gardees else derniere
    return {"ajoutees": int(nouvelles["date"].nunique()), "derniere_seance": pd.Timestamp(derniere_seance),
            "fichier": chemin}


# ---------------------------------------------------------------------------
# Empreintes : preuves que données et modèle gelé n'ont pas bougé
# ---------------------------------------------------------------------------

def empreinte_donnees(closes: pd.DataFrame) -> str:
    """Empreinte SHA-256 (16 premiers caractères) des clôtures et des dates utilisées pour une décision."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(closes.index.to_numpy("datetime64[ns]").astype("int64")).tobytes())
    h.update(np.ascontiguousarray(closes.to_numpy(float)).tobytes())
    return h.hexdigest()[:16]


def _json_canonique(chemin: Path) -> bytes:
    with open(chemin, encoding="utf-8") as fh:
        return json.dumps(json.load(fh), sort_keys=True, ensure_ascii=True).encode()


def empreinte_gel() -> str:
    """Empreinte SHA-256 (16 caractères) de tout ce qui est gelé : règle, risque, modèle, configuration.

    Les JSON sont comparés après lecture (un changement de fins de ligne par git
    sous Windows ne change pas l'empreinte) ; le modèle est lu octet par octet.
    """
    from . import ml_pipeline as P
    from . import strategy as S
    h = hashlib.sha256()
    for chemin in (S.PARAMS_PATH, RACINE / "models" / "risk_params.json"):
        h.update(_json_canonique(chemin))
    h.update(json.dumps(S._load_config(), sort_keys=True, default=str).encode())
    h.update((P.MODELES / f"prevision_{P._cle(_source_retenue())}.joblib").read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Décision de la séance suivante
# ---------------------------------------------------------------------------

def _source_retenue() -> str:
    from . import strategy as S
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        return json.load(fh)["source_retenue"]


def _outils_gel(source: str | None = None) -> dict:
    """Charge UNE fois la règle, le modèle de risque et le modèle de prévision gelés."""
    from . import ml_pipeline as P
    from . import risk as R
    from . import strategy as S
    source = source or _source_retenue()
    if P._cle(source) not in SOURCES_PRISES_EN_CHARGE:
        raise NotImplementedError(
            f"La source retenue « {source} » n'a pas de modèle gelé rechargeable : le paper trading "
            f"prend en charge {', '.join(SOURCES_PRISES_EN_CHARGE)} (models/prevision_<source>.joblib).")
    chemin = P.MODELES / f"prevision_{P._cle(source)}.joblib"
    if not chemin.exists():
        raise FileNotFoundError(f"{chemin} absent : exécuter d'abord le notebook D06 (gel du modèle).")
    return {"source": source, "regle": S.charger_parametres(source), "modele": P.charger_modele(chemin),
            "risque": R.load_risk_model(), "budget": S.strategy_config()["budget_var95_usd"]}


def decider_seance(barres: pd.DataFrame, t=None, etat: int = 0, w_precedent: float = 0.0,
                   outils: dict | None = None) -> dict:
    """Décision prise après la clôture ``t`` pour la séance SUIVANTE (exécution à son ouverture).

    N'utilise que des barres de date ≤ ``t`` (``t`` par défaut : la dernière) : le
    reste est écarté ici même. Enchaîne les mêmes fonctions que le backtest :

    1. rendements en % → ``risk.risk_series`` (paramètres gelés) : σ et VaR 95 % de t+1 ;
    2. variables du modèle (``ml_features.build_features``, toutes datées t-1 au plus tard,
       volatilité σ de D04 comprise) pour la séance t+1 → prévision du modèle gelé ;
    3. ``strategy.decider`` avec l'état laissé par la décision précédente
       (``etat`` = signal binaire, ``w_precedent`` = poids visé après l'ordre précédent).

    Retourne un dict : date_decision, date_execution, source, prevision_pct, sigma_pct,
    var95_usd, etat_signal, poids_signal, poids_risque, w_cible, w_avant, w_execute,
    ordre, motif, donnees_sha256, gel_sha256.
    """
    from . import features as F
    from . import ml_features as MF
    from . import ml_pipeline as P
    from . import risk as R
    from . import strategy as S

    outils = outils or _outils_gel()
    if t is not None:
        barres = barres.loc[barres["date"] <= pd.Timestamp(t)]
    closes, ohlc = _vues(barres)
    if len(closes) < 60:
        raise ValueError("Pas assez de séances pour calculer les variables du modèle.")
    t = closes.index[-1]

    risque = R.risk_series(R.rendements_pct(closes), outils["risque"])
    cible = risque.index[-1]                                # séance t+1 (calendrier NYSE de risk.py)
    if pd.Timestamp(risque["date_prevision"].iloc[-1]) != t:
        raise ValueError("Le risque de la séance suivante n'a pas été prévu à la date de décision.")

    rendements = F.log_returns(closes)
    cadre = pd.DataFrame({"dia_ret": rendements["DIA"], "spy_ret": rendements["SPY"]})   # comme features.build_frame
    cadre = pd.concat([cadre, pd.DataFrame({"dia_ret": [np.nan], "spy_ret": [np.nan]}, index=[cible])])
    X = MF.build_features(cadre, risque["sigma_pct"], MF._load_config()).loc[[cible]]
    if X.isna().any(axis=None):
        raise ValueError(f"Variables incomplètes pour la séance du {cible.date()} : {list(X.columns[X.isna().any()])}")
    mu_pct = float(P.prevoir(outils["modele"], X).iloc[0]) * S.ECHELLE_PCT

    dec = S.decider(pd.Series({cible: mu_pct}), risque, ohlc.index,
                    **{k: outils["regle"][k] for k in S.PARAMETRES_REGLE},
                    budget_var95_usd=outils["budget"], etat_initial=int(etat), w_initial=float(w_precedent))
    ligne = dec.iloc[-1]
    return {
        "date_decision": pd.Timestamp(dec.index[-1]), "date_execution": pd.Timestamp(ligne["date_execution"]),
        "source": outils["source"], "prevision_pct": float(ligne["prevision_pct"]),
        "sigma_pct": float(ligne["sigma_pct"]), "var95_usd": float(ligne["var95_usd"]),
        "etat_signal": int(ligne["etat_signal"]), "poids_signal": float(ligne["poids_signal"]),
        "poids_risque": float(ligne["poids_risque"]), "w_cible": float(ligne["w_cible"]),
        "w_avant": float(ligne["w_avant"]), "w_execute": float(ligne["w_execute"]),
        "ordre": bool(ligne["ordre"]), "motif": str(ligne["motif"]),
        "donnees_sha256": empreinte_donnees(closes),
    }


# ---------------------------------------------------------------------------
# Registre des décisions (ajout seulement)
# ---------------------------------------------------------------------------

def lire_registre(chemin: str | Path | None = None) -> pd.DataFrame:
    """Registre des décisions, trié par date de décision ; DataFrame vide (bonnes colonnes) s'il n'existe pas."""
    p = Path(chemin) if chemin is not None else REGISTRE
    if not p.exists():
        return pd.DataFrame(columns=COLONNES_REGISTRE)
    r = pd.read_csv(p, float_precision="round_trip")
    manquantes = [c for c in COLONNES_REGISTRE if c not in r.columns]
    if manquantes:
        raise ValueError(f"Registre des décisions incomplet, colonnes absentes : {manquantes}")
    for col in ("date_decision", "date_execution"):
        r[col] = pd.to_datetime(r[col])
    r["ordre"] = r["ordre"].astype(bool)
    return r.sort_values("date_decision").reset_index(drop=True)


def ecrire_registre(registre: pd.DataFrame, chemin: str | Path | None = None) -> Path:
    """Écrit le registre en AJOUTANT à la fin du fichier : le texte déjà écrit n'est jamais touché.

    Lève ValueError si le fichier existant n'est pas un préfixe exact du registre à écrire
    (une décision enregistrée ne peut ni être modifiée, ni supprimée, ni précédée d'une autre).
    """
    p = Path(chemin) if chemin is not None else REGISTRE
    p.parent.mkdir(parents=True, exist_ok=True)
    texte = registre[COLONNES_REGISTRE].to_csv(index=False, lineterminator="\n")
    if not p.exists():
        with open(p, "w", encoding="utf-8", newline="") as fh:
            fh.write(texte)
        return p
    ancien = p.read_bytes().decode("utf-8").replace("\r\n", "\n")      # git sous Windows peut convertir les fins de ligne
    if not texte.startswith(ancien):
        raise ValueError(f"{p.name} : une décision déjà enregistrée ne peut être ni modifiée ni supprimée "
                         "(le fichier existant n'est pas un préfixe du registre à écrire).")
    if texte[len(ancien):]:
        with open(p, "a", encoding="utf-8", newline="") as fh:
            fh.write(texte[len(ancien):])
    return p


def _mode(horodatage: pd.Timestamp, date_execution, force: str | None) -> str:
    if force is not None:
        if force not in MODES:
            raise ValueError(f"Mode inconnu « {force} » : {MODES}")
        return force
    return "direct" if horodatage < ouverture_utc(date_execution) else "rattrapage"


def completer_registre(barres: pd.DataFrame, registre: pd.DataFrame, debut=None, jusqu_a=None,
                       maintenant=None, mode: str | None = None, autoriser_gel_modifie: bool = False) -> pd.DataFrame:
    """Ajoute au registre les décisions manquantes ; ne modifie jamais une ligne existante.

    - Registre vide : la première décision est prise à ``debut`` (séance ≥ debut ;
      défaut : la dernière séance des barres, c'est-à-dire la décision pour la
      séance qui vient).
    - Sinon : la suivante est prise à la date d'exécution de la dernière ligne,
      puis une par séance jusqu'à la dernière séance des barres (``jusqu_a`` plafonne).
    - Une décision n'existe qu'une fois : relancer sans nouvelle séance n'ajoute rien.
    - ``mode`` : voir le module ; par défaut « direct » si l'horodatage précède l'ouverture
      de la séance commandée, « rattrapage » sinon.

    Lève GelModifie si les fichiers gelés ont changé depuis la dernière ligne.
    """
    closes, _ = _vues(barres)
    calendrier = closes.index
    fin = calendrier[-1] if jusqu_a is None else min(pd.Timestamp(jusqu_a), calendrier[-1])
    gel = empreinte_gel()
    reg = registre.copy()
    if len(reg):
        if reg["gel_sha256"].iloc[-1] != gel and not autoriser_gel_modifie:
            raise GelModifie(f"Les fichiers gelés ont changé depuis la décision du "
                             f"{pd.Timestamp(reg['date_decision'].iloc[-1]).date()} (empreinte "
                             f"{reg['gel_sha256'].iloc[-1]} → {gel}) : le paper trading n'est plus celui de la "
                             "stratégie gelée. Rétablir les fichiers gelés (git), ou accepter le nouveau gel "
                             "en connaissance de cause (autoriser_gel_modifie=True).")
        depart = pd.Timestamp(reg["date_execution"].iloc[-1])
        etat, w = int(reg["etat_signal"].iloc[-1]), float(reg["w_execute"].iloc[-1])
    else:
        depart = calendrier[-1] if debut is None else pd.Timestamp(debut)
        etat, w = 0, 0.0
    dates = calendrier[(calendrier >= depart) & (calendrier <= fin)]
    if len(dates) == 0:
        return reg
    outils = _outils_gel()
    nouvelles = []
    for t in dates:
        horodatage = _maintenant(maintenant)
        d = decider_seance(barres, t, etat, w, outils)
        d.update({"horodatage_utc": horodatage.isoformat(), "gel_sha256": gel,
                  "mode": _mode(horodatage, d["date_execution"], mode)})
        nouvelles.append(d)
        etat, w = d["etat_signal"], d["w_execute"]
    ajout = pd.DataFrame(nouvelles, columns=COLONNES_REGISTRE)
    return pd.concat([reg, ajout], ignore_index=True) if len(reg) else ajout


# ---------------------------------------------------------------------------
# Journal des séances (reconstruit avec le moteur de D06)
# ---------------------------------------------------------------------------

def reconstruire_journal(registre: pd.DataFrame, barres: pd.DataFrame, config: dict | None = None) -> pd.DataFrame | None:
    """Journal des séances suivies : registre + prix réels, exécutés par ``backtest.simuler``.

    Une ligne par séance entre la première date d'exécution du registre et la
    dernière séance dont les prix sont connus (et décidée). Les décisions dont la
    séance n'a pas encore eu lieu restent « en attente » (voir ``ordre_en_attente``).
    Retourne None tant qu'aucune séance décidée n'a eu lieu. Lève JournalIncomplet
    si une séance suivie n'a pas de décision.
    """
    from . import backtest as B
    if registre.empty:
        return None
    _, ohlc = _vues(barres)
    reg = registre.copy()
    reg["date_execution"] = _normaliser_dates(reg["date_execution"])
    debut, fin = reg["date_execution"].min(), min(ohlc.index[-1], reg["date_execution"].max())
    if debut > ohlc.index[-1]:
        return None
    sessions = ohlc.index[(ohlc.index >= debut) & (ohlc.index <= fin)]
    manquantes = sessions.difference(pd.DatetimeIndex(reg["date_execution"]))
    if len(manquantes):
        raise JournalIncomplet("Séance(s) sans décision enregistrée : "
                               + ", ".join(d.date().isoformat() for d in manquantes)
                               + ". Relancer « jour » (elles seront marquées « rattrapage »).")
    decisions = reg.set_index("date_decision")[["date_execution", "w_execute", "ordre", "motif"]]
    sim = B.simuler(decisions, ohlc, config, debut=debut, fin=fin)
    courbe = sim["courbe"].copy()
    trades = sim["journal"].set_index("date_execution")
    par_seance = reg.set_index("date_execution")
    j = pd.DataFrame(index=courbe.index)
    j["date_seance"] = courbe.index
    j["date_decision"] = par_seance.loc[courbe.index, "date_decision"].to_numpy()
    j["source"] = par_seance.loc[courbe.index, "source"].to_numpy()
    j["prevision_pct"] = par_seance.loc[courbe.index, "prevision_pct"].to_numpy()
    j["sens"] = [{"achat": "acheter", "vente": "vendre"}.get(trades["sens"].get(d), "rien") for d in courbe.index]
    j["quantite_echangee"] = [float(trades["quantite"].get(d, 0.0)) for d in courbe.index]
    j["prix_execute"] = [float(trades["prix_execute"].get(d, np.nan)) for d in courbe.index]
    j["frais_usd"] = [float(trades["frais_usd"].get(d, 0.0)) for d in courbe.index]
    j["glissement_usd"] = [float(trades["glissement_usd"].get(d, 0.0)) for d in courbe.index]
    for col in ("cash", "quantite", "valeur", "w"):
        j[col] = courbe[col].to_numpy()
    j["motif"] = par_seance.loc[courbe.index, "motif"].to_numpy()
    j["mode"] = par_seance.loc[courbe.index, "mode"].to_numpy()
    j["horodatage_decision_utc"] = par_seance.loc[courbe.index, "horodatage_utc"].to_numpy()
    return j[COLONNES_JOURNAL].reset_index(drop=True)


def ordre_en_attente(registre: pd.DataFrame, journal: pd.DataFrame | None) -> dict | None:
    """Dernière décision dont la séance n'a pas encore été suivie (l'ordre fictif « de demain »), ou None."""
    if registre.empty:
        return None
    derniere = registre.iloc[-1]
    if journal is not None and len(journal) and pd.Timestamp(derniere["date_execution"]) <= pd.Timestamp(
            journal["date_seance"].iloc[-1]):
        return None
    out = derniere.to_dict()
    ordre = bool(out["ordre"])
    out["sens"] = "rien" if not ordre else ("acheter" if out["w_execute"] > out["w_avant"] else "vendre")
    out["rester_liquide"] = float(out["w_execute"]) == 0.0
    return out


def ordre_propose(en_attente: dict, journal: pd.DataFrame | None, capital: float,
                  dernier_cours: float, ticker: str = "DIA") -> dict:
    """Traduit la décision en attente en ordre concret : sens, montant, nombre de parts.

    Le portefeuille est valorisé à sa dernière valeur connue (``capital`` s'il n'y a pas de
    journal) ; le montant est ``(poids visé − poids actuel) × valeur`` et le nombre de parts
    est estimé au dernier cours connu. L'exécution réelle se fait à l'OUVERTURE de la séance,
    avec frais et glissement : ces chiffres sont donc une estimation.
    Retourne un dict : ticker, sens, valeur_portefeuille, montant_usd, parts, cash_apres_usd,
    poids_avant, poids_vise, dernier_cours.
    """
    valeur = float(journal["valeur"].iloc[-1]) if journal is not None and len(journal) else float(capital)
    w_avant, w_vise = float(en_attente["w_avant"]), float(en_attente["w_execute"])
    montant = (w_vise - w_avant) * valeur if bool(en_attente["ordre"]) else 0.0
    return {"ticker": ticker, "sens": en_attente["sens"], "valeur_portefeuille": valeur,
            "montant_usd": abs(montant), "parts": abs(montant) / float(dernier_cours),
            "cash_apres_usd": valeur * (1.0 - w_vise), "poids_avant": w_avant, "poids_vise": w_vise,
            "dernier_cours": float(dernier_cours)}


# ---------------------------------------------------------------------------
# Orchestration et ligne de commande
# ---------------------------------------------------------------------------

def jour(*, reseau: bool = True, debut=None, jusqu_a=None, maintenant=None, telechargeur=None,
         dossier: str | Path | None = None, chemin_paper: str | Path | None = None,
         snapshot: str | Path | None = None, mode: str | None = None) -> dict:
    """Une journée de paper trading : données → décisions manquantes → journal.

    ``reseau=False`` (ou DEMO_MODE=1) : aucune requête, on travaille sur les barres déjà stockées.
    Écrit ``decisions_paper.csv`` puis ``journal_paper_trading.csv`` dans ``dossier``
    (défaut ``reports/d08/``). Retourne {mise_a_jour, registre, journal, en_attente}.
    """
    dossier = Path(dossier) if dossier is not None else DOSSIER
    mise_a_jour = None
    if reseau and os.environ.get("DEMO_MODE", "0") != "1":
        mise_a_jour = mettre_a_jour_barres(telechargeur, chemin_paper, snapshot, maintenant)
    barres = charger_barres(snapshot, chemin_paper)
    registre = completer_registre(barres, lire_registre(dossier / REGISTRE.name), debut=debut,
                                  jusqu_a=jusqu_a, maintenant=maintenant, mode=mode)
    ecrire_registre(registre, dossier / REGISTRE.name)
    journal = reconstruire_journal(registre, barres)
    if journal is not None:
        journal.to_csv(dossier / JOURNAL.name, index=False)
    return {"mise_a_jour": mise_a_jour, "registre": registre, "journal": journal,
            "en_attente": ordre_en_attente(registre, journal)}


def _resume(res: dict) -> str:
    lignes = []
    m = res["mise_a_jour"]
    if m is not None:
        lignes.append(f"Données : {m['ajoutees']} séance(s) ajoutée(s), dernière séance connue "
                      f"{m['derniere_seance'].date()}.")
    j = res["journal"]
    if j is None:
        lignes.append("Journal : aucune séance suivie pour l'instant (la première décision attend son ouverture).")
    else:
        from . import strategy as S
        e = etat_portefeuille(j, S.strategy_config()["capital"])
        lignes.append(f"Journal : {e['n_seances']} séance(s), dont {n_seances_directes(j)} en direct "
                      f"(minimum du cahier : {SEANCES_DIRECT_MINIMUM}) — valeur {e['valeur']:,.2f} $ "
                      f"({e['performance_pct']:+.2f} %), {e['n_ordres']} ordre(s).")
    a = res["en_attente"]
    if a is None:
        lignes.append("Aucune décision en attente.")
    else:
        ordre = "rester en liquidités" if a["rester_liquide"] else {"acheter": "ACHETER", "vendre": "VENDRE",
                                                                  "rien": "aucun ordre"}[a["sens"]]
        lignes.append(f"Décision du {pd.Timestamp(a['date_decision']).date()} pour la séance du "
                      f"{pd.Timestamp(a['date_execution']).date()} ({a['mode']}) : {ordre}, poids visé "
                      f"{100 * a['w_execute']:.0f} %, prévision {a['prevision_pct']:+.3f} %/jour.")
        lignes.append("Motif : " + str(a["motif"]))
        if a["mode"] == "direct":
            lignes.append("À FAIRE MAINTENANT : git add reports/d08 data/paper, git commit, git push — "
                          "AVANT l'ouverture de la séance (14 h 30 UTC l'hiver, 13 h 30 UTC l'été).")
    return "\n".join(lignes)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.paper_trading", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="commande", required=True)
    p_jour = sub.add_parser("jour", help="données + décisions manquantes + journal")
    p_jour.add_argument("--sans-reseau", action="store_true", help="ne pas télécharger de données")
    p_jour.add_argument("--debut", help="date de la première décision (registre vide seulement)")
    p_etat = sub.add_parser("etat", help="affiche l'état sans rien écrire")
    p_rejeu = sub.add_parser("rejeu", help="rejeu sur des séances passées, dans reports/d08/rejeu/")
    p_rejeu.add_argument("--debut", required=True)
    p_rejeu.add_argument("--fin", required=True)
    p_rejeu.add_argument("--dossier", default=str(DOSSIER / "rejeu"))
    a = parser.parse_args(argv)
    try:
        if a.commande == "jour":
            res = jour(reseau=not a.sans_reseau, debut=a.debut)
        elif a.commande == "rejeu":
            res = jour(reseau=False, debut=a.debut, jusqu_a=a.fin, dossier=a.dossier, mode="rejeu")
        else:
            barres = charger_barres()
            registre = lire_registre()
            journal = reconstruire_journal(registre, barres)
            res = {"mise_a_jour": None, "registre": registre, "journal": journal,
                   "en_attente": ordre_en_attente(registre, journal)}
    except (JournalIncomplet, GelModifie, ValueError, RuntimeError, FileNotFoundError, NotImplementedError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 1
    print(_resume(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
