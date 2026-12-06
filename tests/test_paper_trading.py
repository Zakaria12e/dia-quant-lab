"""Tests D08 : paper trading (src/paper_trading.py).

Ce qu'ils garantissent
----------------------
- le moteur de paper trading donne les MÊMES chiffres que le backtest D06 sur les
  séances du backtest (même modèle gelé, même règle, même exécution) ;
- une décision n'utilise aucune donnée postérieure à sa date ;
- le registre ne s'écrit qu'en ajoutant, une décision n'existe qu'une fois, et un
  changement des fichiers gelés ou une séance manquante arrêtent le suivi ;
- le raccord des nouveaux prix refuse un ajustement incohérent ;
- le journal a le format que lit la vue 06 de l'application.

Les séances « nouvelles » des tests sont FABRIQUÉES (marche aléatoire fixée par une graine)
pour ne dépendre ni du réseau ni de la date du jour : elles ne servent qu'à exercer le code.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import paper_trading as PT

RACINE = Path(__file__).resolve().parent.parent
D06 = RACINE / "reports" / "d06"
CHEMIN_MODELE = RACINE / "models" / "prevision_foret.joblib"
SEANCES_FABRIQUEES = ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05"]   # lundi à jeudi, jours ouvrés

pytestmark = pytest.mark.skipif(not CHEMIN_MODELE.exists(), reason="modèle gelé absent : exécuter le notebook D06")


# ---------------------------------------------------------------------------
# Données communes
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def barres():
    """Barres réelles du snapshot gelé (aucune barre de paper trading)."""
    return PT.charger_barres(chemin_paper=RACINE / "data" / "paper" / "absent.parquet")


@pytest.fixture(scope="module")
def outils():
    return PT._outils_gel()


def fabriquer_barres(derniere, dates, graine=7, echelle=1.0) -> pd.DataFrame:
    """Barres DIA et SPY fabriquées pour ``dates``, à partir des dernières clôtures connues."""
    rng = np.random.default_rng(graine)
    base = PT.charger_barres(chemin_paper=RACINE / "data" / "paper" / "absent.parquet")
    lignes = []
    for ticker in ("DIA", "SPY"):
        prix = float(base.loc[(base["ticker"] == ticker) & (base["date"] == pd.Timestamp(derniere)), "close"].iloc[0])
        for d in dates:
            prix *= float(np.exp(rng.normal(0, 0.008)))
            lignes.append({"date": pd.Timestamp(d), "ticker": ticker, "open": prix * 0.999 * echelle,
                           "high": prix * 1.004 * echelle, "low": prix * 0.996 * echelle,
                           "close": prix * echelle, "volume": 1_000_000})
    return pd.DataFrame(lignes)


def telechargeur_fabrique(barres_nouvelles: pd.DataFrame, echelle_historique: float = 0.97):
    """Faux téléchargeur Yahoo : historique réajusté d'un facteur constant + barres nouvelles."""
    def telecharger(debut, fin):
        base = PT.charger_barres(chemin_paper=RACINE / "data" / "paper" / "absent.parquet")
        vieux = base.loc[base["date"] >= pd.Timestamp(debut)].copy()
        for col in ("open", "high", "low", "close"):
            vieux[col] = vieux[col] * echelle_historique
        # les nouvelles barres sont déjà sur l'échelle « Yahoo du jour » (= celle de l'historique réajusté)
        return pd.concat([vieux, barres_nouvelles], ignore_index=True)
    return telecharger


# ---------------------------------------------------------------------------
# Horloge et calendrier
# ---------------------------------------------------------------------------

def test_ouverture_utc_heure_d_hiver_et_d_ete():
    assert PT.ouverture_utc("2026-12-07") == pd.Timestamp("2026-12-07 14:30", tz="UTC")
    assert PT.ouverture_utc("2026-07-01") == pd.Timestamp("2026-07-01 13:30", tz="UTC")


def test_seance_terminee_seulement_apres_16h15_new_york():
    assert not PT.seance_terminee("2026-11-02", "2026-11-02 20:00:00+00:00")     # 15 h à New York
    assert PT.seance_terminee("2026-11-02", "2026-11-02 21:30:00+00:00")         # 16 h 30 (heure d'hiver : +5)


def test_la_prochaine_seance_saute_le_noel_2026():
    from src import risk as R
    assert R.seance_suivante(pd.Timestamp("2026-12-24")) == pd.Timestamp("2026-12-28")


# ---------------------------------------------------------------------------
# Raccord des nouveaux prix
# ---------------------------------------------------------------------------

def test_raccord_garde_les_rendements_et_recale_le_niveau(barres):
    dernieres = barres.loc[barres["date"] == barres["date"].max()].set_index("ticker")["close"]
    nouvelles = fabriquer_barres(barres["date"].max(), SEANCES_FABRIQUEES[:2], echelle=0.97)
    recu = telechargeur_fabrique(nouvelles)(barres["date"].max() - pd.Timedelta(days=7), None)
    out = PT.raccorder(barres, recu)
    assert set(out["date"]) == {pd.Timestamp(d) for d in SEANCES_FABRIQUEES[:2]}
    for ticker in ("DIA", "SPY"):
        brut = nouvelles.loc[nouvelles["ticker"] == ticker].sort_values("date")["close"].to_numpy()
        recale = out.loc[out["ticker"] == ticker].sort_values("date")["close"].to_numpy()
        np.testing.assert_allclose(recale / brut, recale[0] / brut[0], rtol=1e-12)         # facteur constant
        premiere = recale[0] / dernieres[ticker]
        assert premiere == pytest.approx(brut[0] / (dernieres[ticker] * 0.97), rel=1e-12)  # rendement du téléchargement


def test_raccord_refuse_un_ajustement_incoherent(barres):
    nouvelles = fabriquer_barres(barres["date"].max(), SEANCES_FABRIQUEES[:2])
    recu = telechargeur_fabrique(nouvelles)(barres["date"].max() - pd.Timedelta(days=7), None)
    masque = (recu["ticker"] == "DIA") & (recu["date"] == barres["date"].max())
    recu.loc[masque, "close"] *= 1.01                                                      # dividende « fantôme » de 1 %
    with pytest.raises(ValueError, match="ajustement incohérent"):
        PT.raccorder(barres, recu)


def test_raccord_refuse_un_telechargement_sans_recouvrement(barres):
    nouvelles = fabriquer_barres(barres["date"].max(), SEANCES_FABRIQUEES[:2])
    with pytest.raises(ValueError, match="recouvre"):
        PT.raccorder(barres, nouvelles)


def test_mise_a_jour_n_ajoute_que_les_seances_closes_et_une_seule_fois(tmp_path, barres):
    nouvelles = fabriquer_barres(barres["date"].max(), SEANCES_FABRIQUEES[:3])
    tele = telechargeur_fabrique(nouvelles)
    chemin = tmp_path / "paper" / "barres.parquet"
    # le lundi 2 et le mardi 3 sont clos, le mercredi 4 est en cours (15 h à New York)
    maintenant = "2026-11-04 20:00:00+00:00"
    r = PT.mettre_a_jour_barres(tele, chemin, maintenant=maintenant)
    assert r["ajoutees"] == 2 and r["derniere_seance"] == pd.Timestamp("2026-11-03")
    stockees = pd.read_parquet(chemin)
    assert sorted(stockees["date"].unique()) == [pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-03")]
    avant = stockees.copy()
    r2 = PT.mettre_a_jour_barres(tele, chemin, maintenant=maintenant)             # relance : rien de nouveau
    assert r2["ajoutees"] == 0
    pd.testing.assert_frame_equal(pd.read_parquet(chemin), avant)
    PT.mettre_a_jour_barres(tele, chemin, maintenant="2026-11-04 22:00:00+00:00")  # la séance du 4 est close
    assert sorted(pd.read_parquet(chemin)["date"].unique())[-1] == pd.Timestamp("2026-11-04")


# ---------------------------------------------------------------------------
# Décision : anti-fuite et équivalence avec le backtest D06
# ---------------------------------------------------------------------------

def test_decision_n_utilise_aucune_donnee_posterieure(barres, outils):
    t = pd.Timestamp("2026-03-02")
    propre = PT.decider_seance(barres, t, outils=outils)
    sabote = barres.copy()
    futur = sabote["date"] > t
    for col in ("open", "high", "low", "close"):
        sabote.loc[futur, col] = sabote.loc[futur, col] * 7.0                             # prix futurs absurdes
    assert PT.decider_seance(sabote, t, outils=outils) == propre
    assert propre["date_decision"] == t and propre["date_execution"] == pd.Timestamp("2026-03-03")


def test_decision_ne_change_pas_si_la_derniere_cloture_change_ailleurs(barres, outils):
    """Contre-épreuve : la décision DÉPEND bien de la clôture de t (le test précédent n'est pas vide)."""
    t = pd.Timestamp("2026-03-02")
    base = PT.decider_seance(barres, t, outils=outils)
    modifie = barres.copy()
    modifie.loc[(modifie["date"] == t) & (modifie["ticker"] == "DIA"), "close"] *= 0.95
    assert PT.decider_seance(modifie, t, outils=outils)["prevision_pct"] != base["prevision_pct"]


def test_prevision_du_paper_trading_egale_celle_de_d05(barres, outils):
    """Sur une séance du test, le modèle gelé fait la même prévision que les CSV de D05 (donc que D06)."""
    csv = pd.read_csv(RACINE / "reports" / "d05" / "previsions_datees_test.csv", index_col="date", parse_dates=True)
    colonne = [c for c in csv.columns if c.lower().startswith("for")][0]
    cible = pd.Timestamp("2026-06-17")
    t = barres.loc[barres["date"] < cible, "date"].max()
    d = PT.decider_seance(barres, t, outils=outils)
    assert d["date_execution"] == cible
    assert d["prevision_pct"] == pytest.approx(100 * csv.at[cible, colonne], abs=1e-12)


def _courbe_et_trades_d06():
    courbe = pd.read_csv(D06 / "courbe_capital.csv", parse_dates=["date"])
    courbe = courbe[(courbe["strategie"] == "Foret") & (courbe["fenetre"] == "test")].set_index("date")
    trades = pd.read_csv(D06 / "journal_trades_test.csv", parse_dates=["date_decision", "date_execution"])
    return courbe, trades


def test_rejeu_egal_backtest_d06_sur_les_premieres_seances(barres, tmp_path):
    """Le paper trading rejoue le début du test de D06 : mêmes valeurs, mêmes trades, au centime près."""
    registre = PT.completer_registre(barres, PT.lire_registre(tmp_path / "x.csv"), debut="2024-12-31",
                                     jusqu_a="2025-03-14", mode="rejeu")
    journal = PT.reconstruire_journal(registre, barres)
    courbe, trades = _courbe_et_trades_d06()
    attendu = courbe.loc[journal["date_seance"], "valeur"].to_numpy()
    np.testing.assert_allclose(journal["valeur"].to_numpy(), attendu, rtol=1e-9)
    np.testing.assert_allclose(journal["cash"].to_numpy(), courbe.loc[journal["date_seance"], "cash"].to_numpy(),
                               rtol=1e-9, atol=1e-6)
    echanges = journal[journal["sens"] != "rien"]
    ref = trades[trades["date_execution"] <= journal["date_seance"].max()]
    assert list(echanges["date_seance"]) == list(ref["date_execution"])
    np.testing.assert_allclose(echanges["quantite_echangee"].to_numpy(), ref["quantite"].to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(echanges["prix_execute"].to_numpy(), ref["prix_execute"].to_numpy(), rtol=1e-12)
    assert len(echanges) >= 5                                                              # le test n'est pas vide


@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="rejeu complet (~5 min) : RUN_SLOW=1")
def test_rejeu_complet_egal_backtest_d06(barres, tmp_path):
    registre = PT.completer_registre(barres, PT.lire_registre(tmp_path / "x.csv"), debut="2024-12-31",
                                     jusqu_a="2026-10-28", mode="rejeu")
    journal = PT.reconstruire_journal(registre, barres)
    courbe, trades = _courbe_et_trades_d06()
    assert len(journal) == len(courbe) == 458
    np.testing.assert_allclose(journal["valeur"].to_numpy(), courbe["valeur"].to_numpy(), rtol=1e-9)
    assert int((journal["sens"] != "rien").sum()) == len(trades) == 137


# ---------------------------------------------------------------------------
# Registre, mode direct / rattrapage, journal
# ---------------------------------------------------------------------------

def etendre(tmp_path, barres, n=2, echelle=1.0):
    """Écrit n séances fabriquées dans un magasin de barres de test ; retourne son chemin."""
    chemin = tmp_path / "paper" / "barres.parquet"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fabriquer_barres(barres["date"].max(), SEANCES_FABRIQUEES[:n], echelle=echelle).to_parquet(chemin, index=False)
    return chemin


def test_premiere_decision_en_direct_puis_idempotence(tmp_path):
    avant_ouverture = "2026-11-02 12:00:00+00:00"                                          # 07 h 00 à New York
    r = PT.jour(reseau=False, dossier=tmp_path, chemin_paper=tmp_path / "absent.parquet", maintenant=avant_ouverture)
    reg = r["registre"]
    assert len(reg) == 1 and reg.at[0, "mode"] == "direct"
    assert reg.at[0, "date_decision"] == pd.Timestamp("2026-10-30") and reg.at[0, "date_execution"] == pd.Timestamp("2026-11-02")
    assert r["journal"] is None and r["en_attente"]["date_execution"] == pd.Timestamp("2026-11-02")
    octets = (tmp_path / "decisions_paper.csv").read_bytes()
    PT.jour(reseau=False, dossier=tmp_path, chemin_paper=tmp_path / "absent.parquet", maintenant=avant_ouverture)
    assert (tmp_path / "decisions_paper.csv").read_bytes() == octets                      # rien n'a changé


def test_decision_ecrite_apres_l_ouverture_est_un_rattrapage(tmp_path):
    apres_ouverture = "2026-11-02 18:00:00+00:00"
    reg = PT.jour(reseau=False, dossier=tmp_path, chemin_paper=tmp_path / "absent.parquet",
                  maintenant=apres_ouverture)["registre"]
    assert reg.at[0, "mode"] == "rattrapage"


def test_registre_ajoute_sans_jamais_reecrire_et_journal_suit(tmp_path, barres):
    absent = tmp_path / "absent.parquet"
    PT.jour(reseau=False, dossier=tmp_path, chemin_paper=absent, maintenant="2026-11-02 12:00:00+00:00")
    premiere_version = (tmp_path / "decisions_paper.csv").read_bytes()
    chemin = etendre(tmp_path, barres, n=2)
    r = PT.jour(reseau=False, dossier=tmp_path, chemin_paper=chemin, maintenant="2026-11-04 12:00:00+00:00")
    nouvelle_version = (tmp_path / "decisions_paper.csv").read_bytes()
    assert nouvelle_version.startswith(premiere_version.split(b"\n", 1)[0])                # même en-tête
    ancienne_ligne = premiere_version.splitlines()[1]
    assert nouvelle_version.splitlines()[1] == ancienne_ligne                              # 1re décision intacte
    reg = r["registre"]
    assert list(reg["date_execution"]) == [pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-03"), pd.Timestamp("2026-11-04")]
    assert list(reg["mode"]) == ["direct", "rattrapage", "direct"]                         # 2 nov. et 3 nov. déjà ouverts
    j = r["journal"]
    assert list(j["date_seance"]) == [pd.Timestamp("2026-11-02"), pd.Timestamp("2026-11-03")]
    assert PT.n_seances_directes(j) == 1
    assert r["en_attente"]["date_execution"] == pd.Timestamp("2026-11-04")


def test_journal_au_format_de_l_application(tmp_path, barres):
    absent = tmp_path / "absent.parquet"
    PT.jour(reseau=False, dossier=tmp_path, chemin_paper=absent, maintenant="2026-11-02 12:00:00+00:00")
    chemin = etendre(tmp_path, barres, n=2)
    PT.jour(reseau=False, dossier=tmp_path, chemin_paper=chemin, maintenant="2026-11-03 12:00:00+00:00")
    j = PT.charger_journal(tmp_path / "journal_paper_trading.csv")                         # lecteur de la vue 06
    assert set(PT.COLONNES) <= set(j.columns) and len(j) == 2
    e = PT.etat_portefeuille(j, 100_000.0)
    assert e["n_seances"] == 2 and e["valeur"] == pytest.approx(j["valeur"].iloc[-1])
    assert ((j["w"] >= 0) & (j["w"] <= 1 + 1e-9)).all() and (j["cash"] >= -1e-9).all() and (j["quantite"] >= 0).all()
    assert set(j["sens"]) <= {"acheter", "vendre", "rien"}


def test_ordre_execute_a_l_ouverture_avec_les_couts_de_d06(tmp_path, barres):
    """Si la première décision est un achat, il est exécuté à l'ouverture de la séance, avec 0,05 % + 0,05 %."""
    reg = PT.lire_registre(tmp_path / "x.csv")
    reg = PT.completer_registre(barres, reg, debut="2024-12-31", jusqu_a="2025-01-02", mode="rejeu")
    journal = PT.reconstruire_journal(reg, barres)
    premiere = journal.iloc[0]
    assert premiere["sens"] == "acheter" and premiere["date_seance"] == pd.Timestamp("2025-01-02")
    ouverture = float(barres.loc[(barres["ticker"] == "DIA") & (barres["date"] == premiere["date_seance"]), "open"].iloc[0])
    assert premiere["prix_execute"] == pytest.approx(ouverture * 1.0005, rel=1e-12)
    montant = premiere["quantite_echangee"] * ouverture
    assert premiere["frais_usd"] == pytest.approx(0.0005 * montant, rel=1e-9)
    assert premiere["glissement_usd"] == pytest.approx(0.0005 * montant, rel=1e-9)
    assert premiere["cash"] >= 0


def test_une_seance_sans_decision_arrete_le_journal(tmp_path, barres):
    reg = PT.completer_registre(barres, PT.lire_registre(tmp_path / "x.csv"), debut="2025-01-02",
                                jusqu_a="2025-01-10", mode="rejeu")
    trou = reg[reg["date_execution"] != pd.Timestamp("2025-01-07")]
    with pytest.raises(PT.JournalIncomplet, match="2025-01-07"):
        PT.reconstruire_journal(trou, barres)


def test_changement_des_fichiers_geles_arrete_le_suivi(tmp_path, barres):
    reg = PT.completer_registre(barres, PT.lire_registre(tmp_path / "x.csv"), debut="2025-01-02",
                                jusqu_a="2025-01-03", mode="rejeu")
    reg.loc[reg.index[-1], "gel_sha256"] = "0000000000000000"
    with pytest.raises(PT.GelModifie):
        PT.completer_registre(barres, reg, jusqu_a="2025-01-06", mode="rejeu")


def test_empreinte_gel_ignore_les_fins_de_ligne_des_json(tmp_path):
    from src import strategy as S
    crlf = tmp_path / "p.json"
    crlf.write_bytes(S.PARAMS_PATH.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert PT._json_canonique(crlf) == PT._json_canonique(S.PARAMS_PATH)


def test_source_sans_modele_gele_est_refusee():
    with pytest.raises(NotImplementedError, match="MLP"):
        PT._outils_gel("MLP")


def test_registre_incomplet_est_refuse(tmp_path):
    pd.DataFrame({"date_decision": ["2026-11-02"]}).to_csv(tmp_path / "r.csv", index=False)
    with pytest.raises(ValueError, match="colonnes absentes"):
        PT.lire_registre(tmp_path / "r.csv")
    assert PT.lire_registre(tmp_path / "absent.csv").empty


def test_ecriture_du_registre_refuse_de_modifier_une_decision_deja_enregistree(tmp_path, barres):
    reg = PT.completer_registre(barres, PT.lire_registre(tmp_path / "x.csv"), debut="2025-01-02",
                                jusqu_a="2025-01-06", mode="rejeu")
    chemin = tmp_path / "decisions.csv"
    PT.ecrire_registre(reg.iloc[:1], chemin)
    PT.ecrire_registre(reg, chemin)                                                        # ajout : accepté
    falsifie = reg.copy()
    falsifie.loc[0, "prevision_pct"] += 0.001
    with pytest.raises(ValueError, match="déjà enregistrée"):
        PT.ecrire_registre(falsifie, chemin)
    assert PT.lire_registre(chemin)["prevision_pct"].tolist() == reg["prevision_pct"].tolist()   # lecture sans perte


def test_lecture_de_la_reponse_yahoo_donne_le_format_long(monkeypatch):
    """Le téléchargeur Yahoo lit la forme MultiIndex (champ, ticker) comme data.download_snapshot."""
    import yfinance

    dates = pd.to_datetime(["2026-11-02", "2026-11-03"])
    colonnes = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["DIA", "SPY"]],
                                          names=["Price", "Ticker"])
    brut = pd.DataFrame(np.arange(1, 21, dtype=float).reshape(2, 10), index=pd.Index(dates, name="Date"),
                        columns=colonnes)
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: brut)
    monkeypatch.delenv("DEMO_MODE", raising=False)
    out = PT._telecharger_yfinance(pd.Timestamp("2026-10-30"))
    assert list(out.columns) == PT.COLONNES_BARRES and len(out) == 4
    assert set(out["ticker"]) == {"DIA", "SPY"} and set(out["date"]) == set(dates)
    ligne = out[(out["ticker"] == "DIA") & (out["date"] == dates[0])].iloc[0]
    assert (ligne["close"], ligne["open"]) == (1.0, 7.0)


def test_pas_de_telechargement_en_mode_demonstration(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    with pytest.raises(RuntimeError, match="DEMO_MODE"):
        PT._telecharger_yfinance(pd.Timestamp("2026-10-30"))


def _decision_type(**kw):
    base = {"ordre": True, "w_avant": 0.0, "w_execute": 0.5, "sens": "acheter"}
    base.update(kw)
    return base


def test_ordre_propose_achat_depuis_le_cash_sans_journal():
    o = PT.ordre_propose(_decision_type(), None, capital=100_000.0, dernier_cours=400.0)
    assert o["sens"] == "acheter" and o["valeur_portefeuille"] == 100_000.0
    assert o["montant_usd"] == pytest.approx(50_000.0) and o["parts"] == pytest.approx(125.0)
    assert o["cash_apres_usd"] == pytest.approx(50_000.0)


def test_ordre_propose_vente_et_absence_d_ordre_utilisent_la_valeur_du_journal():
    journal = pd.DataFrame({"valeur": [100_000.0, 110_000.0]})
    vente = PT.ordre_propose(_decision_type(w_avant=1.0, w_execute=0.0, sens="vendre"), journal, 100_000.0, 440.0)
    assert vente["montant_usd"] == pytest.approx(110_000.0) and vente["parts"] == pytest.approx(250.0)
    assert vente["cash_apres_usd"] == pytest.approx(110_000.0)
    rien = PT.ordre_propose(_decision_type(ordre=False, w_avant=1.0, w_execute=1.0, sens="rien"),
                            journal, 100_000.0, 440.0)
    assert rien["montant_usd"] == 0.0 and rien["parts"] == 0.0 and rien["cash_apres_usd"] == pytest.approx(0.0)
