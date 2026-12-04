"""Tests D06 : frais, glissement, calendrier, exposition, anti-fuite, alignement
des prévisions, buy-and-hold, coûts doublés, hystérésis et bande, décision du jour.

Les dates et les prix viennent du snapshot réel (calendrier de bourse réel :
week-ends et jours fériés absents). Les prévisions sont soit les CSV de
D03/D05, soit des prévisions aléatoires datées sur ce calendrier.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import backtest as B
from src import risk as R
from src import strategy as S

FRAIS = 0.0005          # 0,05 % par côté (frozen.yaml)
GLISSEMENT = 0.0005     # 0,05 % par côté (frozen.yaml)
PARAMS = {"seuil_entree_pct": 0.02, "seuil_sortie_pct": -0.02,
          "vol_cible_pct": 1.0, "bande_rebalancement": 0.10}


# ---------------------------------------------------------------------------
# Données communes
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ohlc():
    return S.charger_ohlc()


@pytest.fixture(scope="module")
def risque(ohlc):
    return R.risk_series(R.rendements_pct(ohlc["close"]))


@pytest.fixture(scope="module")
def signaux():
    return S.charger_signaux()


def _signal_aleatoire(ohlc, debut, fin, seed=0, echelle=0.15):
    """Prévisions aléatoires en %, indexées par date CIBLE (séances réelles)."""
    cal = ohlc.index
    dates = cal[(cal >= pd.Timestamp(debut)) & (cal <= pd.Timestamp(fin))]
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.02, echelle, len(dates)), index=dates, name="mu_pct")


def _decision(ohlc, date_decision, w, motif="test"):
    """Une décision manuelle exécutée à la séance suivante réelle."""
    cal = ohlc.index
    t = pd.Timestamp(date_decision)
    return {"date_decision": t, "date_execution": cal[cal.get_loc(t) + 1],
            "w_execute": w, "ordre": True, "motif": motif}


def _decisions(lignes):
    return pd.DataFrame(lignes).set_index("date_decision")


def _risque_manuel(ohlc, dates_cibles, sigmas, var95=1000.0):
    """Risque D04 fictif : σ imposé, prévu à la séance précédente."""
    cal = ohlc.index
    idx = pd.DatetimeIndex(dates_cibles)
    return pd.DataFrame({
        "date_prevision": [cal[cal.get_loc(d) - 1] for d in idx],
        "sigma_pct": sigmas, "var95_usd": var95,
    }, index=idx)


# ---------------------------------------------------------------------------
# 1. Frais
# ---------------------------------------------------------------------------

def test_frais_achat_10000_usd(ohlc):
    """Un achat de 10 000 $ coûte exactement 5 $ de frais et 5 $ de glissement."""
    c = B.couts_transaction(10_000)
    assert c["frais_usd"] == pytest.approx(5.0, abs=1e-12)
    assert c["glissement_usd"] == pytest.approx(5.0, abs=1e-12)

    # Par le moteur : 10 010 $ investis à 100 % → montant = 10 010 / 1,001 = 10 000 $.
    dec = _decisions([_decision(ohlc, "2024-03-01", 1.0)])
    sim = B.simuler(dec, ohlc, capital=10_010)
    j = sim["journal"]
    assert len(j) == 1
    assert j["montant_usd"].iloc[0] == pytest.approx(10_000, abs=1e-9)
    assert j["frais_usd"].iloc[0] == pytest.approx(5.0, abs=1e-9)
    assert j["glissement_usd"].iloc[0] == pytest.approx(5.0, abs=1e-9)
    assert sim["courbe"]["cash"].iloc[0] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 2. Glissement
# ---------------------------------------------------------------------------

def test_glissement_achat_plus_cher_vente_moins_cher(ohlc):
    dec = _decisions([_decision(ohlc, "2024-03-01", 1.0), _decision(ohlc, "2024-03-08", 0.0)])
    j = B.simuler(dec, ohlc)["journal"]
    achat, vente = j.iloc[0], j.iloc[1]
    assert achat["sens"] == "achat" and vente["sens"] == "vente"
    assert achat["prix_execute"] > achat["prix_ouverture"]
    assert vente["prix_execute"] < vente["prix_ouverture"]
    assert achat["prix_execute"] == pytest.approx(achat["prix_ouverture"] * (1 + GLISSEMENT), rel=1e-12)
    assert vente["prix_execute"] == pytest.approx(vente["prix_ouverture"] * (1 - GLISSEMENT), rel=1e-12)
    # le prix d'ouverture est bien celui de la séance d'exécution
    for _, t in j.iterrows():
        assert t["prix_ouverture"] == ohlc.loc[t["date_execution"], "open"]


# ---------------------------------------------------------------------------
# 3. Calendrier
# ---------------------------------------------------------------------------

def test_calendrier_vendredi_et_jour_ferie(ohlc, risque):
    """Décision du vendredi → lundi ; veille du 4 juillet → séance d'après ; jamais le jour même."""
    cal = ohlc.index
    vendredi, lundi = pd.Timestamp("2024-07-05"), pd.Timestamp("2024-07-08")
    veille, apres_ferie = pd.Timestamp("2024-07-03"), pd.Timestamp("2024-07-05")
    assert vendredi.dayofweek == 4 and vendredi in cal and lundi in cal
    assert pd.Timestamp("2024-07-04") not in cal          # Independence Day
    assert pd.Timestamp("2024-07-06") not in cal          # week-end

    # Prévision de date cible = date d'exécution ; décision = séance précédente réelle.
    signal = pd.Series([1.0, 1.0], index=pd.DatetimeIndex([apres_ferie, lundi]))
    dec = S.decider(signal, risque, cal, 0.0, 0.0)
    assert list(dec.index) == [veille, vendredi]
    assert list(dec["date_execution"]) == [apres_ferie, lundi]
    assert (dec["date_execution"] > dec.index).all()

    # Le moteur exécute à l'ouverture de la séance suivante réelle.
    lignes = [_decision(ohlc, veille, 1.0), _decision(ohlc, vendredi, 0.0)]
    j = B.simuler(_decisions(lignes), ohlc)["journal"]
    assert list(j["date_execution"]) == [apres_ferie, lundi]
    assert list(j["date_decision"]) == [veille, vendredi]

    # Exécution le jour même, ou en sautant une séance : refusée.
    meme_jour = _decisions([{**_decision(ohlc, vendredi, 1.0), "date_execution": vendredi}])
    with pytest.raises(ValueError):
        B.simuler(meme_jour, ohlc, debut=vendredi, fin=lundi)
    saute = _decisions([{**_decision(ohlc, veille, 1.0), "date_execution": lundi}])
    with pytest.raises(ValueError):
        B.simuler(saute, ohlc, debut=veille, fin=lundi)


# ---------------------------------------------------------------------------
# 4. Exposition
# ---------------------------------------------------------------------------

def test_exposition_simulation_aleatoire(ohlc, risque):
    """cash ≥ 0, quantité ≥ 0, 0 ≤ w ≤ 1 sur toute une simulation aléatoire."""
    rng = np.random.default_rng(7)
    signal = _signal_aleatoire(ohlc, "2023-01-03", "2024-12-31", seed=7, echelle=0.3)
    for _ in range(5):
        params = {"seuil_entree_pct": float(rng.uniform(0, 0.1)),
                  "seuil_sortie_pct": float(rng.uniform(-0.1, 0)),
                  "vol_cible_pct": [None, 0.8, 1.0][rng.integers(3)],
                  "bande_rebalancement": float(rng.choice([0.0, 0.1, 0.25]))}
        dec = S.decider(signal, risque, ohlc.index, **params, budget_var95_usd=2000)
        assert dec["w_cible"].between(0, 1).all() and dec["w_execute"].between(0, 1).all()
        sim = B.simuler(dec, ohlc)
        c, j = sim["courbe"], sim["journal"]
        assert (c["cash"] >= 0).all() and (c["quantite"] >= 0).all()
        assert c["w"].between(0, 1 + 1e-12).all()
        assert j["w_apres"].between(0, 1 + 1e-12).all()

    # Poids demandés hors de [0, 1], au hasard : le moteur les borne.
    jours = ohlc.index[(ohlc.index >= "2024-01-02") & (ohlc.index <= "2024-06-28")]
    lignes = [_decision(ohlc, t, float(rng.uniform(-1, 2))) for t in jours[:-1]]
    sim = B.simuler(_decisions(lignes), ohlc)
    c = sim["courbe"]
    assert (c["cash"] >= 0).all() and (c["quantite"] >= 0).all()
    assert c["w"].between(0, 1 + 1e-12).all()


def test_exposition_poids_hors_bornes_borne(ohlc):
    """Un signal qui demanderait w > 1 ou w < 0 est borné à 1 ou à 0."""
    dec = _decisions([_decision(ohlc, "2024-03-01", 1.5), _decision(ohlc, "2024-03-08", -0.3)])
    j = B.simuler(dec, ohlc)["journal"]
    assert j["w_apres"].iloc[0] == pytest.approx(1.0, abs=1e-12)
    assert j["w_apres"].iloc[1] == pytest.approx(0.0, abs=1e-12)
    # côté règle : poids_risque reste dans [0, 1] quels que soient σ et la VaR
    assert S.poids_risque(0.1, 50.0, vol_cible_pct=1.0, budget_var95_usd=2000) == 1.0
    assert 0 <= S.poids_risque(9.0, 20_000.0, vol_cible_pct=1.0, budget_var95_usd=2000) <= 1
    assert S.poids_risque(float("nan"), 1000.0, vol_cible_pct=1.0, budget_var95_usd=2000) == 0.0


# ---------------------------------------------------------------------------
# 5. Anti-fuite
# ---------------------------------------------------------------------------

def test_anti_fuite_falsification_apres_cut(ohlc, risque):
    """Prix BRUTS et prévisions falsifiés après cut : décisions et portefeuille
    jusqu'à cut inclus restent IDENTIQUES.

    La décision de cut utilise légitimement la prévision de date cible cut+1
    (faite à cut) : on falsifie les prévisions faites APRÈS cut, c'est-à-dire
    de date cible > séance suivant cut, et les prix de date > cut.
    """
    cal = ohlc.index
    cut = pd.Timestamp("2024-06-14")
    apres_cut = cal[cal.get_loc(cut) + 1]
    signal = _signal_aleatoire(ohlc, "2024-01-02", "2024-12-31", seed=3, echelle=0.3)
    rng = np.random.default_rng(11)

    faux_ohlc = ohlc.copy()
    futur = faux_ohlc.index > cut
    facteur = rng.uniform(0.7, 1.3, futur.sum())
    for col in ("open", "high", "low", "close"):
        faux_ohlc.loc[futur, col] = faux_ohlc.loc[futur, col].to_numpy() * facteur
    faux_signal = signal.copy()
    faux_signal[faux_signal.index > apres_cut] = rng.normal(0, 1, (faux_signal.index > apres_cut).sum())
    faux_risque = R.risk_series(R.rendements_pct(faux_ohlc["close"]))   # recalculé sur les prix falsifiés

    def executer(o, s, r):
        dec = S.decider(s, r, o.index, **PARAMS, budget_var95_usd=2000)
        return dec, B.simuler(dec, o, debut="2024-01-02", fin="2024-12-31")

    dec, sim = executer(ohlc, signal, risque)
    fdec, fsim = executer(faux_ohlc, faux_signal, faux_risque)

    pd.testing.assert_frame_equal(dec.loc[:cut], fdec.loc[:cut])
    pd.testing.assert_frame_equal(sim["courbe"].loc[:cut], fsim["courbe"].loc[:cut])
    j, fj = sim["journal"], fsim["journal"]
    pd.testing.assert_frame_equal(j[j["date_execution"] <= cut].reset_index(drop=True),
                                  fj[fj["date_execution"] <= cut].reset_index(drop=True))
    # Le test a du mordant : après cut, tout a bien changé.
    assert not sim["courbe"].loc[apres_cut:, "valeur"].equals(fsim["courbe"].loc[apres_cut:, "valeur"])
    assert not dec.loc[apres_cut:, "prevision_pct"].equals(fdec.loc[apres_cut:, "prevision_pct"])


# ---------------------------------------------------------------------------
# 6. Alignement des prévisions
# ---------------------------------------------------------------------------

def test_alignement_colonne_date_d05_est_la_date_cible(ohlc):
    """D05 : y_vrai de la ligne « date » d est le rendement de la séance d,
    ln(C_d / C_{d−1}) — la colonne « date » est donc la date CIBLE. Idem D03."""
    close = ohlc["close"]
    r = np.log(close / close.shift(1))
    for f in ("validation", "test"):
        df = pd.read_csv(S.DOSSIER_D05 / f"previsions_datees_{f}.csv", index_col="date", parse_dates=True)
        idx = S._index_dates(df.index)
        np.testing.assert_allclose(df["y_vrai"].to_numpy(), r.reindex(idx).to_numpy(), atol=1e-12)
    d03 = pd.read_csv(S.DOSSIER_D03 / "previsions_datees.csv", index_col="date_cible", parse_dates=True)
    idx = S._index_dates(d03.index)
    np.testing.assert_allclose(d03["dia_ret_realise"].to_numpy(), r.reindex(idx).to_numpy(), atol=1e-12)
    # date_prevision de D03 = séance précédant la date cible
    prec = pd.Series(ohlc.index[:-1], index=ohlc.index[1:])
    assert (S._index_dates(d03["date_prevision"]) == prec.reindex(idx).to_numpy()).all()


def test_alignement_prevision_utilisee_en_t_est_celle_de_t_plus_1(ohlc, risque, signaux):
    cal = ohlc.index
    for source in signaux.columns:
        dec = S.decider(signaux[source], risque, cal, **PARAMS, budget_var95_usd=2000)
        suivante = pd.Series(cal[1:], index=cal[:-1]).reindex(dec.index)
        assert (dec["date_execution"].to_numpy() == suivante.to_numpy()).all()
        attendu = signaux[source].reindex(dec["date_execution"]).to_numpy()
        np.testing.assert_array_equal(dec["prevision_pct"].to_numpy(), attendu)
        # et le risque utilisé est celui prévu à t pour t+1
        np.testing.assert_array_equal(dec["sigma_pct"].to_numpy(),
                                      risque["sigma_pct"].reindex(dec["date_execution"]).to_numpy())
    # unités : prévisions en % (moyenne historique ≈ 0,04 % par jour, pas 0,0004)
    assert 0.01 < signaux["historical_mean"].mean() < 0.1


# ---------------------------------------------------------------------------
# 7. Buy-and-hold
# ---------------------------------------------------------------------------

def test_buy_and_hold_valeur_finale_calcul_manuel(ohlc):
    debut, fin = pd.Timestamp("2025-01-02"), pd.Timestamp("2026-10-29")
    ref = B.strategies_reference(ohlc, (debut, fin))
    bh, cash = ref["Buy-and-hold"], ref["Cash"]

    capital = 100_000.0
    o = ohlc.loc[debut, "open"]
    montant = capital / (1 + FRAIS + GLISSEMENT)          # tout le capital, coûts compris
    quantite = montant / o
    reste = capital - quantite * o * (1 + GLISSEMENT) - FRAIS * quantite * o
    valeur_finale = reste + quantite * ohlc.loc[fin, "close"]

    assert reste == pytest.approx(0.0, abs=1e-6)
    assert bh["courbe"]["valeur"].iloc[-1] == pytest.approx(valeur_finale, rel=1e-12)
    assert bh["courbe"].index[-1] == fin and len(bh["journal"]) == 1
    assert bh["journal"]["frais_usd"].iloc[0] == pytest.approx(FRAIS * montant, rel=1e-12)
    assert (cash["courbe"]["valeur"] == capital).all() and cash["journal"].empty


# ---------------------------------------------------------------------------
# 8. Coûts doublés
# ---------------------------------------------------------------------------

def test_couts_doubles(ohlc, risque):
    """Pour la MÊME séquence de trades, les frais totaux doublent exactement."""
    signal = _signal_aleatoire(ohlc, "2023-01-03", "2024-12-31", seed=5)
    dec = S.decider(signal, risque, ohlc.index, **PARAMS, budget_var95_usd=2000)
    sim1 = B.simuler(dec, ohlc, couts_multiplicateur=1)
    j1 = sim1["journal"]
    assert len(j1) > 10
    c1 = B.couts_journal(j1, couts_multiplicateur=1)
    c2 = B.couts_journal(j1, couts_multiplicateur=2)
    for k in ("frais_usd", "glissement_usd", "total_usd"):
        assert c2[k] == pytest.approx(2 * c1[k], rel=1e-12)
    m1 = B.metriques(sim1["courbe"], j1)
    assert c1["frais_usd"] == pytest.approx(m1["frais_usd"], rel=1e-12)

    # Re-simulation à coûts doublés : chaque trade paie 2 × 0,05 % de son montant,
    # et le nombre de trades est le même (la séquence ne dépend pas des coûts).
    j2 = B.simuler(dec, ohlc, couts_multiplicateur=2)["journal"]
    assert len(j2) == len(j1)
    np.testing.assert_allclose(j2["frais_usd"], 2 * FRAIS * j2["montant_usd"], rtol=1e-12)
    np.testing.assert_allclose(j2["glissement_usd"], 2 * GLISSEMENT * j2["montant_usd"], rtol=1e-12)


# ---------------------------------------------------------------------------
# 9. Hystérésis et bande
# ---------------------------------------------------------------------------

def test_hysteresis():
    # entre les deux seuils, la décision dépend de l'état précédent
    assert S.poids_signal(0.01, 0.02, -0.02, etat_precedent=0) == 0
    assert S.poids_signal(0.01, 0.02, -0.02, etat_precedent=1) == 1
    assert S.poids_signal(0.03, 0.02, -0.02, etat_precedent=0) == 1
    assert S.poids_signal(-0.03, 0.02, -0.02, etat_precedent=1) == 0
    with pytest.raises(ValueError):
        S.poids_signal(0.0, -0.02, 0.02, etat_precedent=0)


def test_bande_variation_010_sans_ordre(ohlc):
    """Bande 0,25 : une variation de w de 0,10 ne crée pas d'ordre ; une de 0,50
    en crée un ; une sortie complète est toujours exécutée."""
    cal = ohlc.index
    dates = cal[(cal >= "2024-03-04")][:4]
    # σ = 1 → w = 1 ; σ = 1/0,9 → w = 0,9 ; σ = 2 → w = 0,5 ; puis signal de sortie
    risque = _risque_manuel(ohlc, dates, [1.0, 1 / 0.9, 2.0, 2.0])
    signal = pd.Series([1.0, 1.0, 1.0, -1.0], index=dates)
    dec = S.decider(signal, risque, cal, seuil_entree_pct=0.0, seuil_sortie_pct=0.0,
                    vol_cible_pct=1.0, bande_rebalancement=0.25)
    assert list(dec["ordre"]) == [True, False, True, True]
    assert dec["w_cible"].iloc[1] == pytest.approx(0.9)
    assert dec["w_execute"].iloc[1] == pytest.approx(1.0)        # position maintenue
    assert "bande" in dec["motif"].iloc[1]
    assert dec["w_execute"].iloc[2] == pytest.approx(0.5)
    assert dec["w_execute"].iloc[3] == 0.0

    # Le moteur ne passe aucun ordre à la séance de la variation de 0,10.
    j = B.simuler(dec, ohlc)["journal"]
    assert dec["date_execution"].iloc[1] not in set(j["date_execution"])
    assert len(j) == 3


# ---------------------------------------------------------------------------
# 10. Décision du jour
# ---------------------------------------------------------------------------

def test_decision_today_egale_derniere_ligne_de_decider(ohlc, risque, signaux):
    for source in ("SARIMAX", "Foret"):
        dt = S.decision_today(source, params=PARAMS, signaux=signaux, ohlc=ohlc, risque=risque)
        dec = S.decider(signaux[source], risque, ohlc.index, **PARAMS,
                        budget_var95_usd=S.strategy_config()["budget_var95_usd"])
        derniere = dec.iloc[-1]
        assert dt["date_decision"] == dec.index[-1]
        for k in ("date_execution", "prevision_pct", "sigma_pct", "var95_usd", "w_cible",
                  "w_avant", "w_execute", "ordre", "motif"):
            assert dt[k] == derniere[k], k
        assert dt["quantite_cible"] == pytest.approx(
            derniere["w_execute"] * 100_000 / ohlc.loc[dec.index[-1], "close"], rel=1e-12)
        assert dt["date_execution"] > dt["date_decision"]
