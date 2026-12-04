"""Tests de l'application Streamlit (D07) en mode démonstration, avec streamlit.testing.v1.AppTest.

1. app.py et les six pages s'exécutent sans exception.
2. Chaque page affiche le bandeau DEMO et son titre.
3. Aucune requête réseau en DEMO : toute connexion hors de la machine locale et
   tout appel à yfinance lèvent une erreur ; le bouton de téléchargement est grisé.
4. Les valeurs affichées (risk_today, decision_today, Sharpe de test) sont celles
   de src/ et de reports/.
5. src/ n'importe jamais streamlit.
Plus : temps de chargement d'une page en DEMO, une fois le cache rempli (< 5 s).
"""

import ast
import json
import socket
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from streamlit.testing.v1 import AppTest

from src import data as D
from src import risk as R
from src import strategy as S
from src.affichage import formater_nombre

RACINE = Path(__file__).resolve().parent.parent
PAGES = {
    "pages/1_Market_Data.py": "01 · Market Data",
    "pages/2_Model_Laboratory.py": "02 · Model Laboratory",
    "pages/3_Risk_Management.py": "03 · Risk Management",
    "pages/4_Trading_Strategy.py": "04 · Trading Strategy",
    "pages/5_Backtesting.py": "05 · Backtesting",
    "pages/6_Paper_Trading.py": "06 · Paper Trading",
}
BANDEAU = "Mode démonstration — données gelées du 2026-11-19"
LOCALES = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def demo_sans_reseau(monkeypatch):
    """DEMO_MODE=1, et toute sortie réseau fait échouer le test."""
    monkeypatch.setenv("DEMO_MODE", "1")
    appels = []

    def interdit(*args, **kwargs):
        appels.append(args)
        raise AssertionError("Appel à yfinance en mode démonstration.")

    connect = socket.socket.connect

    def connexion_locale(self, adresse):
        hote = adresse[0] if isinstance(adresse, tuple) else adresse
        if hote not in LOCALES:
            appels.append(adresse)
            raise AssertionError(f"Requête réseau en mode démonstration : {adresse}")
        return connect(self, adresse)

    getaddrinfo = socket.getaddrinfo

    def resolution_locale(hote, *args, **kwargs):
        if hote not in LOCALES and hote is not None:
            appels.append(hote)
            raise AssertionError(f"Résolution DNS en mode démonstration : {hote}")
        return getaddrinfo(hote, *args, **kwargs)

    monkeypatch.setattr(D.yf, "download", interdit)
    monkeypatch.setattr(D.yf, "Ticker", interdit)
    monkeypatch.setattr(socket.socket, "connect", connexion_locale)
    monkeypatch.setattr(socket, "getaddrinfo", resolution_locale)
    yield appels
    assert appels == [], f"Sorties réseau détectées : {appels}"


def _lancer(page: str | None = None) -> AppTest:
    at = AppTest.from_file(str(RACINE / "app.py"), default_timeout=180).run()
    if page is not None:
        at.switch_page(page).run()
    return at


def _texte(valeur, nom: str = "", decimales=None) -> str:
    return formater_nombre(valeur, nom, decimales=decimales)


# ---------------------------------------------------------------------------
# 1 et 2. Exécution, bandeau, titre
# ---------------------------------------------------------------------------

def test_accueil_sans_exception_bandeau_et_titre():
    at = _lancer()
    assert not at.exception
    assert any(BANDEAU in i.value for i in at.info)
    assert "Quant Lab B09" in at.title[0].value
    assert len(at.metric) == 4


@pytest.mark.parametrize("page,titre", list(PAGES.items()))
def test_page_sans_exception_bandeau_et_titre(page, titre):
    at = _lancer(page)
    assert not at.exception, [e.value for e in at.exception]
    assert any(BANDEAU in i.value for i in at.info)
    assert titre in at.title[0].value
    interrupteur = [t for t in at.toggle if t.label == "Mode démonstration"][0]
    assert interrupteur.value and interrupteur.disabled          # forcé par DEMO_MODE=1


# ---------------------------------------------------------------------------
# 3. Aucune requête réseau en DEMO
# ---------------------------------------------------------------------------

def test_le_garde_fou_reseau_bloque_vraiment(demo_sans_reseau):
    """Le garde-fou n'est pas décoratif : connexion, résolution DNS et yfinance sont arrêtés."""
    with pytest.raises(AssertionError):
        socket.create_connection(("query1.finance.yahoo.com", 443), timeout=1)
    with pytest.raises(AssertionError):
        s = socket.socket()
        try:
            s.connect(("93.184.216.34", 80))
        finally:
            s.close()
    with pytest.raises(AssertionError):
        D.yf.download("DIA")
    assert len(demo_sans_reseau) == 3
    demo_sans_reseau.clear()                                # tentatives voulues : ne pas faire échouer le test


def test_telechargement_desactive_en_demo():
    at = _lancer("pages/1_Market_Data.py")
    bouton = [b for b in at.button if b.label == "Télécharger un nouveau snapshot"][0]
    assert bouton.disabled


def test_parcours_complet_sans_reseau():
    """Accueil puis les six vues, backtest lancé compris : aucune sortie réseau (vérifié par la fixture)."""
    at = _lancer()
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception
        if page.endswith("5_Backtesting.py"):
            [b for b in at.button if b.label == "Lancer le backtest"][0].click().run()
            assert not at.exception


# ---------------------------------------------------------------------------
# 4. Mêmes chiffres que src/ et reports/
# ---------------------------------------------------------------------------

def test_valeurs_risk_today_affichees():
    rt = R.risk_today(R.rendements_pct(D.load_closes()))
    at = _lancer("pages/3_Risk_Management.py")
    cartes = {m.label: m.value for m in at.metric}
    assert cartes["Volatilité prévue σ"] == f"{_texte(rt['sigma_pct'], '_pct')} % par jour"
    assert cartes["VaR 95 %"] == f"{_texte(rt['var95_pct'], '_pct')} % · {_texte(rt['var95_usd'], 'usd')} $"
    assert cartes["Expected Shortfall 95 %"] == f"{_texte(rt['es95_pct'], '_pct')} % · {_texte(rt['es95_usd'], 'usd')} $"
    assert cartes["Prévision faite le → séance prévue"] == \
        f"{rt['date_prevision'].date().isoformat()} → {rt['date_cible'].date().isoformat()}"


def test_valeurs_decision_today_affichees():
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        p = json.load(fh)
    source = p["source_retenue"]
    d = S.decision_today(source, p["parametres"][source], S.charger_signaux(), S.charger_ohlc(),
                         R.risk_series(R.rendements_pct(D.load_closes())))
    at = _lancer("pages/4_Trading_Strategy.py")
    cartes = {m.label: m.value for m in at.metric}
    assert cartes["Décision → exécution"] == \
        f"{d['date_decision'].date().isoformat()} → {d['date_execution'].date().isoformat()}"
    assert cartes["Prévision du rendement"] == f"{_texte(d['prevision_pct'], decimales=3)} % par jour"
    assert cartes["Poids cible → quantité cible"] == \
        f"{_texte(100 * d['w_cible'], decimales=0)} % → {_texte(d['quantite_cible'], decimales=2)} parts"
    assert any(i.value == f"**Motif :** {d['motif']}" for i in at.info)


def test_sharpe_test_affiche_egal_resultats_nets():
    nets = pd.read_csv(RACINE / "reports" / "d06" / "resultats_nets.csv")
    test = nets[(nets["fenetre"] == "test") & (nets["couts_x"] == 1)].set_index("strategie")
    with open(S.PARAMS_PATH, encoding="utf-8") as fh:
        source = json.load(fh)["source_retenue"]
    attendu_strat, attendu_bh = _texte(test.at[source, "sharpe"], decimales=3), _texte(test.at["Buy-and-hold", "sharpe"], decimales=3)

    at = _lancer()                                         # accueil
    carte = [m for m in at.metric if m.label.startswith("Sharpe net test")][0]
    assert carte.value == f"{attendu_strat} / {attendu_bh}"

    at.switch_page("pages/5_Backtesting.py").run()         # backtest lancé depuis la vue
    [b for b in at.button if b.label == "Lancer le backtest"][0].click().run()
    assert {m.label: m.value for m in at.metric}["Sharpe net"] == attendu_strat


# ---------------------------------------------------------------------------
# 5. src/ n'importe jamais streamlit
# ---------------------------------------------------------------------------

def test_aucun_import_de_streamlit_dans_src():
    fautifs = []
    for fichier in (RACINE / "src").rglob("*.py"):
        for noeud in ast.walk(ast.parse(fichier.read_text(encoding="utf-8"))):
            noms = ([a.name for a in noeud.names] if isinstance(noeud, ast.Import)
                    else [noeud.module or ""] if isinstance(noeud, ast.ImportFrom) else [])
            if any(n.split(".")[0] == "streamlit" for n in noms):
                fautifs.append(str(fichier.relative_to(RACINE)))
    assert fautifs == []


# ---------------------------------------------------------------------------
# Temps de chargement en DEMO, cache rempli
# ---------------------------------------------------------------------------

def test_chargement_des_pages_rapide_apres_le_premier():
    at = _lancer()
    for page in PAGES:                                     # premier passage : remplit le cache
        at.switch_page(page).run()
    for page in PAGES:
        t0 = time.perf_counter()
        at.switch_page(page).run()
        duree = time.perf_counter() - t0
        assert not at.exception
        assert duree < 5, f"{page} : {duree:.1f} s"
