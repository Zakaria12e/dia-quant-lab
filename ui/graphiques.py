"""Figures Plotly réutilisables : titres, axes et unités toujours écrits.

Aucun calcul : chaque fonction reçoit des séries déjà calculées par src/ et ne
fait que les tracer. Écriture française des nombres (virgule décimale, espace
pour les milliers) via ``layout.separators``.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

COULEURS = {"DIA": "#1F4E79", "SPY": "#C2762A"}
PALETTE = ["#1F4E79", "#C2762A", "#4C8C4A", "#8E5EA2", "#B23A48", "#5B7083"]
FOND_FENETRES = {"train": "#9AA5B1", "validation": "#4C8C4A", "test": "#B23A48"}
GRIS = "#8A949E"


def _mise_en_page(fig: go.Figure, titre: str, y_titre: str, x_titre: str = "Séance",
                  hauteur: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=titre, x=0, xanchor="left", font=dict(size=15)),
        xaxis_title=x_titre, yaxis_title=y_titre,
        template="plotly_white", height=hauteur, separators=", ",
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def fond_fenetres(fig: go.Figure, fenetres: pd.DataFrame, debut=None, fin=None) -> go.Figure:
    """Fenêtres apprentissage / validation / test en fond (``marche.fenetres``)."""
    for _, w in fenetres.iterrows():
        x0 = max(w["debut"], pd.Timestamp(debut)) if debut is not None else w["debut"]
        x1 = min(w["fin"], pd.Timestamp(fin)) if fin is not None else w["fin"]
        if x0 >= x1:
            continue
        fig.add_vrect(x0=x0, x1=x1, fillcolor=FOND_FENETRES.get(w["fenetre"], GRIS), opacity=0.08,
                      line_width=0, layer="below", annotation_text=w["libelle"],
                      annotation_position="top left", annotation_font_size=11,
                      annotation_font_color=GRIS)
    return fig


def lignes(df: pd.DataFrame, titre: str, y_titre: str, fenetres: pd.DataFrame | None = None,
           format_y: str = ",.2f", hauteur: int = 380) -> go.Figure:
    """Une ligne par colonne de ``df`` (index = séances)."""
    fig = go.Figure()
    for k, col in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[col], mode="lines", name=str(col),
                                 line=dict(width=1.4, color=COULEURS.get(col, PALETTE[k % len(PALETTE)])),
                                 hovertemplate=f"%{{y:{format_y}}}<extra>{col}</extra>"))
    if fenetres is not None and len(df):
        fond_fenetres(fig, fenetres, df.index.min(), df.index.max())
    return _mise_en_page(fig, titre, y_titre, hauteur=hauteur)


def chandeliers(ohlc: pd.DataFrame, ticker: str, fenetres: pd.DataFrame | None = None) -> go.Figure:
    """Chandeliers OHLC d'un ticker (prix ajustés, USD)."""
    fig = go.Figure(go.Candlestick(x=ohlc.index, open=ohlc["open"], high=ohlc["high"], low=ohlc["low"],
                                   close=ohlc["close"], name=ticker,
                                   increasing_line_color="#4C8C4A", decreasing_line_color="#B23A48"))
    if fenetres is not None and len(ohlc):
        fond_fenetres(fig, fenetres, ohlc.index.min(), ohlc.index.max())
    fig.update_layout(xaxis_rangeslider_visible=False)
    return _mise_en_page(fig, f"{ticker} — chandeliers, prix ajustés", "Prix ajusté (USD)")


def volume(series: dict, titre: str = "Volume échangé") -> go.Figure:
    """Barres de volume, une série par ticker ({ticker: Series})."""
    fig = go.Figure()
    for k, (ticker, s) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=s.index, y=s, name=ticker, opacity=0.75,
                             marker_color=COULEURS.get(ticker, PALETTE[k % len(PALETTE)]),
                             hovertemplate="%{y:,.0f} actions<extra>" + ticker + "</extra>"))
    fig.update_layout(barmode="overlay")
    return _mise_en_page(fig, titre, "Volume (nombre d'actions)", hauteur=280)


def prevision_vs_realise(p: pd.DataFrame, modele: str) -> go.Figure:
    """Réalisé et prévu (en % par jour) ; date de prévision et date cible au survol.

    ``p`` : sortie de ``laboratoire.previsions_modele`` (une fenêtre ou deux).
    """
    infos = pd.DataFrame({"cible": p["date_cible"].dt.strftime("%Y-%m-%d"),
                          "prevision": pd.to_datetime(p["date_prevision"]).dt.strftime("%Y-%m-%d")})
    gabarit = ("Séance prévue : %{customdata[0]}<br>Prévision faite le : %{customdata[1]}"
               "<br>%{y:.3f} %<extra>%{fullData.name}</extra>")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=p["date_cible"], y=p["realise_pct"], name="Réalisé", mode="lines",
                             line=dict(color=GRIS, width=0.9), customdata=infos, hovertemplate=gabarit))
    fig.add_trace(go.Scatter(x=p["date_cible"], y=p["prevu_pct"], name=f"Prévu — {modele}", mode="lines",
                             line=dict(color=COULEURS["DIA"], width=1.6), customdata=infos,
                             hovertemplate=gabarit))
    fig.add_hline(y=0, line_width=0.8, line_color="black")
    fig = _mise_en_page(fig, f"Prévision contre réalisé — {modele}", "Rendement log (% par jour)",
                        x_titre="Séance prévue (date cible)")
    fig.update_layout(hovermode="closest")
    return fig


def residus(p: pd.DataFrame, modele: str) -> go.Figure:
    """Résidus réalisé − prévu (en % par jour), par date cible."""
    infos = pd.DataFrame({"cible": p["date_cible"].dt.strftime("%Y-%m-%d"),
                          "prevision": pd.to_datetime(p["date_prevision"]).dt.strftime("%Y-%m-%d")})
    fig = go.Figure(go.Scatter(
        x=p["date_cible"], y=p["residu_pct"], mode="markers", name="Résidu",
        marker=dict(size=4, color=COULEURS["SPY"], opacity=0.7), customdata=infos,
        hovertemplate="Séance prévue : %{customdata[0]}<br>Prévision faite le : %{customdata[1]}"
                      "<br>Résidu : %{y:.3f} %<extra></extra>"))
    fig.add_hline(y=0, line_width=0.8, line_color="black")
    fig = _mise_en_page(fig, f"Résidus (réalisé − prévu) — {modele}", "Résidu (% par jour)",
                        x_titre="Séance prévue (date cible)", hauteur=300)
    fig.update_layout(hovermode="closest")
    return fig


def precision_contre_cout(t: pd.DataFrame, rmse_reference: float) -> go.Figure:
    """Nuage précision (RMSE de test) contre coût de calcul (échelle log), un point par modèle.

    ``t`` : sortie de ``laboratoire.precision_cout``.
    """
    fig = go.Figure()
    for k, (famille, g) in enumerate(t.groupby("famille", sort=False)):
        x = g["total_s"].clip(lower=1e-4)
        fig.add_trace(go.Scatter(
            x=x, y=g["rmse"], mode="markers+text", name=famille, text=g["modele"],
            textposition="top center", textfont=dict(size=10),
            marker=dict(size=11, color=PALETTE[k % len(PALETTE)]),
            customdata=g[["total_s", "r2_oos_pct"]],
            hovertemplate="%{text}<br>RMSE : %{y:.4f} %<br>Coût : %{customdata[0]:.4f} s"
                          "<br>R²_oos : %{customdata[1]:.2f} %<extra></extra>"))
    fig.add_hline(y=rmse_reference, line_dash="dash", line_color=COULEURS["SPY"],
                  annotation_text="moyenne historique", annotation_position="bottom right")
    fig.update_xaxes(type="log")
    fig = _mise_en_page(fig, "Précision contre coût de calcul — fenêtre de test",
                        "RMSE de test (% par jour, plus bas = meilleur)",
                        x_titre="Coût de calcul total (s, échelle log)", hauteur=460)
    fig.update_layout(hovermode="closest")
    return fig


def volatilite_vs_realise(df: pd.DataFrame, fenetres: pd.DataFrame | None = None) -> go.Figure:
    """σ prévue la veille contre |rendement| réalisé (% par jour), par séance prévue.

    ``df`` : sortie de ``controle_risque.serie_risque_affichage``.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date_cible"], y=df["abs_rendement_pct"], name="Mouvement réel |r|",
                             mode="lines", line=dict(color="#C9D0D6", width=0.9),
                             hovertemplate="%{y:.2f} %<extra>|r| réalisé</extra>"))
    fig.add_trace(go.Scatter(x=df["date_cible"], y=df["sigma_pct"], name="Volatilité prévue σ (EGARCH gelé)",
                             mode="lines", line=dict(color=COULEURS["DIA"], width=1.6),
                             hovertemplate="%{y:.2f} %<extra>σ prévue la veille</extra>"))
    if fenetres is not None and len(df):
        fond_fenetres(fig, fenetres, df["date_cible"].min(), df["date_cible"].max())
    return _mise_en_page(fig, "Risque prévu la veille contre mouvement réel", "Volatilité (% par jour)",
                         x_titre="Séance prévue (date cible)")


def var_es_violations(df: pd.DataFrame, niveau: int, fenetres: pd.DataFrame | None = None) -> go.Figure:
    """Rendement réalisé, −VaR et −ES prévues (% par jour) ; violations (r < −VaR) en rouge."""
    viol = df[df[f"violation{niveau}"] == 1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date_cible"], y=df["rendement_pct"], name="Rendement réalisé", mode="lines",
                             line=dict(color=GRIS, width=0.7), hovertemplate="%{y:.2f} %<extra>réalisé</extra>"))
    fig.add_trace(go.Scatter(x=df["date_cible"], y=-df[f"var{niveau}_pct"], name=f"−VaR {niveau} %", mode="lines",
                             line=dict(color=COULEURS["DIA"], width=1.3),
                             hovertemplate="%{y:.2f} %<extra>−VaR</extra>"))
    fig.add_trace(go.Scatter(x=df["date_cible"], y=-df[f"es{niveau}_pct"], name=f"−ES {niveau} %", mode="lines",
                             line=dict(color="#8E5EA2", width=1.1, dash="dash"),
                             hovertemplate="%{y:.2f} %<extra>−ES</extra>"))
    fig.add_trace(go.Scatter(x=viol["date_cible"], y=viol["rendement_pct"], name=f"Violations ({len(viol)})",
                             mode="markers", marker=dict(color="#D62728", size=7),
                             hovertemplate="%{x|%Y-%m-%d} : %{y:.2f} %<extra>violation</extra>"))
    if fenetres is not None and len(df):
        fond_fenetres(fig, fenetres, df["date_cible"].min(), df["date_cible"].max())
    return _mise_en_page(fig, f"VaR et ES à {niveau} % prévues la veille — violations en rouge",
                         "Rendement (% par jour)", x_titre="Séance prévue (date cible)", hauteur=420)


def courbes_capital(courbes: dict, titre: str) -> go.Figure:
    """Valeur du portefeuille en USD, une ligne par stratégie ({nom: courbe de ``backtest.simuler``})."""
    styles = [dict(color=COULEURS["DIA"], width=1.7), dict(color=COULEURS["SPY"], width=1.3),
              dict(color=GRIS, width=1.1, dash="dash")]
    fig = go.Figure()
    for k, (nom, c) in enumerate(courbes.items()):
        fig.add_trace(go.Scatter(x=c.index, y=c["valeur"], name=nom, mode="lines", line=styles[k % 3],
                                 hovertemplate="%{y:,.0f} $<extra>" + nom + "</extra>"))
    return _mise_en_page(fig, titre, "Valeur du portefeuille (USD, nette de coûts)",
                         x_titre="Séance (valorisation à la clôture)", hauteur=420)


def drawdowns(series: dict, titre: str) -> go.Figure:
    """Drawdown en % ({nom: Series de ``backtest.serie_drawdown``})."""
    couleurs = [COULEURS["DIA"], COULEURS["SPY"]]
    fig = go.Figure()
    for k, (nom, s) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=s.index, y=s, name=f"{nom} — pire baisse {s.min():.2f} %".replace(".", ","),
                                 mode="lines", fill="tozeroy", line=dict(color=couleurs[k % 2], width=1.1),
                                 hovertemplate="%{y:.2f} %<extra>" + nom + "</extra>"))
    return _mise_en_page(fig, titre, "Drawdown (%)", x_titre="Séance (valorisation à la clôture)", hauteur=320)


def sharpe_contre_turnover(eff: pd.DataFrame, sharpe_bh: float, retenue: str | None = None) -> go.Figure:
    """B09 : Sharpe net de test contre turnover, une étiquette par source ; buy-and-hold en pointillé."""
    couleurs = [COULEURS["SPY"] if s == retenue else COULEURS["DIA"] for s in eff["source"]]
    fig = go.Figure(go.Scatter(
        x=eff["turnover"], y=eff["sharpe"], mode="markers+text", text=eff["source"], textposition="top center",
        marker=dict(size=13, color=couleurs), customdata=eff[["couts_usd", "n_transactions"]],
        hovertemplate="%{text}<br>Sharpe net : %{y:.3f}<br>Turnover : %{x:.2f}<br>Frais + glissement : "
                      "%{customdata[0]:,.0f} $<br>Trades : %{customdata[1]}<extra></extra>"))
    fig.add_hline(y=sharpe_bh, line_dash="dash", line_color=COULEURS["SPY"],
                  annotation_text=f"buy-and-hold ({sharpe_bh:.3f})".replace(".", ","),
                  annotation_position="top right")
    fig.add_hline(y=0, line_width=0.8, line_color="black")
    fig = _mise_en_page(fig, "Sharpe net contre rotation du portefeuille — test, coûts ×1",
                        "Sharpe net (test)", x_titre="Turnover (somme des |Δw|, sans unité)", hauteur=440)
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig
