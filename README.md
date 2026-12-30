# Quant Lab · B09 — DIA

**Trading Intelligent — projet intégrateur**
Faculté des Sciences, Université Mohammed V, Rabat · Département d'informatique
Responsable pédagogique : Pr. Tawfik Masrour · Édition novembre 2026

**Binôme :** Hamza Aghazzaf · Zakaria El Bidali

---

## 1. De quoi il s'agit

Ce dépôt contient une application Web qui apprend à trader un ETF américain avec de l'argent fictif, et qui mesure honnêtement si elle y arrive.

Notre actif est le **DIA**, l'ETF qui réplique le Dow Jones Industrial Average — trente grandes entreprises américaines établies. Notre point de comparaison, imposé à tous les binômes, est le **SPY**, l'ETF du S&P 500, qui représente le marché actions américain dans son ensemble.

L'application couvre toute la chaîne : elle télécharge les données de marché, les audite, entraîne plusieurs familles de modèles, estime le risque, transforme les prévisions en décisions d'achat ou de retour en liquidités, simule ces décisions sur l'historique, puis les suit sur de nouvelles séances réelles. Six espaces, un parcours continu — chaque étape consomme la sortie de la précédente.

Le capital est de 100 000 dollars virtuels. Aucun argent réel n'intervient à aucun moment.

---

## 2. Notre question

> **Les modèles de machine learning et de deep learning justifient-ils leur complexité face à SARIMAX sur un ETF de grandes entreprises ?**

Cette question se pose avec une force particulière sur le DIA. Le Dow Jones est l'indice le plus suivi de la planète : il reste très peu d'information exploitable dans ses rendements journaliers, et ce qui en reste est probablement linéaire et de courte portée.

Notre hypothèse est donc qu'un SARIMAX bien spécifié, nourri du rendement de SPY de la veille, capte l'essentiel de ce signal. Un Random Forest ou un réseau de neurones gagneront peut-être un ou deux points de précision — mais ces points se paient deux fois : en temps de calcul, et en rotation de portefeuille, donc en frais.

Nous ne voulons pas supposer ce prix, nous voulons le chiffrer. Chaque modèle du dépôt est donc mesuré sur trois axes, et c'est leur confrontation qui tranche :

1. **Le gain de précision** hors échantillon, par rapport à la baseline SARIMAX.
2. **Le coût de calcul** — temps d'entraînement et d'inférence, enregistrés à chaque exécution.
3. **Le turnover** de la stratégie induite, et les frais qu'il engendre.

Un modèle qui prédit mieux mais coûte dix fois plus cher et fait tourner le portefeuille deux fois plus vite n'est pas un meilleur modèle.

Il faut le dire d'emblée : la conclusion peut aller contre les modèles complexes, et ce serait un résultat, non un échec. Le cahier autorise explicitement de rejeter un modèle plus complexe dont la valeur ajoutée hors échantillon est insuffisante.

**Angle de discussion final :** efficience prédictive et opérationnelle.

### Pourquoi cette variante et pourquoi le DIA

Nous avons choisi B09 pour deux raisons.

La question d'abord : savoir si la complexité se paie est une question dont nous ne connaissons pas la réponse à l'avance, et qui correspond à notre formation en génie logiciel — mesurer un coût, instrumenter un pipeline et garantir la reproductibilité est notre métier.

Le DIA ensuite, parce que c'est le terrain **le plus défavorable** aux modèles complexes, et donc le test le plus propre. Sur un ETF volatil, la non-linéarité et les ruptures de régime donneraient l'avantage aux modèles souples par construction. Ici cet avantage n'est pas donné : il faut le démontrer. Si le machine learning doit perdre, c'est sur cet actif — et s'il gagne malgré tout, le résultat n'en est que plus solide.

S'ajoute un argument pratique : l'historique du DIA est long, très liquide et peu accidenté. Une différence observée entre deux modèles vient donc des modèles, et non d'un artefact de données.

---

## 3. Les données

Nous travaillons sur des séries journalières ajustées — ouverture, haut, bas, clôture, volume — pour DIA et pour SPY. « Ajustées » signifie corrigées des dividendes et des splits, sans quoi le modèle verrait des chutes de prix qui n'en sont pas.

La source est `yfinance`, mais nous ne l'interrogeons qu'une fois : le téléchargement produit un **snapshot Parquet daté** sous `data/`, et c'est ce fichier que lit tout le reste du code. Nos résultats restent ainsi recalculables à l'identique même si Yahoo modifie son API.

La provenance complète — instrument, dates, fuseau, fréquence, convention d'ajustement, lacunes constatées, date d'acquisition — est consignée dans `data/README.md`.

### Les fenêtres, gelées avant le premier entraînement

| Fenêtre | Période | À quoi elle sert |
| :--- | :--- | :--- |
| Apprentissage | 2018 → 2022 | Estimer les paramètres |
| Validation | 2023 → 2024 | Choisir les modèles et les hyperparamètres |
| Test | 2025-01-01 → 2026-10-30 | Évaluer, une fois, sans y toucher |

Aucun modèle n'est sélectionné ni ajusté sur la fenêtre de test : un résultat obtenu après avoir regardé le test ne prouve rien.

### L'étanchéité temporelle

C'est le point sur lequel nous avons le plus investi, pour une raison simple : une seule fuite d'information future invalide l'ensemble du projet, quelle que soit la qualité du reste.

Le principe est que la décision pour la séance `t+1` se prend après la clôture de `t`, en n'utilisant que ce qui était observable à `t` au plus tard. Trois dispositions le garantissent :

- Le décalage de la cible est écrit **une seule fois**, dans une fonction unique de `src/features.py`. Aucun autre module ne le réimplémente, donc il n'existe pas deux versions de la règle susceptibles de divergir.
- `tests/test_no_leakage.py` échoue si une valeur future remonte dans une variable passée, ou si une statistique de normalisation franchit une frontière de fenêtre.
- Les statistiques de normalisation sont estimées sur l'apprentissage seul, puis appliquées. C'est une fuite discrète et classique : normaliser sur l'ensemble des données fait entrer la moyenne du futur dans le passé.

---

## 4. Les modèles

Nous montons une échelle de complexité, en gardant toujours le niveau du dessous comme référence. Tous les modèles partagent la même cible, le même instant d'information, les mêmes fenêtres de validation, les mêmes coûts et les mêmes données de test — sans cette discipline, la comparaison qui fonde notre variante n'aurait aucun sens.

**Les références simples** donnent le niveau à battre : buy-and-hold, cash permanent, modèle naïf et moyenne historique, et un croisement de moyennes mobiles. Un modèle sophistiqué qui ne les dépasse pas ne sert à rien.

**L'économétrie de la moyenne** commence par ARIMA, puis teste SARIMA. Nous ne forcerons pas de composante saisonnière si les diagnostics ne la soutiennent pas — et s'ils ne la soutiennent pas, nous l'écrirons. Vient ensuite SARIMAX, avec le rendement de SPY retardé d'un jour comme variable explicative : c'est notre baseline de référence pour la question B09.

**L'économétrie du risque** part d'un test ARCH-LM sur les résidus, pour vérifier qu'il y a bien de l'hétéroscédasticité à modéliser. Si oui, un GARCH(1,1) fournit la volatilité conditionnelle prévue, dont nous tirons la VaR à 95 % et l'Expected Shortfall. Ces mesures sont ensuite confrontées aux réalisations observées : une VaR à 95 % dépassée 15 % du temps est une mauvaise VaR, et il faut pouvoir le constater.

**Le machine learning** apporte un modèle linéaire régularisé — Ridge ou régression logistique selon la cible — et un modèle arborescent, Random Forest ou gradient boosting.

**Le deep learning** se limite à un MLP compact entraîné sous protocole temporel. Un LSTM resterait un approfondissement facultatif ; nous préférons investir ce temps dans la mesure du coût, qui est le cœur de notre question.

Les modèles de rendement et les modèles de risque sont évalués **séparément** avant d'être intégrés à la décision : un bon prévisionniste n'est pas automatiquement un bon décideur, et il faut pouvoir distinguer les deux échecs.

---

## 5. La décision

Une prévision n'est pas une décision, et notre règle est écrite pour que le passage de l'une à l'autre soit vérifiable.

Un signal d'achat n'est émis que si la prévision du rendement du lendemain dépasse un seuil d'entrée, et la position n'est fermée que si elle passe sous un seuil de sortie plus bas (hystérésis), pour ne pas payer d'allers-retours sur du bruit. Une bande de rebalancement évite aussi de trader pour de petits ajustements. Les seuils sont choisis sur la validation, dans une grille gelée à l'avance (`configs/frozen.yaml`).

Les coûts ne sont pas intégrés au seuil lui-même : la plus haute valeur de la grille (0,05 %) reste inférieure au coût d'un aller-retour (0,20 %). Ils sont payés et mesurés dans le backtest, à chaque ordre. C'est une limite que nous assumons et discutons dans le notebook D06, plutôt que de modifier la grille après avoir lu le test.

Rester liquide est toujours une décision légitime. Une période sans aucun ordre est un résultat valide, à condition qu'elle découle réellement de la règle et non d'un défaut.

Le dimensionnement suit le risque prévu par le modèle de D04 : la position se réduit lorsque la volatilité prévue dépasse une cible, ou lorsque la VaR à 95 % prévue dépasse un budget de 2 000 $.

| Règle | Valeur |
| :--- | :--- |
| Exposition | Long / cash, fraction investie dans [0 %, 100 %] |
| Interdits | Vente à découvert, levier, emprunt, exposition multiple |
| Calendrier | Signal après clôture `t`, exécution à l'ouverture `t+1` au plus tôt |
| Frais | 0,05 % par transaction |
| Glissement | 0,05 % par transaction |
| Coût de référence | **0,10 % par côté** — scénario de sensibilité : 0,20 % |

Un résultat qui ne survit pas au doublement des coûts n'est pas un résultat solide.

---

## 6. Les preuves

Deux niveaux, et le second est le seul qui ne puisse pas être contaminé.

**Le backtest**, sur l'historique : courbe de capital, journal des trades, frais, drawdown maximal, rendement et volatilité annualisés, Sharpe, turnover, nombre de transactions, perte extrême, VaR et Expected Shortfall. Tout en net, et toujours comparé au buy-and-hold et à la position cash.

**Le paper trading.** Nous gelons la stratégie, puis nous la suivons sur au moins cinq séances réelles nouvelles — des séances qui n'existaient pas lorsque les modèles ont été entraînés. Chaque séance produit un signal daté, un ordre fictif le cas échéant, l'état du portefeuille et la raison de la décision. Une absence d'ordre n'est pas un échec si elle est justifiée.

C'est la seule preuve à l'abri du futur, puisque le futur n'était pas encore arrivé.

---

## 7. L'application

Une application **Streamlit**, en Python, qui appelle directement le code scientifique de `src/`. Elle porte les six espaces obligatoires du cahier, dans l'ordre du parcours : Market Data, Model Laboratory, Risk Management, Trading Strategy, Backtesting et Paper Trading.

```mermaid
flowchart LR
    U["Utilisateur<br/>navigateur"] --> A["Application Streamlit<br/>app.py · pages/ (6 vues) · ui/"]
    A -->|appels de fonctions| S["src/<br/>données · modèles · risque · stratégie · backtest"]
    S --> D[("data/<br/>snapshot Parquet daté")]
    S --> M[("models/<br/>modèles gelés")]
    S --> R[("reports/<br/>rapports des livrables")]
    S -.->|mode réseau seulement,<br/>après confirmation| Y["Yahoo Finance<br/>DIA, SPY"]
```

- `app.py` : l'accueil — la question B09, le parcours en six étapes, quatre chiffres de synthèse et l'état du système.
- `pages/` : les six vues, une par fichier, numérotées dans l'ordre du parcours.
- `ui/` : la seule partie qui importe Streamlit — thème et barre latérale commune (`theme.py`), composants d'affichage (`composants.py`), graphiques Plotly (`graphiques.py`), lectures mises en cache (`cache.py`).
- `src/` : tout le calcul, partagé avec les notebooks.

### Un invariant que nous nous imposons

`src/` n'importe jamais Streamlit, et ni `pages/` ni `ui/` ne contiennent de calcul : une vue lit, appelle `src/`, affiche. Nos notebooks et notre application consomment donc exactement le même code, et les modèles gelés de `models/` ne sont jamais ré-estimés à l'affichage. Un chiffre de l'application est le chiffre du notebook correspondant — `tests/test_app.py` le vérifie pour le risque de la prochaine séance, la décision du jour et le Sharpe de test.

### Le ré-entraînement à la demande

Dans le Model Laboratory, « Relancer l'entraînement » rejoue les chaînes de D03 et de D05 avec les fenêtres gelées et la graine de `configs/frozen.yaml`, chronomètre la durée, puis compare chaque métrique aux rapports enregistrés. Notre axe « coût de calcul » reste ainsi mesuré à l'exécution, et la reproductibilité se vérifie en un clic.

### Le mode démonstration

`DEMO_MODE=1`, ou l'interrupteur de la barre latérale (activé par défaut), interdit toute requête réseau : l'application ne lit que le snapshot daté de `data/` et les modèles gelés de `models/`, et un bandeau le rappelle en haut de chaque page. Elle démarre et fonctionne entièrement sans Internet. Elle n'écoute que sur la machine locale (`localhost`) et n'envoie aucune statistique d'usage.

Hors démonstration, la seule action réseau est le téléchargement d'un nouveau snapshot daté depuis Market Data, après confirmation. Un snapshot existant n'est jamais écrasé, et les modèles gelés ne sont pas ré-entraînés automatiquement.

---

## 8. Reproduire D02 et D03

### Prérequis

```bash
python -m pip install -r requirements.txt   # Python 3.11+
```

### Étape 1 — Télécharger les données (connexion réseau)

```bash
python -c "from src.data import download_snapshot; download_snapshot()"
```

Le snapshot daté est écrit dans `data/dia_spy_AAAA-MM-JJ.parquet`.
Sans réseau, positionner `DEMO_MODE=1` : le code lira le snapshot existant.

### Étape 2 — Vérifier l'intégrité

```bash
python -m pytest tests/ -v
# Attendu : 178 tests collectés (22 D02/D03, 14 D04, 28 D05, 18 D06, 45 D07, 27 D08, 24 D09) : 177 passent, 0 échec,
# et 1 est ignoré (rejeu complet de D08, RUN_SLOW=1)
# Sans PyTorch : 174 passent et 4 sont ignorés (les 3 tests du MLP de D05 et le rejeu complet)
# Tant que reports/d09/manifeste.json n'existe pas, un test D09 de plus est ignoré (§19)
```

### Étape 3 — Regénérer le notebook D03

```bash
python notebooks/_build_nb03.py
# Durée ~3 min — écrit et exécute 03_econometrie_moyenne.ipynb
```

Le notebook D02 (`02_donnees_audit.ipynb`) est déjà exécuté et versionné.

### Structure de sortie après exécution

```
data/
  dia_spy_2026-11-19.parquet   snapshot DIA + SPY (4 440 lignes)
  README.md                    provenance, dictionnaire, anomalies

reports/
  d02/
    audit_qualite.csv
    figures/
      coherence_base100.png
      rendements_dia_anomalies.png
      scatter_dia_spy.png
  d03/
    diagnostics_residus.csv
    comparatif_validation.csv
    comparatif_test.csv
    previsions_datees.csv
    temps_calcul.csv
    figures/
      acf_pacf_dia.png
      acf_residus_arima.png
      prevision_vs_realise_test.png
```

---

## 9. Table de correspondance cahier → fichiers (D02 · D03 · D04 · D05 · D06 · D07 · D08 · D09· D10)

### D02 — Données et audit

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Snapshot Parquet daté, source Yahoo Finance | `data/dia_spy_2026-11-19.parquet` |
| Provenance complète (instrument, dates, lacunes) | `data/README.md` |
| Chargement et format long → format large | `src/data.py` : `load_ohlcv()`, `load_closes()` |
| Audit qualité (NaN, doublons, OHLC, volume, rendements extrêmes) | `src/quality.py` : `audit()` |
| Rapport d'audit CSV | `reports/d02/audit_qualite.csv` |
| Figure : cohérence base 100 (DIA vs SPY, 3 fenêtres colorées) | `reports/d02/figures/coherence_base100.png` |
| Figure : rendements DIA avec annotations |r|>5σ | `reports/d02/figures/rendements_dia_anomalies.png` |
| Figure : scatter DIA vs SPY | `reports/d02/figures/scatter_dia_spy.png` |
| Notebook exécuté avec sorties | `notebooks/02_donnees_audit.ipynb` |
| Tests de chargement et d'intégrité | `tests/test_data.py` (13 tests) |

### D03 — Économétrie de la moyenne

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Anti-fuite : décalage cible unique | `src/features.py` : `make_target()` |
| Anti-fuite : paramètres gelés sur apprentissage | `src/models/econometrics.py` : `fit_state_space()` via `res.apply()` |
| Test d'étanchéité temporelle SARIMAX | `tests/test_no_leakage.py` : `test_sarimax_gele_sur_apprentissage` |
| Test ADF de stationnarité | `src/models/econometrics.py` : `adf_test()` |
| Grille ARIMA(p,0,q), sélection AIC | `src/models/econometrics.py` : `grille_arima()`, `select_arima_order()` |
| SARIMA — trois variantes saisonnières (s=5) | `src/models/econometrics.py` : `fit_state_space()` + variants |
| SARIMAX — exogène SPY retard 1 | `src/models/econometrics.py` : `fit_state_space(with_exog=True)` |
| Baselines naïves (zéro, dernier, moyenne historique) | `src/models/econometrics.py` : `naive_zero/last/historical_mean()` |
| Diagnostics résidus : LB, LB², JB | `src/models/econometrics.py` : `residual_diagnostics()` |
| Métriques : RMSE%, MAE%, Dir acc, R²_oos | `src/models/econometrics.py` : `metrics()` |
| Test Diebold-Mariano (correction HLN) | `src/models/econometrics.py` : `diebold_mariano()` |
| CSV diagnostics résidus | `reports/d03/diagnostics_residus.csv` |
| CSV comparatif validation | `reports/d03/comparatif_validation.csv` |
| CSV comparatif test | `reports/d03/comparatif_test.csv` |
| CSV prévisions datées (toutes dates × tous modèles) | `reports/d03/previsions_datees.csv` |
| CSV temps de calcul par modèle | `reports/d03/temps_calcul.csv` |
| Figure : ACF/PACF rendements + carrés | `reports/d03/figures/acf_pacf_dia.png` |
| Figure : ACF résidus ARIMA | `reports/d03/figures/acf_residus_arima.png` |
| Figure : prévision vs réalisé (test) | `reports/d03/figures/prevision_vs_realise_test.png` |
| Notebook exécuté avec sorties | `notebooks/03_econometrie_moyenne.ipynb` |
| Tests anti-fuite (9 tests) | `tests/test_no_leakage.py` |

### D04 — Module de risque

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| ARCH-LM (rendements centrés et résidus ARIMA de D03) | `src/risk.py` : `arch_lm_test()`, `tableau_arch_lm()` → `reports/d04/arch_lm.csv` |
| GARCH(1,1), et grille GARCH / GJR-GARCH / EGARCH × normale / t / skewt, choix par AIC d'apprentissage | `src/risk.py` : `fit_vol_model()`, `fit_grid()`, `modele_retenu()` → `reports/d04/grille_modeles.csv`, `parametres_retenu.csv` |
| Volatilité prévue à un pas, paramètres gelés | `src/risk.py` : `forecast_vol()` → `reports/d04/figures/volatilite_prevue.png` |
| Diagnostics des résidus standardisés (Ljung-Box z et z², ARCH-LM, Jarque-Bera, QQ-plot) | `src/risk.py` : `diagnostics_residus_std()`, `qq_points()` → `reports/d04/diagnostics_residus_std.csv`, `figures/qqplot_residus_std.png` |
| VaR et ES 95 % / 99 % (paramétriques, EWMA, simulation historique) | `src/risk.py` : `var_es_parametric()`, `mesure_ewma()`, `mesure_historique()` → `reports/d04/figures/var_es_violations.png` |
| Tableaux de vérification (Kupiec, Christoffersen, Acerbi-Székely, QLIKE, Diebold-Mariano, Mincer-Zarnowitz) | `src/risk_backtest.py` → `reports/d04/verification_var_es.csv`, `eval_volatilite.csv`, `dm_volatilite.csv` |
| Unités cohérentes (% par jour, × √252 explicite, perte positive en % et en USD) | docstrings de `src/risk.py` ; colonnes `*_pct`, `*_usd`, `sigma_annuelle_pct` |
| Mesures comparées à des observations futures (date de prévision, date cible) | `reports/d04/risque_date.csv` (validation + test) |
| Anti-fuite, unités, backtests, sauvegarde (14 tests) | `tests/test_risk.py` |
| Coût de calcul (axe B09) | `src/risk.py` : `tableau_temps()` → `reports/d04/temps_calcul.csv` |
| Fonctions prêtes pour l'application, la stratégie et le paper trading | `src/risk.py` : `save_risk_model()`, `load_risk_model()`, `risk_today()`, `risk_series()` ; `models/risk_params.json` |
| Notebook exécuté avec sorties | `notebooks/04_risque.ipynb` |

### D05 — Machine Learning et Deep Learning

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Modèle linéaire régularisé (Ridge, cible continue) | `src/models/ml.py` : `fit_ridge()` |
| Modèle arborescent (forêt aléatoire et gradient boosting) | `src/models/ml.py` : `fit_foret()`, `fit_boosting()` |
| MLP compact PyTorch sous protocole temporel | `src/models/deep.py` : `construire_mlp()`, `fit_mlp()` |
| Protocole d'entraînement (scaler ajusté sur l'apprentissage seul) | `src/ml_features.py` : `Scaler`, `preparer()` |
| Variables explicatives, toutes datées t−1 au plus tard | `src/ml_features.py` : `build_features()` ; inclut `sigma_d04` issu de D04 |
| Recherche d'hyperparamètres limitée à la validation | `src/models/ml.py` : `selectionner()` (lève une exception sur le test) → `reports/d05/grille_*.csv` |
| Hyperparamètres retenus | `reports/d05/hyperparametres_retenus.csv` |
| Baselines communes avec D03 | `src/ml_pipeline.py` : `baselines()` (réutilise `econometrics.py`) |
| Comparatifs validation et test (mêmes métriques que D03) | `reports/d05/comparatif_validation.csv`, `comparatif_test.csv` |
| Prévisions datées | `reports/d05/previsions_datees_validation.csv`, `previsions_datees_test.csv` |
| Temps de calcul (axe B09) | `src/ml_pipeline.py` : `tableau_couts()` → `reports/d05/temps_calcul.csv` |
| Importances et coefficients | `reports/d05/importances.csv`, `figures/importances.png` |
| Courbe d'apprentissage du MLP (arrêt anticipé sur la validation) | `reports/d05/mlp_courbe_apprentissage.csv`, `figures/mlp_courbe_apprentissage.png` |
| Figure de synthèse : précision contre coût | `reports/d05/figures/precision_contre_cout.png` |
| Anti-fuite, normalisation, protocole, reproductibilité (28 tests) | `tests/test_ml.py` |
| Notebook exécuté avec sorties | `notebooks/05_ml_dl.ipynb` |

### D06 — Stratégie et backtest

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Moteur d'ordres simulés (exécution à l'ouverture t+1, valorisation à la clôture) | `src/backtest.py` : `simuler()`, `executer_ordre()` |
| Règles écrites (seuils avec hystérésis, sizing par le risque D04, bande de rebalancement) | `src/strategy.py` : `poids_signal()`, `poids_risque()`, `decider()` ; notebook D06 §1 |
| Prévisions alignées sur la date d'exécution | `src/strategy.py` : `charger_signaux()` (D03 et D05, en % par jour) |
| Choix des paramètres sur la validation seule (meilleur Sharpe net) | `src/backtest.py` : `selectionner_parametres()` → `reports/d06/grille_validation.csv`, `models/strategy_params.json` |
| Résultats nets (rendement, volatilité, Sharpe, drawdown, turnover, frais, transactions, temps investi, perte extrême, VaR / ES, stabilité) | `src/backtest.py` : `metriques()`, `stabilite()`, `evaluer()` → `reports/d06/resultats_nets.csv` |
| Journal des trades, avec le motif de chaque décision | `simuler()["journal"]` → `reports/d06/journal_trades_test.csv` |
| Comparaison buy-and-hold, cash et moyenne mobile | `src/backtest.py` : `strategies_reference()` ; `src/strategy.py` : `decider_moyenne_mobile()` → `reports/d06/courbe_capital.csv`, `figures/courbe_capital.png`, `figures/drawdown.png` |
| Scénario à coûts doublés | `evaluer()` (coûts ×1 et ×2), `couts_journal()` → `reports/d06/sensibilite_couts.csv` |
| Expérience B09 : gain hors échantillon contre coût de calcul et turnover | `src/backtest.py` : `tableau_efficience_b09()` → `reports/d06/efficience_b09.csv`, `figures/efficience_b09.png` |
| Frais et glissement testés | `tests/test_strategy_backtest.py` : `test_frais_achat_10000_usd`, `test_glissement_achat_plus_cher_vente_moins_cher` |
| Calendrier testé (vendredi, jour férié, jamais le jour même) | `test_calendrier_vendredi_et_jour_ferie` |
| Exposition testée (cash ≥ 0, quantité ≥ 0, 0 ≤ w ≤ 1) | `test_exposition_simulation_aleatoire`, `test_exposition_poids_hors_bornes_borne` |
| Absence de leakage testée (falsification après une date, alignement des prévisions) | `test_anti_fuite_falsification_apres_cut`, `test_alignement_colonne_date_d05_est_la_date_cible`, `test_alignement_prevision_utilisee_en_t_est_celle_de_t_plus_1` |
| Buy-and-hold, coûts doublés, hystérésis, bande, décision du jour testés | `test_buy_and_hold_valeur_finale_calcul_manuel`, `test_couts_doubles`, `test_hysteresis`, `test_bande_variation_010_sans_ordre`, `test_decision_today_egale_derniere_ligne_de_decider` |
| Décision du jour pour l'application (D07) et le paper trading (D08) | `src/strategy.py` : `decision_today()` |
| Modèle de prévision de la stratégie retenue, gelé (redonne exactement les prévisions de D05, sans fuite) | `src/ml_pipeline.py` : `geler_modele()`, `charger_modele()`, `prevoir()` → `models/prevision_foret.joblib` ; `tests/test_modele_gele.py` |
| Notebook exécuté avec sorties | `notebooks/06_strategie_backtest.ipynb` |

### D07 — Application Web (Streamlit)

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Code Streamlit | `app.py`, `pages/`, `ui/`, `.streamlit/config.toml` ; lancement : `python -m streamlit run app.py` (§15) |
| 01 Market Data : sélection et période, mise à jour contrôlée, prix / volume / rendements, qualité, provenance | `pages/1_Market_Data.py` ; `src/marche.py` ; `src/quality.py` : `audit()` ; `src/data.py` : `download_snapshot()` (n'écrase jamais un snapshot) |
| 02 Model Laboratory : baselines, économétrie, ML et DL ; prévisions datées et résidus ; ré-entraînement comparé aux rapports | `pages/2_Model_Laboratory.py` ; `src/laboratoire.py` : `previsions_modele()`, `executer_d03()`, `executer_d05()`, `comparer_aux_rapports()` |
| 03 Risk Management : volatilité conditionnelle, VaR, Expected Shortfall, contraintes de position et exposition | `pages/3_Risk_Management.py` ; `src/controle_risque.py` ; `src/risk.py` : `risk_today()`, `risk_series()` |
| 04 Trading Strategy : règle explicite, signal daté, motif, quantité cible, rester liquide | `pages/4_Trading_Strategy.py` ; `src/strategy.py` : `decision_today()`, `regle_ecrite()`, `decisions_du_jour()`, `historique_decisions()` |
| 05 Backtesting : courbe de capital, opérations, frais, drawdown, statistiques nettes, buy-and-hold ; expérience B09 | `pages/5_Backtesting.py` ; `src/backtest.py` : `executer_backtest()`, `resume_b09()` |
| 06 Paper Trading : ordres fictifs sur nouvelles séances, journal exportable, état du portefeuille | `pages/6_Paper_Trading.py` ; `src/paper_trading.py` (moteur de D08 ; la vue lit le registre et le journal, n'invente aucune séance) |
| Affichage des modèles et des résultats | accueil `app.py` et `src/synthese.py` ; vues 02 à 05, chiffres relus dans `models/` et `reports/` |
| Mode démonstration | `ui/theme.py` : `DEMO_MODE=1` ou interrupteur, bandeau sur chaque page ; `.streamlit/config.toml` : écoute locale, aucune statistique d'usage |
| Parcours complet reproductible | §16 « Parcours de démonstration (5 minutes) » |
| Aucun calcul hors de `src/`, mêmes chiffres que les notebooks, aucune requête réseau en démonstration | `tests/test_app.py` (15 tests, `streamlit.testing.v1.AppTest`) |
| Tests des fonctions ajoutées à `src/` pour l'application | `tests/test_synthese.py`, `tests/test_marche_labo.py`, `tests/test_risque_strategie_app.py`, `tests/test_backtest_paper_app.py` |

### D08 — Paper trading

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Stratégie gelée, suivie sur au moins cinq séances réelles nouvelles | `src/paper_trading.py` : `jour()`, `mettre_a_jour_barres()`, `completer_registre()` ; `python -m src.paper_trading jour` (§18) |
| Signal daté, prévision du modèle gelé sans ré-ajustement | `src/paper_trading.py` : `decider_seance()` (réutilise `ml_pipeline.prevoir`, `risk.risk_series`, `strategy.decider`) → `reports/d08/decisions_paper.csv` |
| Décision enregistrée avant la séance, jamais modifiée | `ecrire_registre()` (ajout seulement, refuse toute réécriture) ; champ `mode` (`direct` / `rattrapage` / `rejeu`) ; horodatage UTC ; empreintes `donnees_sha256` et `gel_sha256` |
| Ordre fictif, frais et glissement, état du portefeuille | `reconstruire_journal()` (appelle `backtest.simuler` : mêmes règles que D06) → `reports/d08/journal_paper_trading.csv` |
| Une absence d'ordre est un résultat valide, avec son motif | colonne `motif` de chaque ligne (texte de `strategy.decider`) ; `sens = rien` |
| Journal exportable | bouton d'export CSV de la vue 06 ; `reports/d08/journal_paper_trading.csv` |
| Nouvelles séances sans toucher au snapshot de D02 | `data/paper/barres_paper.parquet` ; `raccorder()` (échelle de prix et contrôle des rendements) |
| Le moteur redonne le backtest de D06 | `tests/test_paper_trading.py` : `test_rejeu_egal_backtest_d06_sur_les_premieres_seances`, `test_rejeu_complet_egal_backtest_d06` (`RUN_SLOW=1`) |
| Anti-fuite, gel, registre, raccord, horloge, lecture Yahoo, ordre proposé en parts (27 tests) | `tests/test_paper_trading.py` |
| Vue 06 : état, ordre en attente, séances en direct, journal | `pages/6_Paper_Trading.py` ; `ui/cache.py` : `registre_paper()` |

### D09 — Tests, graines, reproductibilité

| Exigence | Fichier(s) livré(s) |
|:---|:---|
| Une graine, versionnée, pour toute source d'aléa | `seed: 42` dans `configs/frozen.yaml` ; `src/reproductibilite.py` : `graine()`, `fixer_graines()` ; contrôle statique `test_aucune_source_d_alea_sans_graine_dans_src` |
| Dépendances figées à la version exacte | `requirements.txt` ; `test_toutes_les_dependances_sont_figees_a_une_version_exacte` ; `python -m src.reproductibilite environnement` |
| Empreinte des données, de la configuration, des modèles et des rapports | `reports/d09/manifeste.json` ; `python -m src.reproductibilite manifeste` puis `verifier` |
| Reconstruction en une commande | `python -m src.reproductibilite reconstruire` (ou `make reconstruire`) → `reports/d09/reconstruction.csv` |
| Guide utilisateur : installer, lancer, comprendre les six vues, paper trading, dépannage | `GUIDE_UTILISATEUR.md` |
| Aucun secret exposé | `.env` dans `.gitignore`, `.env.example` sans clé ; `test_aucun_secret_dans_les_fichiers_du_depot` |
| Environnement propre, sans réseau | `.github/workflows/tests.yml` (Python 3.14, `DEMO_MODE=1`, PyTorch CPU, tests) ; `Makefile` |
| Tests de la reproductibilité, de la sécurité et du guide (24 tests) | `tests/test_reproductibilite.py` |

### D10 — Rapport et défense

| Exigence du cahier | Fichier(s) livré(s) |
|:---|:---|
| Présentation de soutenance | [`presentation/Quant_Lab_B09.pptx`](presentation/Quant_Lab_B09.pptx) |
| Vidéo de la présentation | [YouTube : présentation du projet](https://youtu.be/793fxlXmhHc?si=Xosg-Kj8mcZE_Ngx) |
| Vidéo de démonstration de l'application | [YouTube : démo de l'application](https://youtu.be/kvCdrlnyLfs?si=S9sT-szgy65NTzJE) |
| Démonstration live | application Streamlit (§15) ; parcours de démonstration (§16) |

### Paramètres gelés (configs/frozen.yaml)

| Paramètre | Valeur |
|:---|:---|
| Actif | DIA |
| Benchmark | SPY |
| Apprentissage | 2018-01-01 → 2022-12-31 |
| Validation | 2023-01-01 → 2024-12-31 |
| Test | 2025-01-01 → 2026-10-30 |
| Horizon cible | 1 séance |
| Grille ARIMA | p, q ∈ [0, 3] |
| Période saisonnière | 5 (hebdomadaire) |
| Exogène SARIMAX | spy\_ret\_lag1 |
| Seed | 42 |
| Risque : niveaux VaR / ES | 95 % et 99 % (alphas 0,05 et 0,01) |
| Risque : grille de modèles | GARCH(1,1), GJR-GARCH(1,1,1), EGARCH(1,1,1) × lois normale, t, skewt |
| Risque : EWMA | λ = 0,94 (RiskMetrics) |
| Risque : simulation historique | fenêtre de 250 séances |
| Risque : écart-type glissant | fenêtre de 20 séances |
| Risque : capital | 100 000 $ |
| Risque : tests ES d'Acerbi-Székely | 5 000 simulations, seuil des tests 5 % |
| ML : retards DIA | 1, 2, 3, 4, 5 |
| ML : retards SPY | 1, 2, 3 |
| ML : moyennes glissantes | 5 et 20 séances, fermées en t−1 |
| ML : écart-type glissant | 20 séances |
| ML : volatilité du D04 en variable | oui (`sigma_d04`) |
| Stratégie : capital | 100 000 $ fictifs, long ou cash, fraction investie dans [0, 1] |
| Stratégie : coûts par côté | frais 0,05 % + glissement 0,05 % = 0,10 % ; sensibilité × 2 |
| Stratégie : taux sans risque du Sharpe | 0 % (cash non rémunéré) |
| Stratégie : quantités | fractionnaires autorisées |
| Stratégie : sources de prévision | historical_mean, SARIMAX, Ridge, Forêt, Boosting, MLP |
| Stratégie : grille (validation seule) | seuil d'entrée 0 ; 0,02 ; 0,05 % · seuil de sortie −0,05 ; −0,02 ; 0 % · volatilité cible aucune ou 1 % · bande 0 ; 0,10 ; 0,25 |
| Stratégie : plafond de risque | w ≤ 2 000 $ / VaR 95 % prévue (D04) |
| Stratégie : règle de choix | meilleur Sharpe net de validation, fixée avant le test |
| Stratégie : moyenne mobile de référence | MM 20 contre MM 100 séances |

---

## 10. Reproduire D04

### Commandes

```bash
python -m pip install -r requirements.txt      # ajoute arch (>= 7.0)
python -m pytest -q                            # attendu : 177 passed, 1 skipped (sans PyTorch : 174 passed, 4 skipped)
python -m nbconvert --to notebook --execute --inplace notebooks/04_risque.ipynb
# Durée ~40 s — exécute le notebook, écrit reports/d04/ et models/risk_params.json
```

Le notebook lit le snapshot Parquet le plus récent de `data/` : aucune connexion réseau n'est nécessaire. Les résultats sont identiques d'une exécution à l'autre, sauf les temps de calcul et la date d'estimation inscrite dans `models/risk_params.json`. Sous Windows, si la console affiche une erreur d'encodage, positionner `PYTHONIOENCODING=utf-8`.

### Fichiers produits

```
models/
  risk_params.json               modèle retenu : type, loi, paramètres gelés, période d'apprentissage

reports/d04/
  arch_lm.csv                    test ARCH-LM (5 et 10 retards), rendements centrés et résidus ARIMA
  grille_modeles.csv             9 modèles : AIC, BIC, log-vraisemblance, persistance, demi-vie, temps
  parametres_retenu.csv          paramètres et p-values du modèle retenu
  diagnostics_residus_std.csv    Ljung-Box z et z², ARCH-LM z, Jarque-Bera
  verification_var_es.csv        violations, Kupiec, Christoffersen, ES vs perte réalisée, Z2 (validation, test)
  eval_volatilite.csv            QLIKE, MSE, Mincer-Zarnowitz contre r² et Parkinson²
  dm_volatilite.csv              Diebold-Mariano sur QLIKE (modèle retenu contre les baselines)
  temps_calcul.csv               temps d'estimation et de prévision par modèle (s)
  risque_date.csv                prévisions datées et réalisations, validation + test
  figures/
    qqplot_residus_std.png
    volatilite_prevue.png
    var_es_violations.png
```

---

## 11. Utiliser le module de risque

L'application (vue Risk Management, D07), la stratégie et le backtest (D06) et le paper trading (D08) ne ré-estiment jamais le modèle de risque : ils rechargent `models/risk_params.json` et appliquent les paramètres gelés aux rendements disponibles.

```python
from src.data import load_closes
from src.risk import rendements_pct, load_risk_model, risk_today, risk_series

r = rendements_pct(load_closes())      # rendements log en % par jour, dernière séance incluse
modele = load_risk_model()             # models/risk_params.json, sans ré-estimation
demain = risk_today(r, modele)         # dict pour la séance t+1 : sigma_pct, var95_pct, es95_pct, var95_usd…
serie = risk_series(r, modele)         # DataFrame indexé par date_cible : backtest D06, graphiques D07
```

`risk_today` renvoie exactement la dernière ligne de `risk_series`. Toutes les VaR et ES sont des pertes positives sur une séance, en % par jour et en USD sur le capital de `configs/frozen.yaml`.

---

## 12. Reproduire D05

Testé avec Python 3.14.0.

### Commandes

```bash
python -m pip install -r requirements.txt      # ajoute scikit-learn

# PyTorch s'installe SEPAREMENT, en version CPU. La roue par defaut de PyPI
# est une version CUDA de ~2 Go dont les DLL echouent sur une machine sans
# GPU NVIDIA (Windows : OSError WinError 1114 sur c10.dll).
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

python -m pytest tests/test_ml.py -q           # attendu : 28 passed
# sans PyTorch : 25 passed, 3 skipped
python -m nbconvert --to notebook --execute --inplace notebooks/05_ml_dl.ipynb
# Durée ~1 min — exécute le notebook, écrit reports/d05/ et ses figures
```

Sans PyTorch, tout D05 reste exécutable sauf le MLP : les trois tests du MLP
sont ignorés proprement — y compris si PyTorch est installé mais cassé, cas
détecté par `tests/test_ml.py::_torch_disponible` — et
`ml_pipeline.executer(avec_mlp=False)` produit les comparatifs sans lui.

Si l'import de PyTorch échoue sous Windows avec `WinError 1114` sur `c10.dll`,
c'est la roue CUDA : la désinstaller et reprendre la commande CPU ci-dessus. Si
l'erreur persiste, installer le
[Microsoft Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe).

Le notebook lit le snapshot Parquet le plus récent de `data/` et le modèle de
risque `models/risk_params.json` : aucune connexion réseau n'est nécessaire. Si
`risk_params.json` est absent, la variable `sigma_d04` est simplement omise et
le reste fonctionne.

### Alternative sans notebook

```python
from src import ml_pipeline as P
out = P.executer()            # sélection sur validation, ajustement, comparatifs
P.ecrire_rapports(out)        # écrit reports/d05/
print(P.synthese(out))
```

### Fichiers produits

```
reports/d05/
  comparatif_validation.csv         RMSE, MAE, Dir acc, R2_oos, DM, coût — validation
  comparatif_test.csv               idem sur le test
  previsions_datees_validation.csv  réalisations et prévisions de chaque modèle
  previsions_datees_test.csv        idem sur le test
  grille_ridge.csv                  grille explorée, RMSE de validation
  grille_foret.csv                  idem forêt aléatoire
  grille_boosting.csv               idem gradient boosting
  grille_mlp.csv                    architectures comparées, nombre de paramètres
  hyperparametres_retenus.csv       hyperparamètres du modèle final, par modèle
  importances.csv                   coefficients Ridge et importances des arbres
  temps_calcul.csv                  estimation, prévision, total, nombre de paramètres
  mlp_courbe_apprentissage.csv      pertes par époque, apprentissage et validation
  figures/
    comparatif_rmse.png             RMSE par modèle, validation et test
    precision_contre_cout.png       figure de synthèse de la variante B09
    mlp_courbe_apprentissage.png    arrêt anticipé sur la validation
    importances.png                 importance des variables
```

### Protocole, en trois lignes

1. Variables de la ligne `t` construites uniquement à partir d'information
   datée `t−1` au plus tard — `tests/test_ml.py` le vérifie en perturbant
   `r(t)` et en contrôlant qu'aucune variable des lignes ≤ `t` ne bouge.
2. `Scaler` ajusté sur l'apprentissage seul : la validation n'est donc pas
   centrée, et un test l'assert.
3. Hyperparamètres choisis sur la validation ; `selectionner()` lève une
   exception si on lui demande le test. Paramètres ensuite gelés, comme en
   D03 et D04.

---

## 13. Reproduire D06

### Commandes

```bash
python -m pip install -r requirements.txt      # aucune dépendance nouvelle pour D06
python -m pytest tests/test_strategy_backtest.py tests/test_modele_gele.py -q   # attendu : 18 passed
python -m pytest -q                            # attendu : 177 passed, 1 skipped (sans PyTorch : 174 passed, 4 skipped)
python -m nbconvert --to notebook --execute --inplace notebooks/06_strategie_backtest.ipynb --ExecutePreprocessor.timeout=600
# Durée ~1 min 20 — grille sur la validation, évaluation, écrit reports/d06/ et models/strategy_params.json
```

D06 ne ré-estime aucun modèle : il lit les prévisions datées de D03
(`reports/d03/previsions_datees.csv`) et de D05
(`reports/d05/previsions_datees_*.csv`), le modèle de risque gelé
(`models/risk_params.json`) et le snapshot Parquet de `data/`. Aucune connexion
réseau n'est nécessaire. Les résultats sont identiques d'une exécution à
l'autre, sauf la date de gel inscrite dans `models/strategy_params.json`. Sous
Windows, si la console affiche une erreur d'encodage, positionner
`PYTHONIOENCODING=utf-8`.

### Fichiers produits

```
models/
  strategy_params.json           source retenue et paramètres gelés de chaque source
  prevision_foret.joblib         modèle de prévision de la source retenue (Forêt) et son scaler, pour D08

reports/d06/
  grille_validation.csv          toutes les combinaisons × sources, métriques de validation, colonne retenu
  resultats_nets.csv             toutes les stratégies × validation / test × coûts ×1 / ×2, toutes les métriques
  efficience_b09.csv             une ligne par source (test) : Sharpe, turnover, frais, temps de calcul, RMSE, R²_oos
  sensibilite_couts.csv          Sharpe, rendement et frais aux coûts ×1 et ×2 (test)
  journal_trades_test.csv        journal des trades de la stratégie retenue sur le test, avec le motif
  courbe_capital.csv             courbes de capital (stratégie retenue, moyenne mobile, buy-and-hold, cash)
  figures/
    courbe_capital.png           capital sur le test, stratégie retenue contre buy-and-hold et cash
    drawdown.png                 baisse depuis le plus haut, stratégie retenue contre buy-and-hold
    efficience_b09.png           Sharpe net contre turnover, un point par source
```

---

## 14. Utiliser la stratégie

L'application (vues Trading Strategy et Backtesting, D07) et le paper trading
(D08) ne refont pas la sélection : ils relisent `models/strategy_params.json`.

```python
from src import backtest as B, strategy as S
from src.data import load_closes
from src.risk import rendements_pct, risk_series

d = S.decision_today()             # dict : date_decision, date_execution, w_cible, quantite_cible, motif…
ohlc, signaux = S.charger_ohlc(), S.charger_signaux()
risque = risk_series(rendements_pct(load_closes()))
dec = S.decider(signaux[d["source"]], risque, ohlc.index, **d["parametres"], budget_var95_usd=2000)
sim = B.simuler(dec, ohlc)         # courbe de capital (cash, quantité, valeur, w) + journal des trades
```

Pour prévoir une nouvelle séance sans ré-ajuster le modèle :
`P.prevoir(P.charger_modele("Foret"), X)` (avec `from src import ml_pipeline as P`),
où `X` vient de `ml_features.build_features` ; la ligne d est la prévision de
la séance d (rendement log décimal, × 100 pour des %).

`decision_today` renvoie exactement la dernière ligne de `decider`. Pour le
paper trading, passer la prévision du lendemain via `signaux=` (Series indexée
par la date de la séance suivante) : la décision porte alors sur la dernière
clôture connue. `B.metriques(sim["courbe"], sim["journal"])` donne les
métriques nettes ; le budget de VaR vaut `S.strategy_config()["budget_var95_usd"]`.

---

## 15. Lancer l'application

Testé avec Python 3.14.0, sous Windows. Aucune clé ni aucun compte n'est nécessaire.

```bash
python -m venv .venv
.venv\Scripts\activate                          # PowerShell : .venv\Scripts\Activate.ps1 ; Linux / macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0   # facultatif : MLP de D05

python -m streamlit run app.py                  # ouvre http://localhost:8501
```

En mode démonstration forcé (aucune requête réseau, interrupteur grisé) :

```bash
DEMO_MODE=1 python -m streamlit run app.py      # bash
```

```powershell
$env:DEMO_MODE="1"; python -m streamlit run app.py   # PowerShell
```

Sans `DEMO_MODE`, l'application démarre quand même en démonstration ; l'interrupteur de la barre latérale permet de passer en mode réseau pour télécharger un nouveau snapshot. Nous écrivons `python -m streamlit` plutôt que `streamlit` seul, parce que le dossier des scripts Python n'est pas toujours dans le `PATH` sous Windows.

Vérifier l'application sans navigateur :

```bash
python -m pytest tests/test_app.py -q          # attendu : 15 passed
```

---

## 16. Parcours de démonstration (5 minutes)

Lancer l'application en démonstration (`$env:DEMO_MODE="1"; python -m streamlit run app.py`). L'accueil s'ouvre : bandeau « Mode démonstration — données gelées du 2026-11-19 », la question B09, le parcours en six étapes et quatre chiffres — R²_oos de test de la Forêt −0,04 %, VaR 95 % de 1 495 $ pour la séance du 2026-11-02, Sharpe net de test 0,168 contre 0,896 pour le buy-and-hold, 152 tests. Les six vues s'ouvrent par la barre latérale ou par les étapes de l'accueil.

1. **01 · Market Data.** Choisir « DIA et SPY », puis « Base 100 » : les fenêtres d'apprentissage, de validation et de test apparaissent en fond. Onglet **Qualité** : 3 contrôles sur 36 signalent des anomalies, et les 12 séances extrêmes tombent en 2020 (mars, avril, juin) et en avril 2025. Onglet **Mise à jour** : le bouton de téléchargement est grisé en démonstration.
2. **02 · Model Laboratory.** Lire l'encadré « À retenir » : aucun des 11 modèles ne bat la moyenne historique de façon significative sur le test. Onglet D05, fenêtre « Test », modèle « Forêt » : au survol du graphique, la date de la prévision et la séance prévue. Cliquer « Relancer l'entraînement D03 » (une vingtaine de secondes) : l'application annonce des chiffres identiques aux rapports enregistrés.
3. **03 · Risk Management.** Les quatre cartes de la séance du 2026-11-02 : σ 0,89 % par jour, VaR 95 % de 1 495 $, ES 95 % de 2 116 $. Passer la VaR à 99 % : violations en rouge. Plus bas, le poids maximal autorisé (100 %, la VaR restant sous le budget de 2 000 $) et le tableau de vérification de D04.
4. **04 · Trading Strategy.** La règle en quatre étapes avec les paramètres gelés de la Forêt. Signal du jour : décision le 2026-10-28, exécution le 2026-10-29, prévision 0,008 %, aucun ordre, position maintenue à 100 %, avec le motif complet. Changer de source pour comparer les décisions.
5. **05 · Backtesting.** Cliquer « Lancer le backtest » (Forêt, test, coûts ×1) : Sharpe net 0,168 contre 0,896 pour le buy-and-hold, 8 672 $ de frais et de glissement en 137 trades. Passer les coûts à ×2 et relancer : Sharpe −0,187. Télécharger le journal en CSV. Onglet **Expérience B09** : Sharpe net contre turnover, une étiquette par source.
6. **06 · Paper Trading.** Tant que `python -m src.paper_trading jour` n'a pas été lancé : le message « Le paper trading (D08) n'a pas encore démarré » et l'aperçu de l'ordre fictif. Ensuite : l'ordre fictif en attente (lu dans le registre) traduit en parts et en dollars, le nombre de séances suivies en direct, le portefeuille et le journal exportable. Aucune séance n'est inventée.

---

## 17. Qui fait quoi

**Hamza Aghazzaf — données, économétrie et risque.** Collecte, audit qualité et snapshots de DIA et SPY (D02). ARIMA, SARIMA et SARIMAX avec SPY retardé (D03). Test ARCH-LM, GARCH(1,1), volatilité prévue, VaR et Expected Shortfall (D04). Vues Market Data et Risk Management.

**Zakaria El Bidali — apprentissage, moteur et simulation.** Ridge ou régression logistique, Random Forest ou gradient boosting, MLP PyTorch (D05). Instrumentation du coût de calcul, mesure centrale de notre variante. Moteur de décision et de backtest (D06). Paper trading et journal exportable (D08). Vues Model Lab, Strategy, Backtesting et Paper Trading.

**Ensemble.** Cadrage et architecture du dépôt (D01). Application Streamlit et assemblage du parcours (D07). Tests, seeds et reproductibilité (D09). Rapport et soutenance (D10).

Chacun de nous doit pouvoir expliquer les modèles, le backtest et la chaîne de décision complète — y compris la partie dont il n'est pas responsable.

Les seeds et les paramètres gelés sont versionnés dans `configs/frozen.yaml`. Les graphiques sont titrés, les unités indiquées, les prévisions confrontées à leurs réalisations. Quand une approche échoue, nous l'expliquons plutôt que de la retirer du rapport : un échec compris vaut mieux qu'un résultat flatteur inexpliqué.

Aucun argent réel n'intervient à aucune étape du projet, et aucun compte de courtage réel n'est ouvert.

## 18. Paper trading (D08)

Argent fictif : 100 000 $ virtuels, aucun ordre n'est transmis à un courtier. D08 suit la stratégie **gelée** de D06 (Forêt, paramètres de `models/strategy_params.json`, modèle `models/prevision_foret.joblib`, risque `models/risk_params.json`) sur des séances réelles **postérieures au 2026-10-30**, fin du snapshot et du test. Rien n'est ré-estimé ni ré-sélectionné.

### Deux fichiers, dont le premier est écrit avant la séance

| Fichier | Rôle |
|:---|:---|
| `reports/d08/decisions_paper.csv` | **Registre des décisions.** Après la clôture de t : prévision du modèle gelé pour t+1, risque (σ, VaR 95 %), poids visé, motif, horodatage UTC, empreintes des données et des fichiers gelés. Une ligne par séance, **ajoutée à la fin** ; une ligne écrite n'est jamais modifiée (`ecrire_registre` refuse toute réécriture). |
| `reports/d08/journal_paper_trading.csv` | **Journal des séances**, lu par la vue 06. Reconstruit à chaque exécution depuis le registre et les prix réels, avec le moteur de D06 (`backtest.simuler` : exécution à l'ouverture de t+1, 0,05 % de frais et 0,05 % de glissement par côté, valorisation à la clôture). |
| `data/paper/barres_paper.parquet` | Prix des séances nouvelles, en ajout seulement. Le snapshot de `data/` n'est jamais modifié. |

### Chaque jour de bourse (≈ 10 minutes)

```bash
# Après la clôture (16 h 15 à New York = 21 h 15 UTC l'hiver, 22 h 15 au Maroc) :
python -m src.paper_trading jour          # télécharge les séances closes, ajoute la décision de demain, réécrit le journal
git add reports/d08 data/paper
git commit -m "D08 : décision pour la séance du <date>"
git push                                   # AVANT l'ouverture de demain (14 h 30 UTC l'hiver, 13 h 30 UTC l'été)
```

La commande affiche l'état (séances suivies, séances **en direct**, valeur), la décision en attente et son motif. Sans réseau : `--sans-reseau`. Lecture seule : `python -m src.paper_trading etat`. Un jour de bourse manqué n'est pas perdu : au lancement suivant, la décision manquante est calculée avec les seules données ≤ t et marquée `rattrapage`.

### Le champ `mode` : ce qui compte comme séance réelle

| Mode | Signification | Compte pour les 5 séances du cahier |
|:---|:---|:---:|
| `direct` | décision écrite **avant** l'ouverture de la séance qu'elle commande (09 h 30 à New York) | oui |
| `rattrapage` | écrite après l'ouverture ; la décision est la même, mais ce n'est plus une preuve en direct | non |
| `rejeu` | rejeu volontaire de séances passées, dans `reports/d08/rejeu/` (`python -m src.paper_trading rejeu --debut 2026-10-30 --fin 2026-12-03`) | non |

L'horodatage est celui de l'horloge de la machine : il n'est une preuve que par la **date du commit Git poussé** avant l'ouverture. C'est pourquoi la commande rappelle le `git push`.

### Garde-fous

- **Anti-fuite** : `decider_seance` écarte toute barre postérieure à t ; les variables du modèle sont datées t−1 au plus tard (`ml_features.build_features`) ; `tests/test_paper_trading.py` sabote les prix futurs et vérifie que la décision ne bouge pas.
- **Fichiers gelés** : chaque ligne porte l'empreinte (`gel_sha256`) de la règle, du modèle de risque, de la configuration et du modèle de prévision. Si l'un d'eux change, `GelModifie` arrête le suivi.
- **Raccord des prix** : Yahoo ré-ajuste tout l'historique à chaque dividende. Les barres nouvelles sont ramenées sur l'échelle de prix déjà stockée (facteur de la dernière séance commune) ; si les rendements de la zone de recouvrement diffèrent de plus de 1e-5, le raccord est refusé et rien n'est écrit. Une séance n'est ajoutée que si elle est close et présente pour DIA et SPY.
- **Séance sans décision** : le journal refuse de se construire (`JournalIncomplet`) plutôt que de supposer « pas d'ordre ».

### Vérification : le moteur redonne le backtest

Rejouer **toute** la fenêtre de test de D06 (458 séances, du 2025-01-02 au 2026-10-29) avec ce moteur, séance après séance, sans jamais voir le futur, redonne la courbe de `reports/d06/courbe_capital.csv` à 1e-15 près (valeur finale 102 441,91 $), les mêmes 137 trades, les mêmes frais (4 336,05 $) et les mêmes motifs. Les 60 premières séances sont vérifiées par `pytest` ; le rejeu complet par `RUN_SLOW=1 python -m pytest tests/test_paper_trading.py` (≈ 2 minutes).

### Limites assumées

- Prix **ajustés** des dividendes, comme en D06 : le dividende est implicitement réinvesti. Les prix exécutés ne sont donc pas les cours bruts affichés par un courtier.
- Le calendrier de bourse vient de `risk.seance_suivante` (`pandas_market_calendars`). Si le jour réel suivant diffère (fermeture exceptionnelle), `charger_barres` ne trouvera pas la séance annoncée et le journal s'arrêtera sur une erreur explicite.
- Seule la source retenue en D06 est suivie, et seulement si son modèle est gelé (Ridge, Forêt, Boosting). Cinq séances en direct est un minimum de démonstration : elles ne démontrent aucune performance.

## 19. Reproductibilité (D09)

Quatre garanties, chacune vérifiable par une commande lancée depuis la racine du dépôt.

| Garantie | Commande | Ce qu'elle dit |
|:---|:---|:---|
| Les versions sont celles de `requirements.txt` | `python -m src.reproductibilite environnement` | Tableau paquet par paquet (`ok`, `ecart`, `absent`) ; `--strict` donne un code d'erreur au moindre écart |
| Rien n'a bougé depuis le gel | `python -m src.reproductibilite verifier` | Compare l'empreinte SHA-256 des données, de la configuration, des modèles gelés et des CSV D02-D06 à `reports/d09/manifeste.json` |
| Les rapports se refabriquent | `python -m src.reproductibilite reconstruire` | Rejoue les notebooks 02 à 06 **dans une copie** du dépôt (réseau coupé) et compare chaque CSV produit au CSV du dépôt |
| Les tests passent en environnement propre | `.github/workflows/tests.yml` | À chaque push : installation depuis zéro, `environnement --strict`, `verifier`, `pytest` |

### Créer le manifeste (une fois, puis après chaque ré-exécution volontaire d'un notebook)

```bash
python -m src.reproductibilite verifier        # état actuel (refuse s'il n'y a pas encore de manifeste)
python -m src.reproductibilite manifeste       # écrit reports/d09/manifeste.json
python -m src.reproductibilite manifeste --maj # remplace un manifeste existant, sciemment
```

Le manifeste enregistre aussi l'environnement qui a produit les fichiers (Python, système, versions). Les durées mesurées (`temps_calcul*.csv`) en sont exclues : elles changent à chaque exécution. Les empreintes des fichiers texte ignorent CRLF et LF, de sorte qu'un même dépôt donne la même empreinte sous Windows et sous Linux. Le paper trading (`data/paper`, `reports/d08`) a ses propres empreintes (§18).

### Lire le résultat de `reconstruire`

`reports/d09/reconstruction.csv` : une ligne par notebook (durée, `ok` / `echec` / `delai`) et une par fichier comparé.

- `identique` : mêmes valeurs au bit près ;
- `tolerable` : mêmes lignes, colonnes et textes ; les nombres diffèrent de moins de 1e-4 (absolu + relatif). La colonne `ecart_max` donne l'écart réel, `colonne` la colonne concernée ;
- `different` : un écart plus grand, ou une forme, un texte ou une colonne différents. Ce n'est pas forcément une erreur, c'est une alerte à expliquer.

Les champs d'horodatage des JSON (`date_gel`) sont ignorés.

### Ce que nous avons mesuré

- **D06 est reproductible au bit près des flottants** : le notebook 06 rejoué seul donne des écarts de 1e-10 sur la valeur finale et les montants, et les paramètres de risque gelés sont identiques.
- **D04 dépend de la plate-forme** : les optimiseurs `arch` et `statsmodels` ne convergent pas exactement au même point selon le système et la version de Python. Sur une machine Linux avec Python 3.13, certaines valeurs de `grille_modeles.csv` s'écartent de 0,03 ; les modèles retenus ne changent pas, mais les rapports ne se reproduisent pas à 1e-6. Quand D04 est rejoué avant D06, cet écart se propage aux poids et à la courbe de capital (`courbe_capital.csv`, de l'ordre du dixième de dollar sur 100 000 $).
- **Les cinq notebooks ont été exécutés avec quatre versions de Python** (3.10, 3.12, 3.13, 3.14, lisibles dans `metadata.language_info` de chaque notebook). La référence est celle de l'en-tête de `requirements.txt` ; `environnement` signale tout écart.

### Seeds

La graine de `configs/frozen.yaml` pilote : `random_state` des forêts et du boosting, `torch.manual_seed` et le déterminisme du MLP (`src/models/deep.py`), le générateur du test ES d'Acerbi-Székely (`np.random.default_rng(seed)`). Ridge et les modèles ARIMA n'ont pas d'aléa. `test_aucune_source_d_alea_sans_graine_dans_src` lit le code de `src/` et échoue si un modèle à aléa ou un `default_rng()` n'a pas de graine.

### Limites assumées

- `reconstruire` demande un environnement complet (Jupyter, PyTorch pour le notebook 05) et dure plusieurs minutes (notebook 05 et MLP compris).
- La CI vérifie que le dépôt se construit et se teste depuis zéro ; elle ne remplace pas `reconstruire`, trop long pour s'exécuter à chaque push.
- Un écart d'environnement (`ecart`) n'invalide pas un résultat, il dit seulement que la reproduction à l'identique n'est plus garantie.
