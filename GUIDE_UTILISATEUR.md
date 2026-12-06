# Guide utilisateur — Quant Lab B09 (DIA)

Ce guide s'adresse à quelqu'un qui découvre le dépôt : installer, lancer, comprendre chaque écran,
suivre le paper trading, tester et reproduire. Le détail scientifique est dans `README.md`.

Tout est en **argent fictif** (100 000 $ virtuels). Aucune clé, aucun compte de courtage, aucun mot de passe n'est nécessaire.

---

## 1. Installer (une fois)

Prérequis : **Python 3.11 ou plus** et `git`. Le dépôt a été figé avec Python 3.14 (voir `requirements.txt`).

```bash
git clone https://github.com/Zakaria12e/dia-quant-lab.git
cd dia-quant-lab
python -m venv .venv
.venv\Scripts\Activate.ps1            # PowerShell. Linux / macOS : source .venv/bin/activate
python -m pip install -r requirements.txt
```

PyTorch est **facultatif** (uniquement pour le MLP de D05). L'application et les tests fonctionnent sans lui.
Pour l'ajouter : `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0`
(ne pas prendre la roue CUDA par défaut de PyPI, elle échoue sur une machine sans carte NVIDIA).

Vérifier l'installation :

```bash
python -m src.reproductibilite environnement   # versions installées contre requirements.txt
python -m src.reproductibilite verifier        # données, modèles et rapports non modifiés
```

Un écart de version n'empêche pas de travailler ; il signifie qu'un arrondi peut varier.

## 2. Lancer l'application

```bash
python -m streamlit run app.py                 # ouvre http://localhost:8501
```

Mode démonstration (aucune requête réseau, c'est le mode conseillé pour une présentation) :

```powershell
$env:DEMO_MODE="1"; python -m streamlit run app.py     # PowerShell
```
```bash
DEMO_MODE=1 python -m streamlit run app.py             # bash
```

Un bandeau en haut de chaque page indique le mode. Le fichier `.env.example` liste les variables possibles ; l'application ne lit pas `.env` toute seule, il faut exporter la variable dans le terminal.

## 3. Les six vues, dans l'ordre du parcours

| Vue | À quoi elle sert | Un premier geste |
|:---|:---|:---|
| **01 · Market Data** | Les prix du DIA et du SPY, l'audit de qualité | Choisir « Base 100 » ; ouvrir l'onglet **Qualité** |
| **02 · Model Laboratory** | Les 11 modèles (SARIMAX, Ridge, forêt, boosting, MLP) comparés sur validation et test, avec leur coût de calcul | Lire l'encadré « À retenir » ; cliquer « Relancer l'entraînement D03 » |
| **03 · Risk Management** | Volatilité prévue, VaR et ES du lendemain, poids maximal autorisé | Passer la VaR de 95 % à 99 % |
| **04 · Trading Strategy** | La règle de décision écrite, avec ses paramètres gelés, et le signal du jour | Changer de source pour comparer les décisions |
| **05 · Backtesting** | Courbe de capital, trades, frais et glissement, comparaison avec le buy-and-hold | « Lancer le backtest », puis coûts ×2 |
| **06 · Paper Trading** | Les séances réelles postérieures au gel : ordre proposé, portefeuille, journal exportable | Lire « Ordre proposé » ; télécharger le journal CSV |

Lire un résultat sans le surestimer : un Sharpe net inférieur à celui du buy-and-hold est un résultat valide, pas une erreur. Une absence d'ordre aussi, quand le motif l'explique.

## 4. Le paper trading au quotidien (D08)

La stratégie est **gelée** : rien n'est ré-entraîné. Chaque jour de bourse, après la clôture de New York (21:15 UTC pour être large) :

```bash
python -m src.paper_trading jour                # télécharge les séances manquantes, écrit la décision de demain
git add reports/d08 data/paper
git commit -m "D08: decision for AAAA-MM-JJ"    # AAAA-MM-JJ = date de la séance qui sera exécutée
git push                                         # AVANT l'ouverture de la séance suivante (14:30 UTC en hiver)
```

Le `git push` horodaté est la preuve que la décision précède la séance. Détails, modes `direct` / `rattrapage` / `rejeu` et garde-fous : `README.md`, section 18.

Pour consulter l'état sans rien modifier : `python -m src.paper_trading etat`.

## 5. Lancer les tests

```bash
python -m pytest -q                              # suite complète (environ 3 minutes)
python -m pytest tests/test_reproductibilite.py -q
```

Résultat attendu : tous les tests passent ; seuls le rejeu complet de D08 (`RUN_SLOW=1`) et, sans PyTorch, les tests du MLP sont ignorés.

## 6. Reproduire les résultats (D09)

| Besoin | Commande |
|:---|:---|
| Vérifier que rien n'a bougé depuis le gel | `python -m src.reproductibilite verifier` |
| Rejouer les notebooks 02 à 06 dans une copie et comparer les CSV | `python -m src.reproductibilite reconstruire` |
| Rejouer un seul notebook | `python -m src.reproductibilite reconstruire --notebooks 03` |
| Recréer le manifeste après une ré-exécution volontaire | `python -m src.reproductibilite manifeste --maj` |

La graine du projet (`seed: 42`) et tous les paramètres gelés sont dans `configs/frozen.yaml`. Le résultat de `reconstruire` est écrit dans `reports/d09/reconstruction.csv` ; lire la section 19 du `README.md` pour l'interpréter (écarts `tolerable` ou `different`).

## 7. Dépannage

| Symptôme | Cause probable | Que faire |
|:---|:---|:---|
| `DEMO_MODE=1 : le téléchargement réseau est interdit` | La variable est positionnée | La retirer pour une mise à jour réelle (`Remove-Item Env:DEMO_MODE`), la garder pour la démonstration |
| `InconsistentVersionWarning` de scikit-learn au chargement de la forêt | Version installée différente de 1.8.0 | Sans gravité ; installer la version de `requirements.txt` pour l'éviter |
| Erreur Yahoo ou HTTP 429 | Limite de requêtes | Attendre quelques minutes et relancer `jour` |
| `raccord refusé` | Les prix ajustés de Yahoo ont changé de façon incohérente | Ne rien modifier à la main ; garder le message et le transmettre |
| `OSError WinError 1114` à l'import de PyTorch | Roue CUDA installée | Désinstaller et installer la roue CPU (section 1) |
| `verifier` signale `modifie` | Un fichier suivi a changé | Si c'est voulu (notebook ré-exécuté), `manifeste --maj` ; sinon restaurer avec `git checkout -- <fichier>` |

## 8. Sécurité

- Aucun secret n'est requis ni stocké. `.env` est dans `.gitignore` ; `.env.example` montre le format sans aucune valeur secrète.
- Un test (`tests/test_reproductibilite.py`) parcourt le dépôt à la recherche de clés ou de mots de passe et échoue s'il en trouve.
- Si une clé était ajoutée un jour (par exemple Alpaca Paper), elle va dans `.env` ou dans les secrets de l'hébergeur, jamais dans le code, un notebook ou une capture d'écran.
