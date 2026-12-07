# Bank Marketing - Machine Learning

Application web interactive développée avec **Streamlit**, **Pandas**, **Scikit-learn** et **Plotly** pour explorer le jeu de données *Bank Marketing*, visualiser les facteurs de souscription à un dépôt à terme, entraîner et comparer trois modèles de classification supervisée, et prédire la probabilité de souscription d'un nouveau client.

## Source des données

- **Jeu de données** : *Bank Marketing* (`bank-full.csv`, séparateur `;`) — **45 211 observations** et **17 colonnes brutes** (8 variables retenues pour la modélisation : `age`, `job`, `marital`, `education`, `balance`, `housing`, `loan` et la cible `y`).
- **Lien officiel UCI** : <https://archive.ics.uci.edu/dataset/222/bank+marketing>

## Structure du projet

```text
TP_BankMarketing/
├── app.py                        # Application Streamlit multi-pages (6 sections)
├── data/
│   └── bank-full.csv             # Jeu de données Bank Marketing (UCI)
├── src/
│   ├── __init__.py               # Exports des classes métier
│   ├── dataset.py                # Classe BankDataset (chargement, stats, split, préprocesseur)
│   ├── visualizer.py             # Classe DataVisualizer (graphiques Plotly interactifs)
│   └── model.py                  # Classe BankModel (pipeline ML, évaluation, validation croisée)
├── tests/
│   └── verify_tp.py              # Tests bout-en-bout (POO, modèles, 3 profils, AppTest UI)
├── RAPPORT_TP_BankMarketing.md   # Rapport de TP structuré (source Markdown)
├── RAPPORT_TP_BankMarketing.pdf  # Rapport de TP mis en page (3 à 5 pages)
├── requirements.txt              # Dépendances Python
└── README.md                     # Documentation du projet
```

## Installation et exécution

1. Installer les dépendances dans l'environnement Python :

```bash
pip install -r requirements.txt
```

2. Lancer l'application Streamlit depuis le dossier `TP_BankMarketing/` :

```bash
streamlit run app.py
```

3. Exécuter la suite de vérification automatisée (pipeline ML, 3 profils clients et interface Streamlit) :

```bash
python tests/verify_tp.py
```

## Architecture orientée objet (POO)

Le code métier est isolé de l'interface graphique dans le package `src/` autour de trois classes principales :

- **`BankDataset`** (`src/dataset.py`) : encapsule le chemin du CSV (`_csv_path`), le DataFrame nettoyé (`_df`) et la forme brute (`_raw_shape`). Expose `load()`, `filter_by_age()`, `describe()`, `build_preprocessor()` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) et `prepare()` (séparation stratifiée 80 % / 20 %, `random_state=42`).
- **`DataVisualizer`** (`src/visualizer.py`) : encapsule le thème Plotly (`_theme`) et génère les graphiques interactifs via `pie()`, `histogram()`, `subscription_by_job()`, `boxplot()`, `confusion_matrix_fig()` et `model_comparison_fig()`.
- **`BankModel`** (`src/model.py`) : encapsule le nom de l'algorithme, l'hyperparamètre (`C`, `max_depth` ou `n_estimators`), un clone du préprocesseur et le `Pipeline` Scikit-learn (`_pipeline`). Expose `train()`, `predict()`, `predict_proba()`, `evaluate()` et `cross_validate()`.
