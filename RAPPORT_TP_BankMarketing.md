# Rapport de TP : Streamlit et Machine Learning — Bank Marketing

**Université d'Excellence Internationale** — Parcours ILD / IA (Licence)  
**Enseignant** : Solemane COULIBALY  
**Thème** : Analyse et prédiction des souscriptions bancaires (*Bank Marketing*)  
**Source des données** : UCI Machine Learning Repository — `bank-full.csv` (<https://archive.ics.uci.edu/dataset/222/bank+marketing>)

---

## 1. Contexte, architecture applicative et approche POO

L'application web interactive **Bank Marketing - Machine Learning** permet à une équipe marketing bancaire d'explorer les données de campagnes précédentes, de visualiser les profils à forte appétence pour un dépôt à terme, d'entraîner et de comparer trois algorithmes de classification supervisée, puis d'estimer en temps réel la probabilité de souscription d'un nouveau client.

### Structure et navigation (Exercice 1)
L'interface Streamlit (`app.py`) s'articule autour d'un menu latéral (`st.sidebar.radio`) donnant accès à **six pages** :
`Accueil`, `Données`, `Visualisation`, `Apprentissage`, `Évaluation` et `Prédiction`.

> **[Emplacement Capture d'écran 1]** : *Page `Accueil` montrant le titre `Bank Marketing - Machine Learning`, le menu latéral à 6 pages et les indicateurs clés (`45 211` clients, `8 / 17` variables retenues, `11.7 %` de souscription).*

### Architecture orientée objet (Exercice bonus)
La logique métier est structurée dans le package `src/` selon trois classes encapsulées :

| Classe | Fichier | Attributs principaux | Méthodes clés |
| :--- | :--- | :--- | :--- |
| `BankDataset` | `src/dataset.py` | `_csv_path`, `_df`, `_raw_shape` | `load()`, `filter_by_age()`, `describe()`, `build_preprocessor()`, `prepare()` |
| `DataVisualizer` | `src/visualizer.py` | `_theme`, `PALETTE`, `BINARY_MAP` | `pie()`, `histogram()`, `subscription_by_job()`, `boxplot()`, `confusion_matrix_fig()`, `model_comparison_fig()` |
| `BankModel` | `src/model.py` | `_model_name`, `_preprocessor`, `_hyperparam_value`, `_pipeline`, `_is_fitted` | `train()`, `predict()`, `predict_proba()`, `evaluate()`, `cross_validate()` |

L'usage de propriétés (`@property`), du clonage du préprocesseur (`sklearn.base.clone`) et de `st.session_state` garantit l'isolation entre modèles et la persistance lors de la navigation entre pages.

---

## 2. Exploration des données (Exercice 2)

Le fichier `data/bank-full.csv` (séparateur `;`) est chargé via `pd.read_csv(..., sep=";")`. L'application affiche les 10 premières lignes, la forme (`df.shape`), les statistiques descriptives (`describe()`), le décompte des valeurs manquantes (`isnull().sum()`) ainsi qu'un curseur interactif (`st.slider`) pour filtrer par tranche d'âge.

### Réponses aux questions d'exploration
- **Nombre de clients présents dans le jeu de données** : **`45 211` observations** (pour `17` colonnes brutes, dont `8` variables retenues pour le TP, avec **`0` valeur manquante**).
- **Variables numériques vs variables catégorielles** :
  - **2 variables numériques** : `age` (min : 18 ans, médiane : 39 ans, moyenne : 40,94 ans, max : 95 ans) et `balance` (solde annuel moyen : min `-8 019 €`, médiane `448 €`, moyenne `1 362,27 €`, max `102 127 €`).
  - **5 variables catégorielles explicatives** : `job` (12 professions), `marital` (3 statuts), `education` (4 niveaux), `housing` (`yes`/`no`), `loan` (`yes`/`no`), auxquelles s'ajoute la variable cible binaire `y` (`yes`/`no`).
- **Pourcentage de clients ayant souscrit (`y = yes`)** : **`11,70 %`** (soit `5 289` souscripteurs contre `39 922` non-souscripteurs).

> **[Emplacement Capture d'écran 2]** : *Page `Données` affichant le filtre d'âge interactif, les métriques de volume, les 10 premières lignes et les tableaux `describe()`.*

---

## 3. Visualisation interactive et interprétation (Exercice 3)

Quatre graphiques Plotly interactifs sont générés par `DataVisualizer` dans la page `Visualisation` :

1. **Distribution des souscriptions (`px.pie`)** : diagramme en anneau confirmant le fort déséquilibre entre `Non` (`88,30 %`) et `Oui` (`11,70 %`).
2. **Distribution de l'âge (`px.histogram`)** : concentration majoritaire des clients dans les tranches actives **`26-35` ans** (`15 571` clients) et **`36-45` ans** (`13 856` clients), suivies de `46-55` (`9 548`), `56-65` (`4 149`), `18-25` (`1 336`) et `66+` (`751`).
3. **Taux de souscription par profession (`px.bar` via `groupby`)** : après conversion temporaire de `y` (`yes` → `1`, `no` → `0`), les professions les plus enclines à souscrire sont **`student` (`28,68 %`)** et **`retired` (`22,79 %`)**, devant `unemployed` (`15,50 %`) et `management` (`13,76 %`). À l'inverse, `blue-collar` (`7,27 %`) et `entrepreneur` (`8,27 %`) souscrivent nettement moins.
4. **Solde bancaire selon la souscription (`px.box`)** : un filtrage optionnel entre le 1er et le 99e centile permet de lire clairement les distributions sans écrasement par les valeurs extrêmes.

### Réponses aux questions de visualisation
- **Classe majoritaire** : **`no` (`88,30 %`)**, soit près de 7,5 fois plus fréquente que `yes` (`11,70 %`).
- **Professions aux taux de souscription les plus élevés** : **`student` (`28,68 %`)**, **`retired` (`22,79 %`)** et **`unemployed` (`15,50 %`)**.
- **Différence entre les soldes bancaires des souscripteurs et des non-souscripteurs** : oui, les souscripteurs (`yes`) disposent d'un solde significativement plus élevé : **médiane de `733 €`** (Q1 = `210 €`, Q3 = `2 159 €`, moyenne = `1 804,27 €`) contre une **médiane de `417 €`** (Q1 = `58 €`, Q3 = `1 345 €`, moyenne = `1 303,71 €`) chez les non-souscripteurs (`no`).

> **[Emplacement Capture d'écran 3]** : *Page `Visualisation` présentant la grille des 4 graphiques Plotly (`pie`, `histogram`, `bar` par profession, `boxplot` des soldes).*

---

## 4. Prétraitement, apprentissage et évaluation (Exercices 4, 5 et 6)

### Prétraitement et séparation (Exercice 4)
Les 7 variables explicatives (`age`, `job`, `marital`, `education`, `balance`, `housing`, `loan`) sont séparées de la cible binaire `y` (`yes` → `1`, `no` → `0`), puis découpées via `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` en **`36 168` observations d'entraînement** et **`9 043` observations de test** (conservant exactement `11,70 %` de positifs dans chaque sous-ensemble). Un `ColumnTransformer` applique `StandardScaler` aux variables numériques et `OneHotEncoder(handle_unknown="ignore")` aux variables catégorielles, le tout encapsulé dans un `Pipeline`.

- **Pourquoi séparer les données d'entraînement et de test ?**  
  Cette séparation permet d'évaluer la capacité de généralisation du modèle sur des clients jamais vus lors de l'apprentissage et de détecter un éventuel surapprentissage (*overfitting*). L'ajustement (`fit`) du préprocesseur **uniquement sur `X_train`** évite toute fuite de données (*data leakage*) depuis l'ensemble de test (moyennes, écarts-types ou catégories).

### Comparaison des modèles entraînés (Exercices 5 et 6)
Les trois algorithmes ont été entraînés sur `X_train` avec leurs hyperparamètres par défaut et évalués sur `X_test` (`9 043` clients), complétés par une validation croisée stratifiée à 5 plis (`StratifiedKFold`) sur `X_train` :

| Modèle | Hyperparamètre | Accuracy (Test) | Precision (Test) | Recall (Test) | F1-score (Test) | F1-score CV (5 plis) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Régression logistique | `C = 1.0` | **0.8829** | 0.0000 | 0.0000 | 0.0000 | 0.0014 |
| Arbre de décision | `max_depth = 6` | 0.8827 | 0.2857 | 0.0019 | 0.0038 | 0.0290 |
| **Forêt aléatoire** | **`n_estimators = 100`** | 0.8760 | **0.4489** | **0.2618** | **0.3307** | **0.3081** |

#### Analyse des matrices de confusion (`X_test`)
- **Régression logistique (`C = 1.0`)** : `VN = 7 984`, `FP = 1`, `FN = 1 058`, `TP = 0`. Le modèle linéaire, pénalisé par le déséquilibre de classes et l'absence de variables de campagne (comme `duration`), ne franchit presque jamais le seuil de `0,5` et manque la totalité des `1 058` souscripteurs réels.
- **Arbre de décision (`max_depth = 6`)** : `VN = 7 980`, `FP = 5`, `FN = 1 056`, `TP = 2`. Comportement très proche d'un classificateur majoritaire à profondeur modérée.
- **Forêt aléatoire (`n_estimators = 100`)** : `VN = 7 645`, `FP = 340`, `FN = 781`, `TP = 277`. C'est le seul modèle capable d'isoler des sous-profils non linéaires favorables et d'identifier **`277` vrais souscripteurs**.

### Réponses aux questions d'évaluation
- **Quel modèle possède la meilleure Accuracy ?** La **Régression logistique** (`0.8829`), suivie de très près par l'Arbre de décision (`0.8827`).
- **Quel modèle possède le meilleur F1-score ?** La **Forêt aléatoire** (`0.3307` sur test, confirmé à `0.3081` en validation croisée 5 plis).
- **Pourquoi l'Accuracy seule est-elle insuffisante ?** Sur un jeu déséquilibré à `88,30 %` de `no`, un classificateur qui prédit quasi systématiquement `no` obtient mécaniquement ~`88,3 %` d'accuracy tout en ayant un **Recall nul (`0,00 %`)** sur la classe cible `yes`, le rendant inutilisable pour une campagne marketing.
- **Quel modèle retenez-vous et pourquoi ?** Nous retenons la **Forêt aléatoire (`n_estimators = 100`)**. Bien que son Accuracy soit très légèrement inférieure (`0.8760`), c'est le seul modèle qui offre un **F1-score exploitable (`0.3307`)**, une précision de `44,89 %` et un rappel de `26,18 %` validés de manière cohérente en validation croisée (`0.3081`).

> **[Emplacement Capture d'écran 4]** : *Page `Apprentissage` (configuration des hyperparamètres et état `session_state`) et page `Évaluation` (tableau comparatif, matrice de confusion de la Forêt aléatoire et graphique en barres).*

---

## 5. Prédiction d'un nouveau client — Test de 3 profils (Exercice 7)

La page `Prédiction` propose un formulaire (`st.form`) qui construit un DataFrame aux 7 colonnes exactes et appelle `predict()` et `predict_proba()`. Trois profils clients contrastés ont été testés avec les modèles entraînés (et vérifiés via `tests/verify_tp.py`) :

| Profil testé | Caractéristiques (`age`, `job`, `marital`, `education`, `balance`, `housing`, `loan`) | Forêt aléatoire (`n=100`) | Arbre de décision (`d=6`) | Régression logistique (`C=1.0`) |
| :--- | :--- | :---: | :---: | :---: |
| **Profil A** (Favorable) | `29`, `management`, `single`, `tertiary`, `3 800 €`, `no`, `no` | **Oui (`70,0 %`)** | Non (`31,2 %`) | Non (`23,6 %`) |
| **Profil B** (Intermédiaire) | `35`, `technician`, `married`, `tertiary`, `2 500 €`, `no`, `no` | **Non (`20,0 %`)** | Non (`21,5 %`) | Non (`16,0 %`) |
| **Profil C** (Défavorable) | `42`, `blue-collar`, `married`, `primary`, `120 €`, `yes`, `yes` | **Non (`19,0 %`)** | Non (`3,8 %`) | Non (`2,9 %`) |

### Interprétation des prédictions
- **Profil A** combine des facteurs statistiquement porteurs (célibataire, niveau supérieur, profession `management`, solde confortable de `3 800 €`, aucun crédit en cours) : la **Forêt aléatoire** capte cette synergie non linéaire et prédit **`Oui` à `70,0 %`**, là où les modèles trop contraints restent sous le seuil de `50 %`.
- **Profil B** représente un profil médian (`technician`, marié, solde `2 500 €`) : tous les modèles estiment une probabilité modérée (`16 %` à `21,5 %`), conduisant à une prédiction **`Non`** cohérente avec le taux de base (`11,7 %`).
- **Profil C** cumule les facteurs défavorables (`blue-collar`, niveau primaire, faible solde de `120 €`, double endettement immobilier et personnel) : les trois modèles concluent unanimement **`Non`** avec les probabilités les plus basses (`2,9 %` à `19,0 %`).

> **[Emplacement Capture d'écran 5]** : *Page `Prédiction` montrant le formulaire renseigné pour le Profil A, le résultat `Souscription : Oui (70.0 %)` et le tableau récapitulatif des 3 profils testés.*

---

## 6. Conclusion

L'application répond à l'ensemble du cahier des charges du TP : exploration interactive filtrée par âge, visualisations Plotly dynamiques, pipeline Scikit-learn sans fuite de données, comparaison rigoureuse de trois classificateurs avec validation croisée, prédiction sur formulaire et architecture POO modulaire (`BankDataset`, `DataVisualizer`, `BankModel`). L'analyse confirme la nécessité d'évaluer les modèles déséquilibrés au moyen du couple Précision/Rappel et du **F1-score**, qui désignent la **Forêt aléatoire** comme modèle le plus pertinent pour le ciblage marketing.
