import os
import pandas as pd
import streamlit as st

from src.dataset import BankDataset
from src.model import BankModel
from src.visualizer import DataVisualizer

st.set_page_config(
    page_title="Bank Marketing - Machine Learning",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Fira Sans', system-ui, -apple-system, sans-serif;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1160px;
    }
    .app-subtitle {
        color: #94A3B8;
        font-size: 0.98rem;
        margin-top: -0.35rem;
        margin-bottom: 1.4rem;
    }
    .result-box-yes {
        border: 1px solid #15803D;
        border-left: 4px solid #22C55E;
        background-color: rgba(21, 128, 61, 0.16);
        color: #F1F5F9;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-top: 0.75rem;
    }
    .result-box-no {
        border: 1px solid #334155;
        border-left: 4px solid #64748B;
        background-color: #111827;
        color: #F1F5F9;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        margin-top: 0.75rem;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        padding: 0.9rem 1.05rem;
        border-radius: 6px;
        transition: border-color 150ms ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: #334155;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.84rem;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'Fira Code', monospace;
        font-variant-numeric: tabular-nums;
        color: #F8FAFC;
    }
    button:focus-visible, input:focus-visible, select:focus-visible {
        outline: 2px solid #22C55E !important;
        outline-offset: 2px !important;
    }
    @media (prefers-reduced-motion: reduce) {
        * {
            transition: none !important;
            animation: none !important;
        }
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEFAULT_CSV_PATH = os.path.join("data", "bank-full.csv")
PAGES = [
    "Accueil",
    "Données",
    "Visualisation",
    "Apprentissage",
    "Évaluation",
    "Prédiction",
]


DEFAULT_TEST_PROFILES = [
    {
        "Profil": "Profil A — Cadre jeune, épargne élevée, sans crédit",
        "age": 29,
        "job": "management",
        "marital": "single",
        "education": "tertiary",
        "balance": 3800.0,
        "housing": "no",
        "loan": "no",
    },
    {
        "Profil": "Profil B — Technicien marié, profil intermédiaire",
        "age": 35,
        "job": "technician",
        "marital": "married",
        "education": "tertiary",
        "balance": 2500.0,
        "housing": "no",
        "loan": "no",
    },
    {
        "Profil": "Profil C — Ouvrier avec crédits et faible solde",
        "age": 42,
        "job": "blue-collar",
        "marital": "married",
        "education": "primary",
        "balance": 120.0,
        "housing": "yes",
        "loan": "yes",
    },
]


def init_state():
    if "dataset_obj" not in st.session_state:
        st.session_state.dataset_obj = BankDataset(DEFAULT_CSV_PATH)
    if "visualizer" not in st.session_state or st.session_state.visualizer.theme != "plotly_dark":
        st.session_state.visualizer = DataVisualizer()
    if "trained_models" not in st.session_state:
        st.session_state.trained_models = {}
    if "cv_results" not in st.session_state:
        st.session_state.cv_results = None
    if "splits" not in st.session_state:
        st.session_state.splits = None
    if "upload_signature" not in st.session_state:
        st.session_state.upload_signature = None


init_state()

st.sidebar.title("Bank Marketing - Machine Learning")
st.sidebar.markdown("**Menu principal**")
page = st.sidebar.radio("Aller vers", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
uploaded_csv = st.sidebar.file_uploader(
    "Charger un autre fichier bank-full.csv (optionnel)",
    type=["csv"],
)

dataset_obj: BankDataset = st.session_state.dataset_obj
viz: DataVisualizer = st.session_state.visualizer

current_sig = (uploaded_csv.name, uploaded_csv.size) if uploaded_csv is not None else None

try:
    df = dataset_obj.load(uploaded_file=uploaded_csv if uploaded_csv is not None else None)
except FileNotFoundError:
    st.error(
        "Le fichier `data/bank-full.csv` est introuvable. Place-le dans `data/bank-full.csv` "
        "ou importe-le via le menu latéral."
    )
    st.stop()

if st.session_state.splits is None or current_sig != st.session_state.upload_signature:
    X_train, X_test, y_train, y_test, preprocessor = dataset_obj.prepare(
        test_size=0.2,
        random_state=42,
    )
    st.session_state.splits = (X_train, X_test, y_train, y_test, preprocessor)
    if current_sig != st.session_state.upload_signature:
        st.session_state.trained_models = {}
        st.session_state.cv_results = None
        st.session_state.upload_signature = current_sig

X_train, X_test, y_train, y_test, preprocessor = st.session_state.splits


# ==============================================================================
# PAGE 1 : ACCUEIL
# ==============================================================================
if page == "Accueil":
    st.title("Bank Marketing - Machine Learning")
    st.markdown(
        '<div class="app-subtitle">Analyse des données clients et prédiction des souscriptions '
        "aux dépôts à terme (dataset UCI Bank Marketing).</div>",
        unsafe_allow_html=True,
    )

    stats = dataset_obj.describe()
    raw_cols = dataset_obj.raw_shape[1] if dataset_obj.raw_shape else stats["n_cols"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Clients analysés", f"{stats['n_clients']:,}".replace(",", " "))
    col2.metric("Variables retenues", f"{stats['n_cols']} / {raw_cols}")
    col3.metric("Taux de souscription", f"{stats['subscription_rate']} %")
    col4.metric("Modèles entraînés", f"{len(st.session_state.trained_models)} / 3")

    st.markdown("---")
    c_left, c_right = st.columns([1.3, 1])

    with c_left:
        st.header("Objectif de l'étude")
        st.write(
            "Cette application aide l'équipe marketing à cibler les clients les plus susceptibles "
            "de souscrire à un dépôt à terme à partir de leur profil démographique et financier."
        )
        st.markdown(
            """
            * **Exploration (`Données`)** : aperçu des observations, statistiques, valeurs manquantes et filtre d'âge.
            * **Visualisation (`Visualisation`)** : répartition des souscriptions, âges, taux par profession et soldes.
            * **Apprentissage (`Apprentissage`)** : entraînement de la Régression logistique, de l'Arbre de décision et de la Forêt aléatoire.
            * **Évaluation (`Évaluation`)** : comparaison des scores, matrices de confusion et analyse critique.
            * **Prédiction (`Prédiction`)** : simulation d'un nouveau profil client et estimation de la probabilité.
            """
        )

    with c_right:
        st.header("Périmètre des variables")
        var_table = pd.DataFrame(
            {
                "Variable": ["age", "job", "marital", "education", "balance", "housing", "loan", "y"],
                "Type": [
                    "Numérique",
                    "Catégorielle",
                    "Catégorielle",
                    "Catégorielle",
                    "Numérique",
                    "Catégorielle",
                    "Catégorielle",
                    "Cible (yes / no)",
                ],
                "Rôle": [
                    "Âge du client",
                    "Profession",
                    "Situation matrimoniale",
                    "Niveau d'études",
                    "Solde moyen annuel",
                    "Crédit immobilier",
                    "Prêt personnel",
                    "Souscription au dépôt",
                ],
            }
        )
        st.dataframe(var_table, width="stretch", hide_index=True)


# ==============================================================================
# PAGE 2 : DONNÉES
# ==============================================================================
elif page == "Données":
    st.title("Exploration des données")
    st.write("Inspection du jeu de données `bank-full.csv` (séparateur `;`) et filtrage interactif.")

    min_age = int(df["age"].min())
    max_age = int(df["age"].max())
    age_range = st.slider(
        "Filtrer par tranche d'âge",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age),
    )

    filtered_df = dataset_obj.filter_by_age(age_range)
    info = dataset_obj.describe(filtered_df)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Nombre de clients", f"{info['n_clients']:,}".replace(",", " "))
    m2.metric("Nombre de colonnes", info["n_cols"])
    m3.metric("Valeurs manquantes", info["missing_total"])
    m4.metric("Souscriptions (Oui)", f"{info['subscription_rate']} %")
    st.caption(
        f"Forme (`df.shape`) du sous-ensemble affiché : `{filtered_df.shape}` "
        f"(fichier complet brut : `{dataset_obj.raw_shape}`)."
    )

    st.header("1. Dix premières observations")
    st.dataframe(filtered_df.head(10), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.header("2. Statistiques descriptives (numériques)")
        st.dataframe(info["numeric_summary"], width="stretch")
    with c2:
        st.header("3. Résumé des variables catégorielles")
        st.dataframe(info["categorical_summary"], width="stretch")

    st.header("4. Valeurs manquantes par colonne")
    st.dataframe(
        info["missing_by_col"].rename("Valeurs manquantes").to_frame(),
        width="stretch",
    )

    with st.expander("Réponses aux questions d'exploration"):
        st.write(
            f"- **Nombre de clients** : {dataset_obj.describe()['n_clients']:,} observations au total.".replace(",", " ")
        )
        st.write("- **Variables numériques** : `age`, `balance`.")
        st.write("- **Variables catégorielles** : `job`, `marital`, `education`, `housing`, `loan` (et cible `y`).")
        st.write(f"- **Pourcentage de clients ayant souscrit (`yes`)** : {dataset_obj.describe()['subscription_rate']} %.")


# ==============================================================================
# PAGE 3 : VISUALISATION
# ==============================================================================
elif page == "Visualisation":
    st.title("Visualisation interactive")
    st.write("Analyse graphique des souscriptions, de l'âge, des professions et du solde bancaire.")

    show_outliers = st.checkbox(
        "Afficher les valeurs extrêmes sur la boîte à moustaches des soldes",
        value=False,
    )

    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.plotly_chart(viz.pie(df), width="stretch", theme=None)
    with row1_col2:
        st.plotly_chart(viz.histogram(df), width="stretch", theme=None)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.plotly_chart(viz.subscription_by_job(df), width="stretch", theme=None)
    with row2_col2:
        st.plotly_chart(viz.boxplot(df, show_outliers=show_outliers), width="stretch", theme=None)

    with st.expander("Interprétations clés"):
        no_pct = round(float((df["y"].str.lower() == "no").mean() * 100), 2)
        yes_pct = round(100.0 - no_pct, 2)
        job_rates = (
            df.assign(y_num=(df["y"].str.lower() == "yes").astype(int))
            .groupby("job")["y_num"]
            .mean()
            .sort_values(ascending=False)
            * 100
        )
        top_jobs = ", ".join(f"`{job}` ({rate:.2f} %)" for job, rate in job_rates.head(3).items())
        bal_stats = df.groupby(df["y"].str.lower())["balance"].agg(["median", "mean"])
        st.write(
            f"- **Classe majoritaire** : `no` ({no_pct} % contre {yes_pct} % de `yes`), "
            "ce qui traduit un net déséquilibre de classes."
        )
        st.write(f"- **Professions à plus fort taux** : {top_jobs}.")
        st.write(
            f"- **Solde bancaire** : les souscripteurs (`yes`) affichent un solde médian de "
            f"{bal_stats.loc['yes', 'median']:.0f} € (moyenne {bal_stats.loc['yes', 'mean']:.0f} €) "
            f"contre {bal_stats.loc['no', 'median']:.0f} € (moyenne {bal_stats.loc['no', 'mean']:.0f} €) "
            "pour les non-souscripteurs (`no`)."
        )


# ==============================================================================
# PAGE 4 : APPRENTISSAGE
# ==============================================================================
elif page == "Apprentissage":
    st.title("Apprentissage automatique")
    st.write(
        "Le prétraitement (`StandardScaler` sur les variables numériques et `OneHotEncoder` "
        "avec `handle_unknown='ignore'` sur les variables catégorielles) est ajusté uniquement sur "
        "l'ensemble d'entraînement (`80 %` stratifié) via un `Pipeline`."
    )

    st.header("Configuration de l'apprentissage")
    col_cfg1, col_cfg2 = st.columns([1.2, 1])

    with col_cfg1:
        model_choice = st.selectbox(
            "Algorithme",
            list(BankModel.SUPPORTED_MODELS),
        )

        if model_choice == "Régression logistique":
            param_val = st.slider(
                "Régularisation inverse (C)",
                min_value=0.01,
                max_value=10.0,
                value=1.0,
                step=0.05,
            )
        elif model_choice == "Arbre de décision":
            param_val = st.slider(
                "Profondeur maximale (max_depth)",
                min_value=1,
                max_value=25,
                value=6,
                step=1,
            )
        else:
            param_val = st.slider(
                "Nombre d'arbres (n_estimators)",
                min_value=20,
                max_value=300,
                value=100,
                step=10,
            )

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            train_clicked = st.button("Entraîner le modèle", type="primary")
        with b_col2:
            train_all_clicked = st.button("Entraîner les 3 modèles (défaut)")

    with col_cfg2:
        st.markdown("**État des modèles en mémoire (`session_state`)**")
        for name in BankModel.SUPPORTED_MODELS:
            trained = name in st.session_state.trained_models
            status = f"Entraîné (param={st.session_state.trained_models[name].hyperparam_value})" if trained else "Non entraîné"
            st.write(f"- **{name}** : {status}")

    if train_clicked:
        with st.spinner(f"Entraînement de {model_choice} en cours..."):
            bank_model = BankModel(
                model_name=model_choice,
                preprocessor=preprocessor,
                hyperparam_value=param_val,
            ).train(X_train, y_train)
            st.session_state.trained_models[model_choice] = bank_model
            st.session_state.cv_results = None
        st.success(f"{model_choice} entraîné et sauvegardé dans la session.")

    if train_all_clicked:
        default_params = {
            "Régression logistique": 1.0,
            "Arbre de décision": 6,
            "Forêt aléatoire": 100,
        }
        with st.spinner("Entraînement des 3 modèles en cours..."):
            for name, hp in default_params.items():
                st.session_state.trained_models[name] = BankModel(
                    model_name=name,
                    preprocessor=preprocessor,
                    hyperparam_value=hp,
                ).train(X_train, y_train)
            st.session_state.cv_results = None
        st.success("Les 3 modèles ont été entraînés et sauvegardés dans la session.")

    with st.expander("Pourquoi séparer entraînement et test ?"):
        st.write(
            "Séparer les données (`80 %` train / `20 %` test stratifié) permet d'évaluer la capacité "
            "de généralisation du modèle sur des clients jamais vus et d'éviter le surapprentissage."
        )


# ==============================================================================
# PAGE 5 : ÉVALUATION
# ==============================================================================
elif page == "Évaluation":
    st.title("Évaluation des modèles")
    st.write("Comparaison sur la partition de test (`20 %`) des modèles entraînés.")

    trained_dict: dict[str, BankModel] = st.session_state.trained_models
    if not trained_dict:
        st.info("Aucun modèle entraîné pour l'instant. Va dans la page **Apprentissage** pour entraîner au moins un modèle.")
        st.stop()

    evaluations = [m.evaluate(X_test, y_test) for m in trained_dict.values()]
    metrics_df = pd.DataFrame(
        [
            {
                "Modèle": ev["Modèle"],
                "Hyperparamètre": ev["Hyperparamètre"],
                "Accuracy": ev["Accuracy"],
                "Precision": ev["Precision"],
                "Recall": ev["Recall"],
                "F1-score": ev["F1-score"],
            }
            for ev in evaluations
        ]
    )

    st.header("Tableau comparatif des performances")
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    st.header("Matrice de confusion")
    selected_eval_name = st.selectbox("Choisir un modèle à inspecter", list(trained_dict.keys()))
    selected_eval = next(ev for ev in evaluations if ev["Modèle"] == selected_eval_name)
    st.plotly_chart(
        viz.confusion_matrix_fig(selected_eval["confusion_matrix"], selected_eval_name),
        width="stretch",
        theme=None,
    )

    st.header("Comparaison graphique des modèles")
    st.plotly_chart(viz.model_comparison_fig(metrics_df), width="stretch", theme=None)

    st.header("Validation croisée stratifiée (5 plis)")
    if st.button("Calculer la validation croisée sur X_train"):
        with st.spinner("Validation croisée en cours..."):
            st.session_state.cv_results = pd.DataFrame(
                [m.cross_validate(X_train, y_train, cv=5) for m in trained_dict.values()]
            )
    if st.session_state.cv_results is not None:
        st.dataframe(st.session_state.cv_results, width="stretch", hide_index=True)

    with st.expander("Guide d'interprétation pour le rapport"):
        best_acc = metrics_df.loc[metrics_df["Accuracy"].idxmax(), "Modèle"]
        best_f1 = metrics_df.loc[metrics_df["F1-score"].idxmax(), "Modèle"]
        st.write(f"- **Meilleure Accuracy** : `{best_acc}` ({metrics_df['Accuracy'].max():.4f}).")
        st.write(f"- **Meilleur F1-score** : `{best_f1}` ({metrics_df['F1-score'].max():.4f}).")
        st.write("- **Accuracy seule insuffisante** : comme 88,3 % des clients répondent `no`, un modèle qui prédit presque uniquement `no` atteint ~88,3 % d'accuracy tout en ratant la quasi-totalité des souscripteurs (`Recall` proche de 0).")
        st.write("- **Choix du modèle** : privilégier le modèle au meilleur `F1-score` (compromis précision/rappel sur la classe positive `yes`), confirmé par la validation croisée.")


# ==============================================================================
# PAGE 6 : PRÉDICTION
# ==============================================================================
elif page == "Prédiction":
    st.title("Prédiction bancaire")
    st.write("Renseigne le profil d'un client pour estimer sa probabilité de souscription à un dépôt à terme.")

    trained_dict: dict[str, BankModel] = st.session_state.trained_models
    if not trained_dict:
        st.warning("Entraîne d'abord un modèle dans la page **Apprentissage** pour effectuer une prédiction.")
        st.stop()

    active_model_name = st.selectbox("Modèle utilisé pour la prédiction", list(trained_dict.keys()))
    active_model = trained_dict[active_model_name]

    with st.form("client_prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Âge", min_value=18, max_value=100, value=35, step=1)
            marital = st.selectbox(
                "Situation matrimoniale",
                sorted(df["marital"].unique().tolist()),
            )
            balance = st.number_input("Solde bancaire (€)", min_value=-10000, max_value=200000, value=2500, step=100)
            loan = st.selectbox("Prêt personnel", ["no", "yes"])

        with c2:
            job = st.selectbox("Profession", sorted(df["job"].unique().tolist()))
            education = st.selectbox("Niveau d'études", sorted(df["education"].unique().tolist()))
            housing = st.selectbox("Crédit immobilier", ["no", "yes"])

        submitted = st.form_submit_button("Prédire la souscription", type="primary")

    if submitted:
        client_df = pd.DataFrame(
            [
                {
                    "age": int(age),
                    "job": job,
                    "marital": marital,
                    "education": education,
                    "balance": float(balance),
                    "housing": housing,
                    "loan": loan,
                }
            ]
        )

        pred_class = int(active_model.predict(client_df)[0])
        proba_yes = float(active_model.predict_proba(client_df)[0][1])
        proba_pct = round(proba_yes * 100, 1)

        st.subheader("Résultat de la prédiction")
        st.progress(min(max(proba_yes, 0.0), 1.0))

        if pred_class == 1:
            st.markdown(
                f'<div class="result-box-yes"><strong>Souscription : Oui</strong><br>'
                f"Probabilité estimée : <strong>{proba_pct} %</strong></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-box-no"><strong>Souscription : Non</strong><br>'
                f"Probabilité estimée : <strong>{proba_pct} %</strong></div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    with st.expander("Jeu de test : 3 profils clients distincts"):
        st.write("Évaluation groupée de trois profils contrastés avec le modèle sélectionné ci-dessus.")
        if st.button("Exécuter les 3 profils de test"):
            profiles_df = pd.DataFrame(DEFAULT_TEST_PROFILES)
            X_profiles = profiles_df[BankDataset.FEATURES]
            preds = active_model.predict(X_profiles)
            probas = active_model.predict_proba(X_profiles)[:, 1]
            results_df = profiles_df.copy()
            results_df["Prédiction"] = ["Oui" if int(p) == 1 else "Non" for p in preds]
            results_df["Probabilité Oui (%)"] = [round(float(pr) * 100, 1) for pr in probas]
            st.dataframe(results_df, width="stretch", hide_index=True)