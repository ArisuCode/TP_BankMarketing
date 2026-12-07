"""Script de vérification bout-en-bout du TP Bank Marketing (POO, modèles, profils et UI Streamlit)."""

import os
import sys

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.dataset import BankDataset
from src.model import BankModel
from src.visualizer import DataVisualizer

TEST_PROFILES = [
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


def verify_pipeline_and_profiles():
    csv_path = os.path.join(ROOT_DIR, "data", "bank-full.csv")
    ds = BankDataset(csv_path)
    df = ds.load()

    assert ds.raw_shape == (45211, 17), f"Shape brute inattendue : {ds.raw_shape}"
    assert df.shape == (45211, 8), f"Shape nettoyée inattendue : {df.shape}"

    desc = ds.describe()
    assert desc["missing_total"] == 0
    assert desc["subscription_rate"] == 11.7

    filtered = ds.filter_by_age((25, 40))
    assert (filtered["age"] >= 25).all() and (filtered["age"] <= 40).all()

    X_train, X_test, y_train, y_test, pre = ds.prepare(test_size=0.2, random_state=42)
    assert len(X_train) == 36168 and len(X_test) == 9043

    viz = DataVisualizer()
    for fig in [viz.pie(df), viz.histogram(df), viz.subscription_by_job(df), viz.boxplot(df)]:
        assert len(fig.data) > 0

    configs = [
        ("Régression logistique", 1.0),
        ("Arbre de décision", 6),
        ("Forêt aléatoire", 100),
    ]
    evals = []
    trained = {}
    for name, hp in configs:
        model = BankModel(name, pre, hp).train(X_train, y_train)
        trained[name] = model
        ev = model.evaluate(X_test, y_test)
        evals.append(ev)
        assert len(viz.confusion_matrix_fig(ev["confusion_matrix"], name).data) > 0

    metrics_df = pd.DataFrame(
        [{k: v for k, v in ev.items() if k != "confusion_matrix"} for ev in evals]
    )
    assert len(viz.model_comparison_fig(metrics_df).data) == 4
    print("=== ÉVALUATION SUR X_TEST ===")
    print(metrics_df.to_string(index=False))

    profiles_df = pd.DataFrame(TEST_PROFILES)
    X_profiles = profiles_df[BankDataset.FEATURES]
    print("\n=== PRÉDICTION DES 3 PROFILS CLIENTS ===")
    for name, model in trained.items():
        preds = model.predict(X_profiles)
        probas = model.predict_proba(X_profiles)[:, 1]
        print(f"\nModèle : {name}")
        for idx, row in profiles_df.iterrows():
            label = "Oui" if int(preds[idx]) == 1 else "Non"
            print(f"  - {row['Profil']} -> {label} ({probas[idx] * 100:.1f} %)")


def verify_streamlit_ui():
    from streamlit.testing.v1 import AppTest

    app_path = os.path.join(ROOT_DIR, "app.py")
    os.chdir(ROOT_DIR)
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception, f"Exception à l'accueil : {at.exception}"

    # Navigation sur Données et Visualisation
    for page_name in ["Données", "Visualisation"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception sur {page_name} : {at.exception}"

    # Entraînement des 3 modèles sur Apprentissage
    at.sidebar.radio[0].set_value("Apprentissage").run()
    assert not at.exception, f"Exception sur Apprentissage : {at.exception}"
    at.button[1].click().run()
    assert not at.exception, f"Exception lors de l'entraînement groupé : {at.exception}"
    assert len(at.session_state["trained_models"]) == 3

    # Évaluation
    at.sidebar.radio[0].set_value("Évaluation").run()
    assert not at.exception, f"Exception sur Évaluation : {at.exception}"

    # Prédiction (formulaire + 3 profils de test)
    at.sidebar.radio[0].set_value("Prédiction").run()
    assert not at.exception, f"Exception sur Prédiction : {at.exception}"
    at.button[0].click().run()
    assert not at.exception, f"Exception lors de la soumission du formulaire : {at.exception}"
    at.button[1].click().run()
    assert not at.exception, f"Exception lors du test des 3 profils : {at.exception}"
    print("\n=== TEST UI STREAMLIT : SUCCÈS (6 pages + entraînement + prédictions) ===")


if __name__ == "__main__":
    verify_pipeline_and_profiles()
    verify_streamlit_ui()
