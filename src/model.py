import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


class BankModel:
    """Encapsule un pipeline scikit-learn (prétraitement + classificateur) et son évaluation."""

    SUPPORTED_MODELS = ("Régression logistique", "Arbre de décision", "Forêt aléatoire")

    def __init__(self, model_name: str, preprocessor, hyperparam_value):
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Modèle non supporté : {model_name}")
        self._model_name = model_name
        self._preprocessor = preprocessor
        self._hyperparam_value = hyperparam_value
        self._pipeline = self._build_pipeline()
        self._is_fitted = False

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def hyperparam_value(self):
        return self._hyperparam_value

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def pipeline(self) -> Pipeline:
        return self._pipeline

    def _build_estimator(self):
        if self._model_name == "Régression logistique":
            return LogisticRegression(C=float(self._hyperparam_value), max_iter=1000, random_state=42)
        if self._model_name == "Arbre de décision":
            return DecisionTreeClassifier(max_depth=int(self._hyperparam_value), random_state=42)
        return RandomForestClassifier(
            n_estimators=int(self._hyperparam_value),
            n_jobs=-1,
            random_state=42,
        )

    def _build_pipeline(self) -> Pipeline:
        # Clone le préprocesseur pour isoler chaque modèle entraîné.
        return Pipeline(
            steps=[
                ("preprocessor", clone(self._preprocessor)),
                ("classifier", self._build_estimator()),
            ]
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> "BankModel":
        """Ajuste le pipeline complet sur l'ensemble d'entraînement."""
        self._pipeline.fit(X_train, y_train)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame):
        """Prédit la classe binaire (0 ou 1) pour de nouvelles observations."""
        if not self._is_fitted:
            raise RuntimeError("Le modèle doit être entraîné avant de prédire.")
        return self._pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame):
        """Retourne les probabilités prédites par classe."""
        if not self._is_fitted:
            raise RuntimeError("Le modèle doit être entraîné avant d'estimer une probabilité.")
        return self._pipeline.predict_proba(X)

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Évalue le modèle sur l'ensemble de test et retourne métriques + matrice."""
        y_pred = self.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        return {
            "Modèle": self._model_name,
            "Hyperparamètre": self._hyperparam_value,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1-score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "confusion_matrix": cm,
        }

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> dict:
        """Évalue la stabilité du pipeline par validation croisée stratifiée."""
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_validate(
            self._build_pipeline(),
            X,
            y,
            cv=skf,
            scoring=["accuracy", "precision", "recall", "f1"],
            n_jobs=-1,
        )
        return {
            "Modèle": self._model_name,
            "Accuracy CV": round(float(scores["test_accuracy"].mean()), 4),
            "Precision CV": round(float(scores["test_precision"].mean()), 4),
            "Recall CV": round(float(scores["test_recall"].mean()), 4),
            "F1-score CV": round(float(scores["test_f1"].mean()), 4),
        }