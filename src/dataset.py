import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class BankDataset:
    """Gestionnaire de chargement, exploration et préparation du jeu Bank Marketing."""

    FEATURES = ["age", "job", "marital", "education", "balance", "housing", "loan"]
    NUMERIC_FEATURES = ["age", "balance"]
    CATEGORICAL_FEATURES = ["job", "marital", "education", "housing", "loan"]
    TARGET = "y"

    def __init__(self, csv_path: str = "data/bank-full.csv"):
        self._csv_path = csv_path
        self._df: pd.DataFrame | None = None
        self._raw_shape: tuple[int, int] | None = None

    @property
    def csv_path(self) -> str:
        return self._csv_path

    @property
    def raw_shape(self) -> tuple[int, int] | None:
        return self._raw_shape

    @property
    def df(self) -> pd.DataFrame:
        if self._df is None:
            return self.load()
        return self._df

    def load(self, uploaded_file=None) -> pd.DataFrame:
        """Charge le CSV (séparateur ';'), retient les 8 colonnes du TP et nettoie les types."""
        source = uploaded_file if uploaded_file is not None else self._csv_path
        raw_df = pd.read_csv(source, sep=";")
        self._raw_shape = raw_df.shape
        raw_df.columns = [col.strip().lower() for col in raw_df.columns]

        available_cols = [c for c in self.FEATURES + [self.TARGET] if c in raw_df.columns]
        clean_df = raw_df[available_cols].copy()

        for col in self.NUMERIC_FEATURES:
            if col in clean_df.columns:
                clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

        for col in self.CATEGORICAL_FEATURES + [self.TARGET]:
            if col in clean_df.columns:
                clean_df[col] = clean_df[col].astype(str).str.strip()

        clean_df = clean_df.dropna(subset=self.FEATURES + [self.TARGET]).reset_index(drop=True)
        self._df = clean_df
        return self._df

    def filter_by_age(self, age_range: tuple[int, int]) -> pd.DataFrame:
        """Retourne les clients dont l'âge est compris dans l'intervalle demandé."""
        data = self.df
        low, high = age_range
        return data[(data["age"] >= low) & (data["age"] <= high)].copy()

    def describe(self, subset: pd.DataFrame | None = None) -> dict:
        """Calcule les métriques de volume, valeurs manquantes et résumés statistiques."""
        data = subset if subset is not None else self.df
        total_rows, total_cols = data.shape
        missing_total = int(data.isnull().sum().sum())
        sub_rate = float((data[self.TARGET].str.lower() == "yes").mean() * 100)
        return {
            "n_clients": int(total_rows),
            "n_cols": int(total_cols),
            "missing_by_col": data.isnull().sum(),
            "missing_total": missing_total,
            "subscription_rate": round(sub_rate, 2),
            "numeric_summary": data[self.NUMERIC_FEATURES].describe(),
            "categorical_summary": data[self.CATEGORICAL_FEATURES + [self.TARGET]].describe().astype(str),
        }

    def build_preprocessor(self) -> ColumnTransformer:
        """Construit le ColumnTransformer (StandardScaler + OneHotEncoder)."""
        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.NUMERIC_FEATURES),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    self.CATEGORICAL_FEATURES,
                ),
            ],
            remainder="drop",
        )

    def prepare(self, test_size: float = 0.2, random_state: int = 42):
        """Sépare X/y de façon stratifiée (80/20 par défaut) et renvoie le préprocesseur."""
        data = self.df
        X = data[self.FEATURES].copy()
        y = (data[self.TARGET].str.lower() == "yes").astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        preprocessor = self.build_preprocessor()
        return X_train, X_test, y_train, y_test, preprocessor