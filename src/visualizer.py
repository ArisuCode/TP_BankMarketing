import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class DataVisualizer:
    """Générateur de figures Plotly interactives pour l'exploration et l'évaluation."""

    PALETTE = ["#3B82F6", "#0EA5E9", "#10B981", "#F59E0B", "#64748B"]
    BINARY_MAP = {"no": "Non", "yes": "Oui"}

    def __init__(self, theme: str | None = None):
        self._theme = theme

    @property
    def theme(self) -> str | None:
        return self._theme

    def _style_fig(self, fig: go.Figure, title: str, height: int = 410) -> go.Figure:
        # Laisse les couleurs de texte/grille au thème Streamlit pour supporter clair et sombre.
        layout_kwargs = dict(
            title=dict(text=title, font=dict(size=16)),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, system-ui, sans-serif", size=12),
            height=height,
            margin=dict(t=55, b=45, l=45, r=25),
        )
        if self._theme is not None:
            layout_kwargs["template"] = self._theme
        fig.update_layout(**layout_kwargs)
        return fig

    def pie(self, df: pd.DataFrame) -> go.Figure:
        """Diagramme en anneau de la répartition globale des souscriptions."""
        counts = (
            df["y"]
            .str.lower()
            .map(self.BINARY_MAP)
            .value_counts()
            .reset_index()
        )
        counts.columns = ["Souscription", "Effectif"]

        fig = px.pie(
            counts,
            names="Souscription",
            values="Effectif",
            hole=0.45,
            color="Souscription",
            color_discrete_map={"Non": "#64748B", "Oui": "#3B82F6"},
        )
        fig.update_traces(
            textposition="inside",
            textinfo="percent+label",
            textfont=dict(color="#FFFFFF", size=13),
            hovertemplate="<b>%{label}</b><br>Clients : %{value:,}<br>Part : %{percent}<extra></extra>",
        )
        return self._style_fig(fig, "1. Distribution des souscriptions")

    def histogram(self, df: pd.DataFrame) -> go.Figure:
        """Histogramme des clients regroupés par tranches d'âge."""
        bins = [17, 25, 35, 45, 55, 65, 120]
        labels = ["18-25", "26-35", "36-45", "46-55", "56-65", "66+"]
        temp = df[["age"]].copy()
        temp["Tranche d'âge"] = pd.cut(temp["age"], bins=bins, labels=labels, right=True).astype(str)

        fig = px.histogram(
            temp,
            x="Tranche d'âge",
            category_orders={"Tranche d'âge": labels},
            color_discrete_sequence=["#3B82F6"],
        )
        fig.update_traces(
            hovertemplate="<b>Tranche %{x}</b><br>Clients : %{y:,}<extra></extra>"
        )
        fig.update_layout(bargap=0.15)
        fig.update_xaxes(title="Tranche d'âge (ans)")
        fig.update_yaxes(title="Nombre de clients")
        return self._style_fig(fig, "2. Distribution de l'âge des clients")

    def subscription_by_job(self, df: pd.DataFrame) -> go.Figure:
        """Diagramme en barres du taux de souscription (%) par profession."""
        temp = df.copy()
        temp["y_num"] = (temp["y"].str.lower() == "yes").astype(int)

        rates = (
            temp.groupby("job", as_index=False)["y_num"]
            .mean()
            .sort_values("y_num", ascending=False)
        )
        rates["taux_pct"] = (rates["y_num"] * 100).round(2)

        fig = px.bar(
            rates,
            x="job",
            y="taux_pct",
            color_discrete_sequence=["#0EA5E9"],
            text="taux_pct",
        )
        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Taux de souscription : %{y:.2f}%<extra></extra>",
        )
        fig.update_xaxes(title="Profession", tickangle=-25)
        fig.update_yaxes(
            title="Taux de souscription (%)",
            range=[0, float(rates["taux_pct"].max()) * 1.18],
        )
        return self._style_fig(fig, "3. Taux de souscription par profession", height=430)

    def boxplot(self, df: pd.DataFrame, show_outliers: bool = False) -> go.Figure:
        """Boîte à moustaches du solde bancaire moyen selon le statut de souscription."""
        plot_df = df.copy()
        plot_df["Souscription"] = plot_df["y"].str.lower().map(self.BINARY_MAP)

        if show_outliers:
            display_df = plot_df
            y_title = "Solde bancaire moyen (€)"
        else:
            # Filtre 1er-99e centile pour éviter l'écrasement visuel dû aux valeurs extrêmes.
            q01 = plot_df["balance"].quantile(0.01)
            q99 = plot_df["balance"].quantile(0.99)
            display_df = plot_df[(plot_df["balance"] >= q01) & (plot_df["balance"] <= q99)]
            y_title = "Solde bancaire moyen (€) [1er–99e centile]"

        fig = px.box(
            display_df,
            x="Souscription",
            y="balance",
            color="Souscription",
            color_discrete_map={"Non": "#64748B", "Oui": "#3B82F6"},
            points="outliers" if show_outliers else False,
        )
        fig.update_xaxes(title="Souscription à un dépôt à terme")
        fig.update_yaxes(title=y_title)
        return self._style_fig(fig, "4. Distribution du solde bancaire selon la souscription")

    def confusion_matrix_fig(self, cm, model_name: str) -> go.Figure:
        """Carte thermique annotée de la matrice de confusion."""
        labels = ["Non (0)", "Oui (1)"]
        fig = px.imshow(
            cm,
            x=labels,
            y=labels,
            color_continuous_scale=["#E2E8F0", "#1D4ED8"],
            aspect="auto",
        )
        fig.update_traces(
            hovertemplate="Réel : %{y}<br>Prédit : %{x}<br>Effectif : %{z:,}<extra></extra>",
        )
        cell_names = [["Vrais négatifs", "Faux positifs"], ["Faux négatifs", "Vrais positifs"]]
        max_val = float(cm.max()) if cm.max() > 0 else 1.0
        for r in range(2):
            for c in range(2):
                val = int(cm[r][c])
                # Couleur d'annotation contrastée selon l'intensité de la cellule.
                font_color = "#FFFFFF" if (val / max_val) > 0.45 else "#0F172A"
                fig.add_annotation(
                    x=labels[c],
                    y=labels[r],
                    text=f"<b>{val:,}</b><br>{cell_names[r][c]}".replace(",", " "),
                    showarrow=False,
                    font=dict(color=font_color, size=14),
                )
        fig.update_xaxes(title="Classe prédite", side="top")
        fig.update_yaxes(title="Classe réelle")
        return self._style_fig(fig, f"Matrice de confusion — {model_name}", height=390)

    def model_comparison_fig(self, metrics_df: pd.DataFrame) -> go.Figure:
        """Graphique en barres groupées comparant les 4 métriques entre modèles."""
        melted = metrics_df.melt(
            id_vars="Modèle",
            value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
            var_name="Métrique",
            value_name="Score",
        )
        fig = px.bar(
            melted,
            x="Modèle",
            y="Score",
            color="Métrique",
            barmode="group",
            color_discrete_sequence=["#3B82F6", "#0EA5E9", "#F59E0B", "#10B981"],
        )
        fig.update_yaxes(range=[0, 1.05], title="Score")
        fig.update_xaxes(title="Modèle de classification")
        return self._style_fig(fig, "Comparaison des performances sur l'ensemble de test", height=420)