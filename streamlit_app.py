# ============================================================
# INTELLIGENT INSURED IDENTIFICATION
# Application Streamlit
# ============================================================

import io
import warnings
from datetime import date

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Intelligent Insured Identification",
    page_icon="🫆",
    layout="wide"
)

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AlexAlkhatib/intelligent-insured-identification/"
    "main/old/data/dataset.csv"
)

FEATURES = [
    "nir_present",
    "nom_present",
    "prenom_present",
    "nb_champs_renseignes",
    "taux_completude",
    "age",
    "duree_activite"
]

st.title("🫆 Intelligent Insured Identification")

st.markdown("""
### Système intelligent d'identification des assurés

Cette application analyse les données des assurés et utilise
un modèle de Machine Learning pour estimer leur statut
d'identification.
""")


# ============================================================
# 2. CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================

@st.cache_data(show_spinner=False)
def load_data(url):

    # Chargement du dataset depuis GitHub Raw
    df = pd.read_csv(url, low_memory=False)

    # Nettoyage des valeurs vides
    df = df.replace(
        ["", " ", "NULL", "null", "None", "NaN", "nan"],
        np.nan
    )

    required_columns = [
        "nir",
        "nom",
        "prenom",
        "date_naissance",
        "date_debut",
        "date_fin",
        "identifie"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Colonnes manquantes dans le dataset : "
            + ", ".join(missing)
        )

    # Conversion des dates
    date_columns = [
        "date_naissance",
        "date_debut",
        "date_fin"
    ]

    for col in date_columns:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )

    # Conversion de certaines colonnes numériques facultatives
    for col in ["bin", "nic"]:
        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # --------------------------------------------------------
    # Création des variables de présence
    # --------------------------------------------------------

    df["nir_present"] = df["nir"].notna().astype(int)
    df["nom_present"] = df["nom"].notna().astype(int)
    df["prenom_present"] = df["prenom"].notna().astype(int)

    # --------------------------------------------------------
    # Calcul de la complétude
    # --------------------------------------------------------

    source_columns = [
        col for col in df.columns
        if col not in FEATURES and col != "identifie"
    ]

    if source_columns:

        df["nb_champs_renseignes"] = (
            df[source_columns].notna().sum(axis=1)
        )

        df["taux_completude"] = (
            df[source_columns].notna().mean(axis=1)
        )

    else:
        df["nb_champs_renseignes"] = 0
        df["taux_completude"] = 0.0

    # --------------------------------------------------------
    # Calcul de l'âge
    # --------------------------------------------------------

    today = pd.Timestamp(date.today())

    df["age"] = (
        today - df["date_naissance"]
    ).dt.days / 365.2425

    # Suppression des âges incohérents
    df.loc[
        (df["age"] < 0) | (df["age"] > 120),
        "age"
    ] = np.nan

    # --------------------------------------------------------
    # Calcul de la durée d'activité
    # --------------------------------------------------------

    df["duree_activite"] = (
        df["date_fin"] - df["date_debut"]
    ).dt.days

    # Les durées négatives sont considérées comme manquantes
    df.loc[
        df["duree_activite"] < 0,
        "duree_activite"
    ] = np.nan

    # --------------------------------------------------------
    # Nettoyage de la variable cible
    # --------------------------------------------------------

    df["identifie"] = pd.to_numeric(
        df["identifie"],
        errors="coerce"
    )

    # Conserver uniquement les lignes avec une cible valide
    df = df.dropna(
        subset=["identifie"]
    ).copy()

    # La cible doit être égale à 0 ou 1
    df = df[
        df["identifie"].isin([0, 1])
    ].copy()

    df["identifie"] = df["identifie"].astype(int)

    if df.empty:
        raise ValueError(
            "Aucune ligne exploitable après nettoyage."
        )

    # --------------------------------------------------------
    # Vérification des variables du modèle
    # --------------------------------------------------------

    for col in FEATURES:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    return df


# ============================================================
# 3. ENTRAÎNEMENT ET OPTIMISATION DU MODÈLE
# ============================================================

@st.cache_resource(show_spinner=False)
def train_model(url):

    df = load_data(url)

    # Vérifier que les deux classes existent
    class_counts = df["identifie"].value_counts()

    if df["identifie"].nunique() != 2:
        raise ValueError(
            "Le dataset doit contenir les deux classes : 0 et 1."
        )

    if class_counts.min() < 4:
        raise ValueError(
            "Chaque classe doit contenir au moins 4 observations "
            "pour effectuer une séparation entraînement/test fiable."
        )

    if len(df) < 10:
        raise ValueError(
            "Le dataset contient trop peu de lignes."
        )

    # --------------------------------------------------------
    # Variables explicatives et cible
    # --------------------------------------------------------

    X = df[FEATURES].copy()
    y = df["identifie"].copy()

    # Conversion forcée en numérique
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remplacement des valeurs infinies par des valeurs manquantes
    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # --------------------------------------------------------
    # Séparation entraînement / test
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------------
    # PIPELINE CORRIGÉ
    # --------------------------------------------------------

    pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            LogisticRegression(
                random_state=42,
                max_iter=3000
            )
        )
    ])

    # --------------------------------------------------------
    # Paramètres d'optimisation
    # --------------------------------------------------------

    param_grid = [
        {
            "model__solver": ["saga"],
            "model__l1_ratio": [0.0, 0.5, 1.0],
            "model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]
        }
    ]

    # Nombre de folds adapté à la classe minoritaire
    min_class_train = y_train.value_counts().min()
    cv_folds = min(3, int(min_class_train))

    if cv_folds < 2:
        raise ValueError(
            "Pas assez d'observations par classe "
            "pour effectuer la validation croisée."
        )

    # --------------------------------------------------------
    # Optimisation du modèle
    # --------------------------------------------------------

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=10,
        cv=cv_folds,
        scoring="accuracy",
        random_state=42,
        n_jobs=1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # --------------------------------------------------------
    # Prédictions
    # --------------------------------------------------------

    y_pred = best_model.predict(X_test)

    # --------------------------------------------------------
    # Calcul des métriques
    # --------------------------------------------------------

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),

        "Precision": precision_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_test,
            y_pred,
            zero_division=0
        ),

        "F1-Score": f1_score(
            y_test,
            y_pred,
            zero_division=0
        )
    }

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    # Rapport de classification
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "Non identifié",
            "Identifié"
        ],
        zero_division=0
    )

    return (
        df,
        best_model,
        metrics,
        cm,
        report,
        search.best_params_,
        search.best_score_
    )


# ============================================================
# 4. CHARGEMENT AUTOMATIQUE DU DATASET ET DU MODÈLE
# ============================================================

st.sidebar.header("📂 Source des données")

st.sidebar.success(
    "Chargement automatique depuis GitHub."
)

st.sidebar.caption(
    "Le dataset est récupéré directement depuis le dépôt GitHub."
)

try:

    with st.spinner(
        "Chargement des données et entraînement du modèle..."
    ):

        (
            dataset,
            best_model,
            metrics,
            cm,
            report,
            best_params,
            cv_score
        ) = train_model(DATA_URL)

except Exception as error:

    st.error(
        f"Une erreur est survenue : {error}"
    )

    st.info(
        "Vérifie que le dépôt GitHub est accessible, "
        "que le fichier CSV existe, que les colonnes attendues "
        "sont présentes et que le dataset contient suffisamment "
        "d'observations pour chaque classe."
    )

    st.stop()


# ============================================================
# 5. FONCTION DE PROTECTION DES DONNÉES PERSONNELLES
# ============================================================

def get_safe_dataset(dataframe):

    """
    Retire les identifiants directs avant affichage
    ou téléchargement.
    """

    sensitive_columns = [
        "nir",
        "nom",
        "prenom"
    ]

    safe_df = dataframe.drop(
        columns=sensitive_columns,
        errors="ignore"
    )

    return safe_df


# ============================================================
# 6. MENU DE NAVIGATION
# ============================================================

st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Exploration des données",
        "Visualisations",
        "Performance du modèle",
        "Identification d'un assuré",
        "Téléchargement"
    ],
    key="main_navigation"
)


# ============================================================
# 7. PAGE ACCUEIL
# ============================================================

if menu == "Accueil":

    st.header("🏠 Tableau de bord")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre d'assurés",
        len(dataset)
    )

    col2.metric(
        "Assurés identifiés",
        int((dataset["identifie"] == 1).sum())
    )

    col3.metric(
        "Assurés non identifiés",
        int((dataset["identifie"] == 0).sum())
    )

    st.markdown("---")

    st.subheader("Présentation du projet")

    st.write("""
    L'objectif de ce projet est de construire un système
    expérimental capable d'estimer si un assuré est identifié
    ou non à partir de certaines caractéristiques de son dossier.

    Le modèle utilise notamment :

    - La présence du NIR.
    - La présence du nom et du prénom.
    - Le nombre de champs renseignés.
    - Le taux de complétude.
    - L'âge de l'assuré.
    - La durée d'activité.

    Le modèle utilisé est une régression logistique optimisée
    avec RandomizedSearchCV.

    Les valeurs manquantes des variables numériques sont
    automatiquement imputées avant la normalisation et
    l'entraînement du modèle.
    """)

    st.warning(
        "Cette application est un outil expérimental d'aide à "
        "l'analyse. Ses prédictions ne doivent jamais constituer "
        "à elles seules une décision administrative concernant "
        "un assuré."
    )

    st.info(
        "Les résultats dépendent de la qualité, de la représentativité "
        "et de l'actualité des données utilisées."
    )

    st.warning(
        "Attention : le NIR, le nom et le prénom sont des données "
        "personnelles. N'utilise pas de données réelles dans un "
        "dépôt GitHub public."
    )


# ============================================================
# 8. EXPLORATION DES DONNÉES
# ============================================================

elif menu == "Exploration des données":

    st.header("🔎 Exploration des données")

    col1, col2 = st.columns(2)

    col1.metric(
        "Nombre de lignes",
        dataset.shape[0]
    )

    col2.metric(
        "Nombre de colonnes",
        dataset.shape[1]
    )

    st.subheader("Aperçu du dataset")

    safe_dataset = get_safe_dataset(dataset)

    st.dataframe(
        safe_dataset.head(10),
        use_container_width=True
    )

    st.caption(
        "Les colonnes NIR, nom et prénom sont masquées dans cet aperçu."
    )

    st.subheader("Informations générales")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Colonnes catégorielles**")

        st.write(
            safe_dataset.select_dtypes(
                include=["object", "category", "str"]
            ).columns.tolist()
        )

    with col2:

        st.write("**Colonnes numériques**")

        st.write(
            safe_dataset.select_dtypes(
                include="number"
            ).columns.tolist()
        )

    st.subheader("Statistiques descriptives")

    st.dataframe(
        safe_dataset.describe(include="all").T,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes")

    missing = (
        safe_dataset.isna()
        .sum()
        .reset_index()
    )

    missing.columns = [
        "Colonne",
        "Valeurs manquantes"
    ]

    st.dataframe(
        missing,
        use_container_width=True
    )

    st.subheader("Valeurs manquantes des variables du modèle")

    model_missing = (
        dataset[FEATURES]
        .isna()
        .sum()
        .reset_index()
    )

    model_missing.columns = [
        "Variable",
        "Valeurs manquantes"
    ]

    st.dataframe(
        model_missing,
        use_container_width=True
    )


# ============================================================
# 9. VISUALISATIONS
# ============================================================

elif menu == "Visualisations":

    st.header("📊 Visualisations")

    # --------------------------------------------------------
    # Répartition de la cible
    # --------------------------------------------------------

    st.subheader("Répartition des assurés")

    fig, ax = plt.subplots(figsize=(7, 4))

    sns.countplot(
        data=dataset,
        x="identifie",
        ax=ax
    )

    ax.set_xticks([0, 1])

    ax.set_xticklabels([
        "Non identifié",
        "Identifié"
    ])

    ax.set_xlabel("Statut")
    ax.set_ylabel("Nombre d'assurés")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Distribution des âges
    # --------------------------------------------------------

    st.subheader("Distribution des âges")

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.histplot(
        data=dataset,
        x="age",
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Âge")
    ax.set_ylabel("Fréquence")

    st.pyplot(fig)
    plt.close(fig)

    if dataset["age"].notna().any():

        st.info(
            f"Âge le plus fréquent : "
            f"{dataset['age'].mode().iloc[0]:.0f} ans"
        )

    # --------------------------------------------------------
    # Non-identifiés par sexe
    # --------------------------------------------------------

    if "sexe" in dataset.columns:

        st.subheader(
            "Assurés non identifiés par sexe"
        )

        non_identifies = dataset[
            dataset["identifie"] == 0
        ]

        fig, ax = plt.subplots(figsize=(7, 4))

        sns.countplot(
            data=non_identifies,
            x="sexe",
            ax=ax
        )

        ax.set_xlabel("Sexe")
        ax.set_ylabel("Nombre d'assurés")

        st.pyplot(fig)
        plt.close(fig)

    # --------------------------------------------------------
    # Complétude
    # --------------------------------------------------------

    st.subheader(
        "Complétude des données et identification"
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.boxplot(
        data=dataset,
        x="identifie",
        y="taux_completude",
        ax=ax
    )

    ax.set_xticks([0, 1])

    ax.set_xticklabels([
        "Non identifié",
        "Identifié"
    ])

    ax.set_xlabel("Statut")
    ax.set_ylabel("Taux de complétude")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Corrélations
    # --------------------------------------------------------

    st.subheader(
        "Corrélation des variables avec l'identification"
    )

    numeric_data = dataset.select_dtypes(
        include="number"
    )

    correlations = numeric_data.corrwith(
        dataset["identifie"]
    ).sort_values(ascending=False)

    correlations = correlations.drop(
        "identifie",
        errors="ignore"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    correlations.plot.bar(ax=ax)

    ax.set_ylabel("Corrélation")
    ax.set_xlabel("Variables")

    ax.tick_params(
        axis="x",
        rotation=45
    )

    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 10. PERFORMANCE DU MODÈLE
# ============================================================

elif menu == "Performance du modèle":

    st.header("🤖 Performance du modèle")

    st.subheader(
        "Résultats de la régression logistique optimisée"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{metrics['Accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{metrics['Precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{metrics['Recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1-Score",
        f"{metrics['F1-Score'] * 100:.2f}%"
    )

    st.markdown("---")

    st.subheader("Validation croisée")

    st.metric(
        "Meilleur score de validation croisée",
        f"{cv_score * 100:.2f}%"
    )

    st.subheader("Meilleurs hyperparamètres")

    st.json(best_params)

    # --------------------------------------------------------
    # Matrice de confusion
    # --------------------------------------------------------

    st.subheader("Matrice de confusion")

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Non identifié",
            "Identifié"
        ],
        yticklabels=[
            "Non identifié",
            "Identifié"
        ],
        ax=ax
    )

    ax.set_xlabel("Prédictions")
    ax.set_ylabel("Valeurs réelles")

    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # Rapport de classification
    # --------------------------------------------------------

    st.subheader("Rapport de classification")

    st.code(report)

    st.caption(
        "Les résultats dépendent du dataset et de la séparation "
        "entraînement/test. Un score élevé ne garantit pas une bonne "
        "performance sur de nouveaux assurés."
    )


# ============================================================
# 11. IDENTIFICATION D'UN NOUVEL ASSURÉ
# ============================================================

elif menu == "Identification d'un assuré":

    st.header("🫆 Tester un nouvel assuré")

    st.write(
        "Renseignez les caractéristiques de l'assuré pour obtenir "
        "une estimation du modèle."
    )

    with st.form("insured_form"):

        col1, col2 = st.columns(2)

        with col1:

            nir_present = st.selectbox(
                "NIR renseigné ?",
                [1, 0],
                format_func=lambda x: (
                    "Oui" if x == 1 else "Non"
                )
            )

            nom_present = st.selectbox(
                "Nom renseigné ?",
                [1, 0],
                format_func=lambda x: (
                    "Oui" if x == 1 else "Non"
                )
            )

            prenom_present = st.selectbox(
                "Prénom renseigné ?",
                [1, 0],
                format_func=lambda x: (
                    "Oui" if x == 1 else "Non"
                )
            )

            nb_champs = st.number_input(
                "Nombre de champs renseignés",
                min_value=0,
                max_value=100,
                value=15
            )

        with col2:

            taux_completude = st.slider(
                "Taux de complétude",
                min_value=0.0,
                max_value=1.0,
                value=0.9,
                step=0.05
            )

            age = st.number_input(
                "Âge",
                min_value=0,
                max_value=120,
                value=35
            )

            duree_activite = st.number_input(
                "Durée d'activité (jours)",
                min_value=0,
                max_value=50000,
                value=2000
            )

        submitted = st.form_submit_button(
            "🔍 Identifier l'assuré",
            use_container_width=True
        )

    if submitted:

        new_data = pd.DataFrame(
            [{
                "nir_present": nir_present,
                "nom_present": nom_present,
                "prenom_present": prenom_present,
                "nb_champs_renseignes": nb_champs,
                "taux_completude": taux_completude,
                "age": age,
                "duree_activite": duree_activite
            }],
            columns=FEATURES
        )

        # Conversion numérique
        new_data = new_data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Prédiction
        prediction = best_model.predict(
            new_data
        )[0]

        probabilities = best_model.predict_proba(
            new_data
        )[0]

        # Récupération de la probabilité de la classe 1
        class_index = list(
            best_model.named_steps["model"].classes_
        ).index(1)

        probability_identified = probabilities[class_index]

        st.markdown("---")

        st.subheader("Résultat de l'analyse")

        if prediction == 1:

            st.success(
                "Résultat estimé : ASSURÉ IDENTIFIÉ"
            )

        else:

            st.warning(
                "Résultat estimé : ASSURÉ NON IDENTIFIÉ"
            )

        st.write(
            "Probabilité estimée de la classe Identifié : "
            f"**{probability_identified * 100:.2f}%**"
        )

        st.progress(
            float(probability_identified)
        )

        st.caption(
            "Cette estimation est indicative. Elle doit être vérifiée "
            "par une personne habilitée avant toute décision."
        )


# ============================================================
# 12. TÉLÉCHARGEMENT
# ============================================================

elif menu == "Téléchargement":

    st.header("📥 Télécharger les résultats")

    st.subheader(
        "Télécharger le dataset traité"
    )

    # Retirer les identifiants directs avant export
    safe_dataset = get_safe_dataset(dataset)

    csv_data = safe_dataset.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Télécharger le dataset CSV",
        data=csv_data,
        file_name="insured_identification_cleaned.csv",
        mime="text/csv"
    )

    st.caption(
        "Les colonnes NIR, nom et prénom sont exclues du fichier exporté."
    )

    st.markdown("---")

    st.subheader(
        "Télécharger le modèle entraîné"
    )

    model_bytes = io.BytesIO()

    joblib.dump(
        best_model,
        model_bytes
    )

    st.download_button(
        label="Télécharger le modèle .pkl",
        data=model_bytes.getvalue(),
        file_name="insured_identification_model.pkl",
        mime="application/octet-stream"
    )

    st.success(
        "Votre modèle est prêt à être téléchargé."
    )


# ============================================================
# 13. PIED DE PAGE
# ============================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Intelligent Insured Identification"
)

st.sidebar.caption(
    "Machine Learning — Logistic Regression"
)