"""Predict whether one student is likely to pass the final exam."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATA = Path("data/raw/student-por.csv")
FORBIDDEN_INPUT_COLUMNS = {"G1", "G2", "G3", "Pass"}


def load_training_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load historical student records and separate features from target."""
    data = pd.read_csv(data_path, sep=";")
    if "G3" not in data.columns:
        raise ValueError(f"La colonne cible G3 est absente de {data_path}.")

    target = (data["G3"] >= 10).astype(int)
    features = data.drop(columns=["G1", "G2", "G3"], errors="ignore")
    features = features.drop(columns=["Pass"], errors="ignore")
    return features, target


def build_model(features: pd.DataFrame) -> Pipeline:
    """Build the selected Gradient Boosting pipeline."""
    numeric_features = features.select_dtypes(
        include=["number"]
    ).columns.tolist()
    categorical_features = features.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=2,
                    random_state=42,
                ),
            ),
        ]
    )


def load_student_profile(
    input_path: Path,
    expected_features: list[str],
) -> pd.DataFrame:
    """Load and validate a CSV containing exactly one student's profile."""
    profile = pd.read_csv(input_path)

    if len(profile) != 1:
        raise ValueError(
            "Le fichier d'entrée doit contenir exactement une ligne "
            f"(une ligne détectée : {len(profile)})."
        )

    forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(profile.columns)
    if forbidden:
        raise ValueError(
            "Ne fournissez pas les notes ou la cible "
            f"({', '.join(sorted(forbidden))}) : elles ne sont pas utilisées "
            "pour prédire la réussite."
        )

    missing_columns = sorted(set(expected_features) - set(profile.columns))
    unexpected_columns = sorted(set(profile.columns) - set(expected_features))
    if missing_columns or unexpected_columns:
        details = []
        if missing_columns:
            details.append(f"colonnes manquantes : {', '.join(missing_columns)}")
        if unexpected_columns:
            details.append(
                f"colonnes inattendues : {', '.join(unexpected_columns)}"
            )
        raise ValueError(
            "Le CSV doit contenir les mêmes variables que le modèle "
            f"({'; '.join(details)})."
        )

    profile = profile[expected_features]
    missing_values = profile.columns[profile.isna().any()].tolist()
    if missing_values:
        raise ValueError(
            "Certaines valeurs sont vides : " + ", ".join(missing_values)
        )

    return profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimer si un élève est susceptible de réussir "
            "l'examen final (G3 >= 10)."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV contenant une seule ligne et les 30 variables explicatives.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Dataset d'entraînement (par défaut : {DEFAULT_DATA}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features, target = load_training_data(args.data)

    if not args.input.exists():
        if not args.input.parent.is_dir():
            raise SystemExit(
                f"Le dossier {args.input.parent} n'existe pas. "
                "Créez-le ou choisissez un chemin valide."
            )
        pd.DataFrame(columns=features.columns).to_csv(
            args.input,
            index=False,
        )
        raise SystemExit(
            f"Le fichier {args.input} n'existait pas. Un modèle CSV vide "
            "a été créé avec les colonnes attendues. Remplissez une seule "
            "ligne avec les informations de l'élève, puis relancez la commande."
        )

    profile = load_student_profile(args.input, features.columns.tolist())

    model = build_model(features)
    model.fit(features, target)

    prediction = int(model.predict(profile)[0])
    pass_probability = float(model.predict_proba(profile)[0, 1])
    result = "RÉUSSITE" if prediction == 1 else "ÉCHEC"

    print(f"Résultat estimé : {result}")
    print(
        "Probabilité estimée de réussite : "
        f"{pass_probability:.1%}"
    )
    print(
        "\nCette estimation est indicative et ne remplace pas "
        "la note réelle ni l'avis de l'équipe pédagogique."
    )


if __name__ == "__main__":
    main()
