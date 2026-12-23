# Prédiction de la réussite scolaire des étudiants

Projet académique de classification supervisée : à partir d'informations scolaires, familiales et personnelles, le modèle estime si un étudiant est susceptible de réussir son examen final de portugais.

> **Définition de la cible :** réussite si `G3 >= 10`, échec si `G3 < 10`.
> La prédiction est une estimation pédagogique et ne constitue pas une décision officielle.

## Fonctionnalités

- Exploration et analyse du jeu de données dans le notebook Jupyter.
- Comparaison de la régression logistique, de l'arbre de décision et de méthodes ensemblistes.
- Script autonome pour estimer le résultat d'un seul étudiant à partir de son profil.
- Prétraitement des variables numériques et catégorielles dans un pipeline scikit-learn.
- Exclusion des notes `G1`, `G2` et `G3` des variables fournies au modèle afin d'éviter une fuite de données.

## Jeu de données

Le projet utilise le fichier `data/raw/student-por.csv`, relatif aux étudiants suivant des cours de portugais.

- 649 étudiants et 33 variables dans le fichier original.
- Aucune valeur manquante ni ligne dupliquée détectée lors de l'analyse.
- La cible binaire est dérivée de la note finale `G3`.
- Les notes intermédiaires `G1` et `G2` sont volontairement exclues des variables explicatives.

Les variables disponibles couvrent notamment l'âge, l'école, le temps d'étude, les absences, le soutien scolaire et l'environnement familial.

## Structure du dépôt

```text
Student-Performance-Classification/
├── 01_Data_Exploration.ipynb       # Exploration, modèles et comparaison
├── predict_student.py              # Prédiction pour un élève
├── rapport_projet.tex		    # Rapport académique
├── presentation/
│   └── présentation_réussite_scolaire.pptx   
│   └── présentation_réussite_scolaire.pdf
├── assets/
│   └── faculte-logo.png            # Logo sur la page de garde du rapport
├── data/
│   ├── raw/
│   │   └── student-por.csv         # Données historiques
│   └── student_profile_template.csv # Modèle de fichier à remplir
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 ou plus récent est recommandé.

```bash
python -m venv .venv
```

Activation de l'environnement :

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Installation des dépendances :

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Prédire la réussite d'un étudiant

1. Lancez la commande ci-dessous depuis la racine du dépôt. Si le fichier n'existe pas, le script le crée avec les colonnes attendues.

```bash
python predict_student.py --input data/student_to_predict.csv
```

2. Remplissez **une seule ligne** du fichier créé avec les informations de l'étudiant. Conservez exactement les noms des colonnes du modèle et n'ajoutez pas de notes (`G1`, `G2`, `G3`) ni de cible (`Pass`).
3. Relancez la même commande. Le programme entraîne le modèle Gradient Boosting sur les données historiques du projet, puis affiche une estimation :

```text
Résultat estimé : RÉUSSITE
Probabilité estimée de réussite : ...
```

Le résultat est calculé à partir de la règle `G3 >= 10`. La probabilité est une estimation du modèle, pas une garantie. Les champs renseignés doivent respecter les modalités du dataset (par exemple `sex` : `F` ou `M`; variables oui/non : `yes` ou `no`).

Le script utilise les paramètres retenus lors de la validation croisée du notebook (`n_estimators=100`, `learning_rate=0.1`, `max_depth=2`). Sur le jeu de test du projet, cette configuration a obtenu un F1 macro de 0,587. Ce score est modeste et la détection des élèves en échec reste difficile; toute prédiction individuelle doit donc être interprétée avec prudence.

Le chemin du jeu de données d'entraînement peut être précisé si nécessaire :

```bash
python predict_student.py --input data/student_to_predict.csv --data data/raw/student-por.csv
```

## Ouvrir le notebook

```bash
jupyter notebook 01_Data_Exploration.ipynb
```

Le notebook documente les contrôles de qualité, la séparation des données, les modèles évalués, leur optimisation, les matrices de confusion et l'étude de l'importance des variables.

## Compiler le rapport

Le rapport présente l'objectif, la démarche expérimentale, les résultats et les limites du projet. Compilez-le depuis la racine du dépôt avec une distribution LaTeX installée :

```bash
pdflatex rapport_projet.tex
```

Le logo est chargé depuis `assets/faculte-logo.png`; conservez ce fichier à cet emplacement pour compiler le rapport.


## Présentation du projet

La présentation finale résume la problématique, le jeu de données, la méthodologie, les algorithmes étudiés, les résultats expérimentaux et les conclusions du projet.

[Consulter la présentation (PDF)](presentation/présentation_réussite_scolaire.pdf)

[Télécharger la présentation (PowerPoint)](presentation/présentation_réussite_scolaire.pptx)

## Méthodologie et limites

## Méthodologie et limites

- La tâche est une classification binaire; les performances sont analysées avec des métriques adaptées, notamment le F1 macro et le rappel de la classe échec.
- Les données sont déséquilibrées : la classe réussite est plus représentée que la classe échec. Une bonne accuracy ne garantit donc pas que le modèle détecte correctement les élèves en difficulté.
- Le dataset est de taille limitée et porte sur un contexte scolaire précis. Les prédictions ne sont pas nécessairement généralisables à d'autres établissements ou populations.
- Les importances de variables indiquent des associations prédictives, pas des relations de cause à effet.

## Dépendances principales

Pandas, NumPy, scikit-learn, Matplotlib, Seaborn et Jupyter. XGBoost est facultatif et n'est utilisé que s'il est installé dans l'environnement.

## Cadre du projet

Ce projet est réalisé par **MEZAROU Assia et MOUFID Nouhaila**, étudiants du **Master ISI, Semestre 1 (S1)**. Il est encadré par **Pr. KALLOUBI Fahd**.

L’objectif est d’appliquer les méthodes d’apprentissage automatique étudiées au cours du semestre pour analyser et classifier les résultats scolaires des élèves.
