# Hand Gesture Recognition

## 1. Présentation du projet

Ce projet consiste à développer un système de reconnaissance des gestes de la main en temps réel à l'aide d'une webcam et des techniques classiques de vision artificielle et de Machine Learning.

Le système reconnaît cinq gestes et associe chaque geste à une commande. Il permet également de détecter l'absence de la main dans la région d'intérêt (ROI).

## 2. Gestes reconnus

| Geste | Commande |
|---|---|
| fist | PAUSE |
| one_finger | SELECT |
| two_fingers | NEXT |
| open_hand | PLAY |
| thumbs_up | VALIDATE |

Le système détecte également l'absence de la main dans la région d'intérêt (ROI).

## 3. Technologies utilisées

- Python
- OpenCV
- NumPy
- Scikit-image
- Scikit-learn
- Matplotlib
- Joblib

## 4. Méthodologie

Le système suit les étapes suivantes :

1. Acquisition vidéo à partir de la webcam.
2. Définition de la région d'intérêt (ROI).
3. Calibration de l'arrière-plan.
4. Prétraitement et segmentation par seuillage.
5. Opérations morphologiques (Opening et Closing).
6. Extraction du plus grand contour.
7. Extraction et normalisation de la silhouette en 64 × 64 pixels.
8. Extraction des caractéristiques Raw Pixels et HOG.
9. Classification à l'aide des algorithmes k-NN et SVM.
10. Reconnaissance et stabilisation des gestes en temps réel.
11. Association de chaque geste à une commande.

## 5. Dataset

Le dataset contient 750 images réparties entre trois participants.

- 3 participants.
- 5 classes de gestes.
- 50 images par geste et par participant.
- 750 images au total.

Le participant 01 et le participant 02 sont utilisés pour l'entraînement.

Le participant 03 est réservé au test afin d'évaluer la capacité de généralisation du système sur un participant non utilisé pendant l'entraînement.

## 6. Modèles évalués

Quatre configurations ont été comparées :

- M1 : Raw Pixels + k-NN
- M2 : Raw Pixels + SVM
- M3 : HOG + k-NN
- M4 : HOG + SVM

### Résultats comparatifs

| Modèle | Accuracy |
|---|---:|
| M1 – Raw Pixels + k-NN | 58,40 % |
| M2 – Raw Pixels + SVM | 69,60 % |
| M3 – HOG + k-NN | 65,20 % |
| M4 – HOG + SVM | **74,40 %** |

Le modèle M4 (HOG + SVM) a obtenu les meilleurs résultats avec une accuracy de 74,40 % sur les données de test.

Il a donc été sélectionné pour la reconnaissance des gestes en temps réel.

## 7. Organisation du projet

Le projet est organisé en plusieurs fichiers et dossiers :

```text
Hand_Gesture_Recognition/
│
├── preprocessing.py
├── collect_data.py
├── features.py
├── train.py
├── evaluate.py
├── app.py
├── check_dataset.py
│
├── dataset/
├── models/
├── results/
├── screenshots/
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Description des fichiers

- `preprocessing.py` : contient les fonctions de calibration, segmentation, extraction du contour et normalisation.
- `collect_data.py` : permet de collecter les images du dataset.
- `features.py` : extrait les caractéristiques Raw Pixels et HOG.
- `train.py` : entraîne les quatre modèles de classification.
- `evaluate.py` : évalue et compare les performances des modèles.
- `app.py` : exécute la reconnaissance des gestes en temps réel.
- `check_dataset.py` : vérifie l'organisation et le nombre d'images du dataset.
- `dataset/` : contient les images collectées.
- `models/` : contient les modèles entraînés sauvegardés.
- `results/` : contient les résultats de l'évaluation et les données de caractéristiques.
- `screenshots/` : contient les captures d'écran illustrant les gestes reconnus et l'absence de main.

**Remarque :** Les dossiers `dataset/` et `models/` ne sont pas inclus dans le dépôt GitHub.

## 8. Prérequis

Pour exécuter l'application de reconnaissance en temps réel, il faut disposer de :

- Python installé.
- Une webcam fonctionnelle.
- Les dépendances du projet installées à partir de `requirements.txt`.
- Le modèle M4 sauvegardé dans `models/M4_hog_svm.pkl`.

Pour reconstruire le projet depuis le début, il faut également constituer le dataset à l'aide de `collect_data.py`, puis extraire les caractéristiques et entraîner les modèles.

## 9. Installation

### Création d'un environnement virtuel

```bash
python -m venv .venv
```

### Activation sous Windows

```bash
.venv\Scripts\activate
```

### Installation des dépendances

```bash
pip install -r requirements.txt
```

## 10. Exécution du projet

### 10.1. Vérification du dataset

```bash
python check_dataset.py
```

Cette commande permet de vérifier l'organisation du dataset et le nombre d'images disponibles pour chaque geste et chaque participant.

### 10.2. Collecte des images

```bash
python collect_data.py
```

Ce script permet de collecter les silhouettes normalisées des cinq gestes pour les différents participants.

### 10.3. Extraction des caractéristiques

```bash
python features.py
```

Cette étape permet de construire les matrices de caractéristiques Raw Pixels et HOG à partir du dataset.

### 10.4. Entraînement des modèles

```bash
python train.py
```

Cette étape entraîne les quatre configurations de classification et sauvegarde les modèles dans le dossier `models/`.

### 10.5. Évaluation des modèles

```bash
python evaluate.py
```

Cette étape permet de comparer les performances des modèles sur le participant réservé au test.

### 10.6. Lancement de la reconnaissance en temps réel

```bash
python app.py
```

Cette commande lance l'application de reconnaissance des gestes à partir de la webcam en utilisant le modèle M4.

## 11. Utilisation de l'application

- Appuyer sur `b` pour calibrer l'arrière-plan lorsque la ROI est vide.
- Placer la main dans la ROI.
- Maintenir un geste pour permettre sa confirmation.
- Le système utilise les cinq dernières prédictions et confirme le geste lorsque la classe majoritaire apparaît au moins trois fois.
- Retirer la main de la ROI pour réinitialiser la reconnaissance et permettre le déclenchement d'une nouvelle commande.
- Appuyer sur `q` pour quitter l'application.

## 12. Résultats

Le modèle HOG + SVM a obtenu une accuracy de 74,40 % sur le participant réservé au test.

L'application fonctionne en temps réel et reconnaît les cinq gestes définis.

Elle affiche notamment :

- Le flux vidéo de la webcam.
- La région d'intérêt (ROI).
- Le masque de segmentation.
- Le contour de la main.
- La silhouette normalisée.
- Le geste reconnu et la commande associée.
- Le nombre d'images par seconde (FPS).

En l'absence de main, le système affiche « Aucune main » sans effectuer de prédiction par le classificateur.

Les captures d'écran des cinq gestes et de l'absence de main sont disponibles dans le dossier `screenshots/`.

## 13. Limites

Les performances du système peuvent varier selon plusieurs facteurs :

- Les conditions d'éclairage.
- Le contraste entre la main et l'arrière-plan.
- La position et l'orientation de la main.
- La distance entre la main et la webcam.
- La qualité de la segmentation.
- Les variations de gestes entre différents utilisateurs.

Une nouvelle calibration de l'arrière-plan peut être nécessaire lorsque les conditions de l'environnement changent.

## 14. Accès au dataset et aux modèles

Le dataset et les modèles entraînés ne sont pas inclus dans ce dépôt GitHub.

Le dataset peut être constitué à nouveau à l'aide du script `collect_data.py`.

Les modèles peuvent être générés après la création du dataset, en exécutant les scripts `features.py` et `train.py`.

Les fichiers générés sont sauvegardés dans les dossiers `dataset/` et `models/`, qui sont exclus du suivi Git à l'aide du fichier `.gitignore`.

## 15. Conclusion

Ce projet met en œuvre une chaîne complète de vision artificielle pour la reconnaissance des gestes de la main en temps réel, depuis l'acquisition vidéo jusqu'à la classification et l'association des gestes aux commandes.

La comparaison des quatre configurations a permis de sélectionner le modèle HOG + SVM, qui a obtenu les meilleures performances sur les données de test.