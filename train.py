
import os
import numpy as np
import joblib

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Chargement du dataset
data = np.load("results/features_dataset.npz")

X_pixels = data["X_pixels"]
X_hog = data["X_hog"]
y = data["y"]
participant_ids = data["participant_ids"]


# Séparation des données
train_mask = (
    (participant_ids == "participant_01") |
    (participant_ids == "participant_02")
)

test_mask = participant_ids == "participant_03"

X_pixels_train = X_pixels[train_mask]
X_hog_train = X_hog[train_mask]
y_train = y[train_mask]

X_pixels_test = X_pixels[test_mask]
X_hog_test = X_hog[test_mask]
y_test = y[test_mask]


print("===== SEPARATION DES DONNEES =====")
print("Images entrainement :", len(y_train))
print("Images test :", len(y_test))


# Création du dossier models
os.makedirs("models", exist_ok=True)


# Modèle 1 : Raw Pixels + k-NN
model1 = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

model1.fit(X_pixels_train, y_train)

joblib.dump(model1, "models/M1_raw_knn.pkl")


# Modèle 2 : Raw Pixels + SVM
model2 = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=10, gamma="scale")
)

model2.fit(X_pixels_train, y_train)

joblib.dump(model2, "models/M2_raw_svm.pkl")


# Modèle 3 : HOG + k-NN
model3 = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

model3.fit(X_hog_train, y_train)

joblib.dump(model3, "models/M3_hog_knn.pkl")


# Modèle 4 : HOG + SVM
model4 = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=10, gamma="scale")
)

model4.fit(X_hog_train, y_train)

joblib.dump(model4, "models/M4_hog_svm.pkl")


print("\n===== ENTRAINEMENT TERMINE =====")
print("Les 4 modèles ont été entrainés et sauvegardés.")
