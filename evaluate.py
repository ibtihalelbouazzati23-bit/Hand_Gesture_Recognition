
import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# Chargement du dataset
data = np.load("results/features_dataset.npz")

X_pixels = data["X_pixels"]
X_hog = data["X_hog"]
y = data["y"]
participant_ids = data["participant_ids"]


# Données de test : Participant 03 uniquement
test_mask = participant_ids == "participant_03"

X_pixels_test = X_pixels[test_mask]
X_hog_test = X_hog[test_mask]
y_test = y[test_mask]


# Liste des modèles à évaluer
models = {
    "M1 - Raw Pixels + k-NN": {
        "path": "models/M1_raw_knn.pkl",
        "features": X_pixels_test
    },

    "M2 - Raw Pixels + SVM": {
        "path": "models/M2_raw_svm.pkl",
        "features": X_pixels_test
    },

    "M3 - HOG + k-NN": {
        "path": "models/M3_hog_knn.pkl",
        "features": X_hog_test
    },

    "M4 - HOG + SVM": {
        "path": "models/M4_hog_svm.pkl",
        "features": X_hog_test
    }
}


# Création du dossier results
os.makedirs("results", exist_ok=True)

results = []


print("===== EVALUATION DES MODELES =====")
print("Nombre d'images de test :", len(y_test))


for name, info in models.items():

    model = joblib.load(info["path"])
    X_test = info["features"]

    # Mesure du temps de prédiction
    start_time = time.perf_counter()

    y_pred = model.predict(X_test)

    end_time = time.perf_counter()

    inference_time = (
        (end_time - start_time) / len(y_test)
    ) * 1000

    # Calcul des métriques
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, average="macro", zero_division=0
    )

    results.append([
        name, accuracy, precision, recall, f1, inference_time
    ])

    print("\n", name)
    print("Accuracy :", round(accuracy, 4))
    print("Precision macro :", round(precision, 4))
    print("Recall macro :", round(recall, 4))
    print("F1-score macro :", round(f1, 4))
    print(
        "Temps moyen de prédiction par image (ms) :",
        round(inference_time, 4)
    )

    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[
            "fist",
            "one_finger",
            "two_fingers",
            "open_hand",
            "thumbs_up"
        ]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "fist",
            "one_finger",
            "two_fingers",
            "open_hand",
            "thumbs_up"
        ]
    )

    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title(name)
    plt.tight_layout()

    filename = name.split(" - ")[0] + "_confusion_matrix.png"

    plt.savefig(
        os.path.join("results", filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# Tableau comparatif
print("\n===== TABLEAU COMPARATIF =====")
print(
    f"{'Modèle':<25} {'Accuracy':<12} "
    f"{'Precision':<12} {'Recall':<12} "
    f"{'F1-score':<12} {'Temps(ms)':<12}"
)

for result in results:

    print(
        f"{result[0]:<25} "
        f"{result[1]:<12.4f} "
        f"{result[2]:<12.4f} "
        f"{result[3]:<12.4f} "
        f"{result[4]:<12.4f} "
        f"{result[5]:<12.4f}"
    )


print("\nMatrices de confusion enregistrées dans results/")
