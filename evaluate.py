
import os
import time
import joblib
import cv2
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

from features import (
    extract_raw_pixels,
    extract_hog_features,
    GESTURES
)


DATASET_DIR = "dataset"
RESULTS_DIR = "results"

PARTICIPANT_TEST = "participant_03"


# Chargement des données pour les métriques
data = np.load("results/features_dataset.npz")

y = data["y"]
participant_ids = data["participant_ids"]

test_mask = participant_ids == PARTICIPANT_TEST
y_test = y[test_mask]


# Chargement des images originales du participant 03
test_images = []
test_labels = []

for gesture in GESTURES:

    folder = os.path.join(
        DATASET_DIR,
        PARTICIPANT_TEST,
        gesture
    )

    images = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(".png")
    ])

    for filename in images:

        path = os.path.join(folder, filename)

        image = cv2.imread(
            path,
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            print("Image illisible :", path)
            continue

        test_images.append(image)
        test_labels.append(gesture)


if len(test_images) != len(y_test):
    raise ValueError(
        "Le nombre d'images ne correspond pas au dataset features."
    )


# Liste des modèles
models = {
    "M1 - Raw Pixels + k-NN": {
        "path": "models/M1_raw_knn.pkl",
        "extractor": extract_raw_pixels
    },

    "M2 - Raw Pixels + SVM": {
        "path": "models/M2_raw_svm.pkl",
        "extractor": extract_raw_pixels
    },

    "M3 - HOG + k-NN": {
        "path": "models/M3_hog_knn.pkl",
        "extractor": extract_hog_features
    },

    "M4 - HOG + SVM": {
        "path": "models/M4_hog_svm.pkl",
        "extractor": extract_hog_features
    }
}


os.makedirs(RESULTS_DIR, exist_ok=True)

results = []

labels_order = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


print("===== EVALUATION DES MODELES =====")
print("Nombre d'images de test :", len(test_images))


for name, info in models.items():

    model = joblib.load(info["path"])
    extractor = info["extractor"]

    y_pred = []
    total_time = 0

    for image in test_images:

        # Mesure : extraction des caractéristiques + prédiction
        start_time = time.perf_counter()

        features = extractor(image)
        prediction = model.predict(
            features.reshape(1, -1)
        )[0]

        end_time = time.perf_counter()

        total_time += end_time - start_time
        y_pred.append(prediction)

    y_pred = np.array(y_pred)

    inference_time = (
        total_time / len(test_images)
    ) * 1000


    # Calcul des métriques
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )


    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        inference_time
    ])


    print("\n", name)
    print("Accuracy :", round(accuracy, 4))
    print("Precision macro :", round(precision, 4))
    print("Recall macro :", round(recall, 4))
    print("F1-score macro :", round(f1, 4))

    print(
        "Temps moyen d'inférence par image (ms) :",
        round(inference_time, 4)
    )


    # Matrice de confusion
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels_order
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels_order
    )

    display.plot(cmap="Blues", xticks_rotation=45)
    plt.title(name)
    plt.tight_layout()

    filename = name.split(" - ")[0] + "_confusion_matrix.png"

    plt.savefig(
        os.path.join(RESULTS_DIR, filename),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# Tableau comparatif
print("\n===== TABLEAU COMPARATIF =====")

print(
    f"{'Modele':<25} {'Accuracy':<12} "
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


print("\nMatrices de confusion enregistrees dans results/")
