
import os
import cv2
import numpy as np
from skimage.feature import hog


DATASET_DIR = "dataset"
RESULTS_DIR = "results"

PARTICIPANTS = [
    "participant_01",
    "participant_02",
    "participant_03"
]

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]


def extract_raw_pixels(image):
    image = cv2.resize(image, (64, 64))
    image = image.astype(np.float32) / 255.0
    return image.flatten()


def extract_hog_features(image):
    image = cv2.resize(image, (64, 64))

    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )


def build_dataset():

    X_pixels = []
    X_hog = []
    y = []
    participant_ids = []

    for participant in PARTICIPANTS:

        print(f"\nTraitement de {participant}...")

        for gesture in GESTURES:

            folder = os.path.join(
                DATASET_DIR,
                participant,
                gesture
            )

            if not os.path.isdir(folder):
                raise FileNotFoundError(
                    f"Dossier introuvable : {folder}"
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

                if image.shape != (64, 64):
                    raise ValueError(
                        f"Dimensions incorrectes : {path}"
                    )

                raw = extract_raw_pixels(image)
                hog_features = extract_hog_features(image)

                X_pixels.append(raw)
                X_hog.append(hog_features)
                y.append(gesture)
                participant_ids.append(participant)

    X_pixels = np.array(X_pixels, dtype=np.float32)
    X_hog = np.array(X_hog, dtype=np.float32)
    y = np.array(y)
    participant_ids = np.array(participant_ids)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    np.savez_compressed(
        os.path.join(RESULTS_DIR, "features_dataset.npz"),
        X_pixels=X_pixels,
        X_hog=X_hog,
        y=y,
        participant_ids=participant_ids
    )

    print("\n===== DATASET FEATURES =====")
    print("X_pixels :", X_pixels.shape)
    print("X_hog :", X_hog.shape)
    print("y :", y.shape)
    print("participant_ids :", participant_ids.shape)

    print("\nDataset enregistré avec succès !")


if __name__ == "__main__":
    build_dataset()
