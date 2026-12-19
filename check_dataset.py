
import os
import cv2

DATASET_DIR = "dataset"

participants = [
    "participant_01",
    "participant_02",
    "participant_03"
]

gestures = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

total = 0

print("\n===== VERIFICATION DU DATASET =====")

for participant in participants:

    participant_total = 0

    print(f"\n{participant} :")

    for gesture in gestures:

        folder = os.path.join(
            DATASET_DIR,
            participant,
            gesture
        )

        if not os.path.exists(folder):
            print(f"  {gesture}: DOSSIER MANQUANT")
            continue

        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith(".png")
        ]

        valid_images = 0

        for filename in images:

            path = os.path.join(folder, filename)
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if image is not None and image.shape == (64, 64):
                valid_images += 1

        print(
            f"  {gesture}: "
            f"{valid_images}/{len(images)} images valides"
        )

        participant_total += valid_images

    print("  Total :", participant_total)

    total += participant_total

print("\nTOTAL GENERAL :", total)

if total == 750:
    print("Dataset complet en nombre d'images !")
else:
    print("Attention : le nombre attendu est 750.")
