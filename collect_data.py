
import cv2
import os
from datetime import datetime

from preprocessing import (
    calibrate_background,
    segment_hand,
    extract_largest_contour,
    normalize_hand
)


# ==================================================
# 1. PARAMETRES
# ==================================================

DATASET_DIR = "dataset"

GESTURES = [
    "fist",
    "one_finger",
    "two_fingers",
    "open_hand",
    "thumbs_up"
]

ROI_WIDTH = 300
ROI_HEIGHT = 300

THRESHOLD_VALUE = 30
TARGET_IMAGES = 50

background = None
saved_count = 0


# ==================================================
# 2. CHOIX DU PARTICIPANT
# ==================================================

print("\n===== COLLECTE DU DATASET =====")

participant = input(
    "Entrer le participant (01, 02 ou 03) : "
).strip()

if participant not in ["01", "02", "03"]:
    print("Participant invalide !")
    exit()


# ==================================================
# 3. CHOIX DU GESTE
# ==================================================

print("\nGestes disponibles :")

for i, gesture in enumerate(GESTURES, start=1):
    print(f"{i}. {gesture}")

choice = input("\nChoisir le geste (1-5) : ").strip()

if choice not in ["1", "2", "3", "4", "5"]:
    print("Geste invalide !")
    exit()

gesture = GESTURES[int(choice) - 1]


# ==================================================
# 4. CREATION DU DOSSIER
# ==================================================

save_dir = os.path.join(
    DATASET_DIR,
    f"participant_{participant}",
    gesture
)

os.makedirs(save_dir, exist_ok=True)

existing_images = [
    f for f in os.listdir(save_dir)
    if f.lower().endswith(".png")
]

saved_count = len(existing_images)

print("\nParticipant :", participant)
print("Geste :", gesture)
print("Images deja presentes :", saved_count)

if saved_count >= TARGET_IMAGES:
    print("Objectif de 50 images deja atteint.")
    exit()


# ==================================================
# 5. OUVERTURE DE LA WEBCAM
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam.")
    exit()

print("\nWebcam ouverte avec succes !")
print("b : calibrer le background")
print("s : sauvegarder une image")
print("q : quitter")


# ==================================================
# 6. BOUCLE PRINCIPALE
# ==================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Erreur lors de la lecture.")
        break

    height, width = frame.shape[:2]

    x1 = (width - ROI_WIDTH) // 2
    y1 = (height - ROI_HEIGHT) // 2

    x2 = x1 + ROI_WIDTH
    y2 = y1 + ROI_HEIGHT

    roi = frame[y1:y2, x1:x2]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    message = (
        "Press B to calibrate"
        if background is None
        else f"{gesture} | Images: {saved_count}/{TARGET_IMAGES}"
    )

    cv2.putText(
        frame,
        message,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    cv2.imshow("Collecte - Webcam", frame)
    cv2.imshow("ROI", roi)

    key = cv2.waitKey(1) & 0xFF


    # ==================================================
    # 7. CALIBRATION
    # ==================================================

    if key == ord('b'):

        background = calibrate_background(roi)

        print("Background calibre !")


    # ==================================================
    # 8. SEGMENTATION ET NORMALISATION
    # ==================================================

    normalized_hand = None

    if background is not None:

        difference, mask, closing_3 = segment_hand(
            roi,
            background,
            THRESHOLD_VALUE
        )

        cv2.imshow("Difference", difference)
        cv2.imshow("Masque segmente", mask)
        cv2.imshow("Closing 3x3", closing_3)

        largest_contour, area = extract_largest_contour(
            closing_3,
            min_area=1000
        )

        contour_image = roi.copy()

        if largest_contour is not None:

            x, y, w, h = cv2.boundingRect(
                largest_contour
            )

            cv2.drawContours(
                contour_image,
                [largest_contour],
                -1,
                (0, 255, 0),
                2
            )

            cv2.rectangle(
                contour_image,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            normalized_hand = normalize_hand(
                closing_3,
                largest_contour
            )

            cv2.putText(
                contour_image,
                f"Area: {int(area)}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                contour_image,
                "Main detectee",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Silhouette normalisee 64x64",
                normalized_hand
            )

        else:

            cv2.putText(
                contour_image,
                "Aucune main detectee",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        cv2.imshow(
            "Contour de la main",
            contour_image
        )


        # ==================================================
        # 9. SAUVEGARDE DE L'IMAGE
        # ==================================================

        if key == ord('s'):

            if normalized_hand is not None:

                filename = (
                    f"{gesture}_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
                )

                filepath = os.path.join(
                    save_dir,
                    filename
                )

                success = cv2.imwrite(
                    filepath,
                    normalized_hand
                )

                if success:

                    saved_count += 1

                    print(
                        f"Image sauvegardee : "
                        f"{saved_count}/{TARGET_IMAGES}"
                    )

                else:

                    print("Erreur lors de la sauvegarde.")

            else:

                print(
                    "Impossible de sauvegarder : "
                    "aucune main correctement detectee."
                )


        if saved_count >= TARGET_IMAGES:

            print("\nObjectif de 50 images atteint !")
            break


    # ==================================================
    # 10. QUITTER
    # ==================================================

    if key == ord('q'):
        break


# ==================================================
# 11. FERMETURE
# ==================================================

cap.release()
cv2.destroyAllWindows()

print("\nCollecte terminee.")
print("Images sauvegardees :", saved_count)
