
import cv2
import numpy as np
import joblib
import time

from collections import deque
from skimage.feature import hog

# Importation des fonctions de preprocessing
from preprocessing import (
    calibrate_background,
    segment_hand,
    extract_largest_contour,
    normalize_hand
)


# ==================================================
# 1. CHARGEMENT DU MODELE
# ==================================================

model = joblib.load("models/M4_hog_svm.pkl")

print("Modele M4 charge avec succes !")


commands = {
    "fist": "PAUSE",
    "one_finger": "SELECT",
    "two_fingers": "NEXT",
    "open_hand": "PLAY",
    "thumbs_up": "VALIDATE"
}


prediction_history = deque(maxlen=5)

confirmed_gesture = None
command_executed = False


# ==================================================
# 2. EXTRACTION DES CARACTERISTIQUES HOG
# ==================================================

def extract_hog_features(image):

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features.reshape(1, -1)


# ==================================================
# 3. OUVERTURE DE LA WEBCAM
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur : impossible d'ouvrir la webcam.")
    exit()

print("Webcam ouverte avec succes !")


# ==================================================
# 4. DEFINITION DE LA ROI
# ==================================================

roi_width = 300
roi_height = 300

background = None
threshold_value = 30

previous_time = time.perf_counter()


while True:

    ret, frame = cap.read()

    if not ret:
        print("Erreur lors de la lecture.")
        break

    height, width = frame.shape[:2]

    x1 = (width - roi_width) // 2
    y1 = (height - roi_height) // 2

    x2 = x1 + roi_width
    y2 = y1 + roi_height

    roi = frame[y1:y2, x1:x2]

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    message = (
        "Appuyer sur b pour calibrer"
        if background is None
        else "Background pret - Main dans ROI"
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

    # ==================================================
    # 5. CALIBRATION DE L'ARRIERE-PLAN
    # ==================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord('b'):

        background = calibrate_background(roi)

        prediction_history.clear()
        confirmed_gesture = None
        command_executed = False

        print("Arriere-plan enregistre avec succes !")

    cv2.imshow("Webcam avec ROI", frame)
    cv2.imshow("Region d'interet (ROI)", roi)

    # ==================================================
    # 6. PRETRAITEMENT ET SEGMENTATION
    # ==================================================

    if background is not None:

        difference, mask, closing_3 = segment_hand(
            roi,
            background,
            threshold_value
        )

        # ==================================================
        # 7. EXTRACTION DU PLUS GRAND CONTOUR
        # ==================================================

        contour_image = roi.copy()
        normalized_hand = None

        largest_contour, area = extract_largest_contour(
            closing_3,
            min_area=1000
        )

        hand_detected = largest_contour is not None

        if hand_detected:

            cv2.drawContours(
                contour_image,
                [largest_contour],
                -1,
                (0, 255, 0),
                2
            )

            x, y, w, h = cv2.boundingRect(largest_contour)

            cv2.rectangle(
                contour_image,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            # ==================================================
            # 8. EXTRACTION ET NORMALISATION DE LA SILHOUETTE
            # ==================================================

            normalized_hand = normalize_hand(
                closing_3,
                largest_contour
            )

            # ==================================================
            # 9. RECONNAISSANCE DU GESTE AVEC M4
            # ==================================================

            features = extract_hog_features(normalized_hand)

            prediction = model.predict(features)[0]

            prediction_history.append(prediction)

            # Confirmation apres 5 predictions
            if len(prediction_history) == 5:

                values, counts = np.unique(
                    list(prediction_history),
                    return_counts=True
                )

                best_index = np.argmax(counts)

                majority_gesture = values[best_index]
                majority_count = counts[best_index]

                if majority_count >= 3:

                    confirmed_gesture = majority_gesture

                    # Executer la commande une seule fois
                    if not command_executed:

                        command = commands[confirmed_gesture]

                        print(
                            "Geste confirme :",
                            confirmed_gesture,
                            "| Commande :",
                            command
                        )

                        command_executed = True

            cv2.imshow(
                "Silhouette normalisee 64x64",
                normalized_hand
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

        # ==================================================
        # 10. GESTION DE L'ABSENCE DE LA MAIN
        # ==================================================

        if not hand_detected:

            prediction_history.clear()

            confirmed_gesture = None
            command_executed = False

            cv2.putText(
                contour_image,
                "Aucune main detectee",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        # ==================================================
        # 11. AFFICHAGE DU GESTE ET DE LA COMMANDE
        # ==================================================

        if hand_detected:

            if confirmed_gesture is not None:

                command = commands[confirmed_gesture]

                cv2.putText(
                    frame,
                    f"Geste : {confirmed_gesture}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Commande : {command}",
                    (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "Reconnaissance en cours...",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

        else:

            cv2.putText(
                frame,
                "Aucune main",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # ==================================================
        # 12. CALCUL DU FPS
        # ==================================================

        current_time = time.perf_counter()

        fps = 1.0 / max(
            current_time - previous_time,
            1e-6
        )

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS : {fps:.1f}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # ==================================================
        # 13. AFFICHAGE DES RESULTATS
        # ==================================================

        cv2.imshow(
            "Contour de la main",
            contour_image
        )

        cv2.imshow(
            "Masque de segmentation",
            mask
        )

        cv2.imshow(
            "Difference",
            difference
        )

        cv2.imshow(
            "Webcam avec reconnaissance",
            frame
        )

    # ==================================================
    # 14. QUITTER
    # ==================================================

    if key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()

print("Webcam fermee.")
