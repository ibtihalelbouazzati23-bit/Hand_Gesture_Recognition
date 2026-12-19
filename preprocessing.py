
import cv2
import numpy as np


def calibrate_background(roi):
    """
    Calibrer l'arriere-plan a partir de la ROI.
    """

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    background = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    return background


def segment_hand(roi, background, threshold_value=30):
    """
    Pretraitement, difference absolue,
    seuillage et operations morphologiques.
    """

    gray = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    difference = cv2.absdiff(
        blurred,
        background
    )

    _, mask = cv2.threshold(
        difference,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    opening = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel
    )

    return difference, mask, closing


def extract_largest_contour(binary_image, min_area=1000):
    """
    Extraire le plus grand contour correspondant a la main.
    """

    contours, _ = cv2.findContours(
        binary_image.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None, 0

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(largest_contour)

    if area <= min_area:
        return None, area

    return largest_contour, area


def normalize_hand(binary_image, contour):
    """
    Extraire la silhouette et la normaliser en 64x64.
    """

    x, y, w, h = cv2.boundingRect(contour)

    hand_mask = np.zeros_like(binary_image)

    cv2.drawContours(
        hand_mask,
        [contour],
        -1,
        255,
        cv2.FILLED
    )

    hand_crop = hand_mask[
        y:y+h,
        x:x+w
    ]

    target_size = 64
    max_dimension = 56

    scale = max_dimension / max(h, w)

    new_width = max(
        1,
        int(w * scale)
    )

    new_height = max(
        1,
        int(h * scale)
    )

    resized_hand = cv2.resize(
        hand_crop,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST
    )

    normalized_hand = np.zeros(
        (target_size, target_size),
        dtype=np.uint8
    )

    start_x = (target_size - new_width) // 2
    start_y = (target_size - new_height) // 2

    normalized_hand[
        start_y:start_y + new_height,
        start_x:start_x + new_width
    ] = resized_hand

    return normalized_hand
if __name__ == "__main__":

    print("Module preprocessing charge avec succes !")

    print("Fonctions disponibles :")
    print("- calibrate_background()")
    print("- segment_hand()")
    print("- extract_largest_contour()")
    print("- normalize_hand()")