import time

import cv2
import numpy as np

SCREEN_W = 1280
SCREEN_H = 800


def get_frame(cam):
    ret, frame = cam.read()

    frame = cv2.resize(frame, (SCREEN_W, SCREEN_H))

    if not ret:
        cam.release()
        cv2.destroyAllWindows()
        raise ValueError("Impossible de lire la frame")

    return ret, frame


def get_mask_HSV(frame, background):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))

    # Convertir en HSV avant le diff
    frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bg_hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV)

    # Séparer les canaux
    h_f, s_f, v_f = cv2.split(frame_hsv)
    h_b, s_b, v_b = cv2.split(bg_hsv)

    # Diff uniquement sur Hue et Saturation → insensible aux ombres (V)
    diff_h = cv2.absdiff(h_f, h_b)
    diff_s = cv2.absdiff(s_f, s_b)
    diff_v = cv2.absdiff(v_f, v_b)

    # Combiner H et S
    diff_hs = cv2.addWeighted(diff_h, 0.5, diff_s, 0.5, 0)

    diff_hsv = cv2.addWeighted(diff_hs, 0.7, diff_v, 0.3, 0)

    _, thresh = cv2.threshold(diff_hsv, 10, 255, cv2.THRESH_BINARY)

    open_thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    close_thresh = cv2.morphologyEx(open_thresh, cv2.MORPH_CLOSE, kernel)
    blur = cv2.GaussianBlur(close_thresh, (51, 51), 0)
    _, final = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)

    final_inv = cv2.bitwise_not(final)
    return final, final_inv


def _make_debug_view(original, result, debug_1, debug_2):
    """Grille 2x2 : original | résultat | masque | back-projection."""
    mask_bgr = cv2.cvtColor(debug_1, cv2.COLOR_GRAY2BGR)

    orig_annot = original.copy()

    scale = 0.5
    h_, w_ = original.shape[:2]
    nh, nw = int(h_ * scale), int(w_ * scale)
    imgs = [cv2.resize(i, (nw, nh)) for i in [orig_annot, result, mask_bgr, debug_2]]

    top = np.hstack([imgs[0], imgs[1]])
    bottom = np.hstack([imgs[2], imgs[3]])
    return np.vstack([top, bottom])


def create_volume_anglobant(frame, mask):

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    selected_contours = []
    for contour in contours:
        # Ignorer les trop petits contours (bruit)
        if cv2.contourArea(contour) > 5000:
            selected_contours.append(contour)

    debug_contour_frame = frame.copy()

    combined_mask_foreground = np.zeros_like(mask, dtype=np.uint8)
    for contour in selected_contours:
        x, y, w, h = cv2.boundingRect(contour)
        hull = cv2.convexHull(contour)
        mask_foreground = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(mask_foreground, [hull], -1, 255, -1)

        combined_mask_foreground = cv2.add(combined_mask_foreground, mask_foreground)

        cv2.drawContours(debug_contour_frame, [hull], -1, (0, 255, 0), 2)

    return combined_mask_foreground, debug_contour_frame


def background_calibration(cam, nb_frame):
    print("Starting calibration")
    buffer = []
    for _ in range(nb_frame):
        ret, frame = get_frame(cam)
        buffer.append(frame)
    median_frame = np.median(buffer, axis=0).astype(np.uint8)
    print("Finish calibration")
    return median_frame


def run(cam):
    learning = False
    bg_reff = None
    last_update_time = 0
    COOLDOWN_SECONDS = 0.01  # Délai minimal entre 2 recalibrations (en secondes)
    BACKGROUND_UPDATE_THRESHOLD = 0.2  # Seuil de différence (0.3 = 30%)
    UPDATE_RATE = 0.05  # Taux de mise à jour (5% par frame)
    AUTO_UPDATE = True

    bg_reff = background_calibration(cam, 30)
    while True:
        ret, frame = get_frame(cam)

        if learning:
            bg_reff = cv2.addWeighted(
                bg_reff, 1 - UPDATE_RATE, frame, UPDATE_RATE, 0
            ).astype(np.uint8)
            learning = False

        frame_blur = cv2.GaussianBlur(frame, (51, 51), 0)

        tresh_blur_diff, tresh_blur_diff_inv = get_mask_HSV(frame, bg_reff)

        current_time = time.time()
        if (
            current_time - last_update_time > COOLDOWN_SECONDS and AUTO_UPDATE
        ):  # Vérifie le cooldown
            # Calcule le ratio de pixels différents
            diff_ratio = cv2.countNonZero(tresh_blur_diff) / (
                frame.shape[0] * frame.shape[1]
            )
            if diff_ratio > BACKGROUND_UPDATE_THRESHOLD:
                print(
                    f"Arrière-plan trop différent ({diff_ratio:.2%} > {BACKGROUND_UPDATE_THRESHOLD:.2%}). Recalibration..."
                )
                learning = True
                last_update_time = current_time  # Réinitialise le cooldown

        background = cv2.bitwise_and(frame_blur, frame_blur, mask=tresh_blur_diff_inv)
        foreground = cv2.bitwise_and(frame, frame, mask=tresh_blur_diff)

        result_frame = cv2.add(foreground, background)

        combined_mask_foreground, debug_contour_frame = create_volume_anglobant(
            frame, tresh_blur_diff
        )

        mask_background = cv2.bitwise_not(combined_mask_foreground)

        background_with_hull = cv2.bitwise_and(
            frame_blur, frame_blur, mask=mask_background
        )
        foreground_with_hull = cv2.bitwise_and(
            frame, frame, mask=combined_mask_foreground
        )

        result_with_hull = cv2.add(background_with_hull, foreground_with_hull)

        result = _make_debug_view(
            frame, result_with_hull, tresh_blur_diff, debug_contour_frame
        )

        cv2.imshow("bg", result)
        if cv2.waitKey(1) == 27:
            break  # esc to quit
    cv2.destroyAllWindows()
