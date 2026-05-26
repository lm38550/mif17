import cv2
import numpy as np

backSub = cv2.createBackgroundSubtractorMOG2(
    history=500,  # Nombre de frames utilisées pour apprendre le fond
    varThreshold=16,  # Sensibilité aux changements
    detectShadows=False,  # Désactive la détection des ombres
)


def get_mask(frame, background):

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    diff = cv2.absdiff(frame, background)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, tresh_diff = cv2.threshold(gray_diff, 20, 255, cv2.THRESH_BINARY)

    open_tresh_diff = cv2.morphologyEx(tresh_diff, cv2.MORPH_OPEN, kernel)
    close_tresh_diff = cv2.morphologyEx(open_tresh_diff, cv2.MORPH_CLOSE, kernel)
    blur_diff = cv2.GaussianBlur(close_tresh_diff, (5, 5), 0)

    _, tresh_blur_diff = cv2.threshold(blur_diff, 10, 255, cv2.THRESH_BINARY)
    tresh_blur_diff_inv = cv2.bitwise_not(tresh_blur_diff)

    return tresh_blur_diff, tresh_blur_diff_inv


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


def run(cam):
    bg_reff = background_calibration(cam, 30)
    while True:
        ret, frame = get_frame(cam)

        frame_blur = cv2.GaussianBlur(frame, (51, 51), 0)

        tresh_blur_diff, tresh_blur_diff_inv = get_mask_HSV(frame, bg_reff)

        contours, _ = cv2.findContours(
            tresh_blur_diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        background = cv2.bitwise_and(frame_blur, frame_blur, mask=tresh_blur_diff_inv)
        foreground = cv2.bitwise_and(frame, frame, mask=tresh_blur_diff)

        result_frame = cv2.add(foreground, background)

        selected_contours = []
        for contour in contours:
            # Ignorer les trop petits contours (bruit)
            if cv2.contourArea(contour) > 5000:
                selected_contours.append(contour)

        debug_contour_frame = frame.copy()

        combined_mask_foreground = np.zeros_like(tresh_blur_diff, dtype=np.uint8)
        for contour in selected_contours:
            x, y, w, h = cv2.boundingRect(contour)
            hull = cv2.convexHull(contour)
            mask_foreground = np.zeros_like(tresh_blur_diff, dtype=np.uint8)
            cv2.drawContours(mask_foreground, [hull], -1, 255, -1)

            combined_mask_foreground = cv2.add(
                combined_mask_foreground, mask_foreground
            )

            cv2.drawContours(debug_contour_frame, [hull], -1, (0, 255, 0), 2)

        mask_background = cv2.bitwise_not(combined_mask_foreground)

        background_with_hull = cv2.bitwise_and(
            frame_blur, frame_blur, mask=mask_background
        )
        foreground_with_hull = cv2.bitwise_and(
            frame, frame, mask=combined_mask_foreground
        )

        result_with_hull = cv2.add(background_with_hull, foreground_with_hull)

        result = _make_debug_view(
            frame, result_frame, tresh_blur_diff, debug_contour_frame
        )

        cv2.imshow("bg", result)
        if cv2.waitKey(1) == 27:
            break  # esc to quit
    cv2.destroyAllWindows()


def get_frame(cam):
    ret, frame = cam.read()

    frame = cv2.resize(frame, (1280, 800))

    if not ret:
        cam.release()
        cv2.destroyAllWindows()
        raise ValueError("Impossible de lire la frame")

    return ret, frame


def background_calibration(cam, nb_frame):
    print("Starting calibration")
    buffer = []
    for _ in range(nb_frame):
        ret, frame = get_frame(cam)
        buffer.append(frame)
    median_frame = np.median(buffer, axis=0).astype(np.uint8)
    print("Finish calibration")
    return median_frame


MORPH_ITER = 2
KERNEL_SIZE = 5
HISTORY = 500
VAR_THRESHOLD = 50
BLUR_MASK = 9
FOND_COULEUR = (0, 255, 0)

mog2 = cv2.createBackgroundSubtractorMOG2(HISTORY, VAR_THRESHOLD, detectShadows=True)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))


def operation(frame, learning_rate):

    h, w = frame.shape[:2]

    masque = mog2.apply(frame, learningRate=learning_rate)

    masque = cv2.erode(masque, kernel, iterations=MORPH_ITER)
    masque = cv2.dilate(masque, kernel, iterations=MORPH_ITER * 2)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITER)

    # _, masque = cv2.threshold(masque, 150, 255, cv2.THRESH_BINARY)

    if BLUR_MASK > 0:
        masque = cv2.GaussianBlur(masque, (BLUR_MASK, BLUR_MASK), 0)

    fond = cv2.blur(frame, (51, 51))

    # Convertir masque en 3 canaux pour la composition
    masque_3ch = cv2.merge([masque, masque, masque])
    masque_float = masque_3ch.astype(float) / 255.0

    # personne = frame * masque  |  fond_résultat = fond * (1 - masque)
    personne = (frame.astype(float) * masque_float).astype(np.uint8)
    fond_masque = (fond.astype(float) * (1.0 - masque_float)).astype(np.uint8)
    resultat = cv2.add(personne, fond_masque)

    return resultat
