import cv2
import numpy as np

from src.get_cam import cam
from src.utils import get_frame


def run(cam):
    # 🔥 Utilise MOG2 pour gérer les ombres/lumière
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=30,
        varThreshold=16,  # Seuil de détection (ajustable)
        detectShadows=False,  # Désactive la détection des ombres (ou True si tu veux les traiter)
    )

    # Kernel pour nettoyer le masque
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    while True:
        ret, frame = get_frame(cam)
        if not ret:
            break

        # 1️⃣ Convertit en HSV et isole les canaux H et S (ignore la luminosité V)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        h_s = cv2.merge([h, s])  # On ignore V (luminosité)

        # 2️⃣ Applique MOG2 sur les canaux H+S (moins sensible à la lumière)
        mask = bg_subtractor.apply(h_s)

        # 3️⃣ Nettoie le masque (dilatation pour combler les trous)
        mask = cv2.dilate(mask, kernel, iterations=1)

        # 4️⃣ Floute le fond en BGR (pour l'effet final)
        frame_blur = cv2.GaussianBlur(frame, (21, 21), 0)

        # 5️⃣ Combine avec alpha blending (bords lisses)
        mask_float = mask.astype(np.float32) / 255.0
        result = (
            frame * mask_float[..., np.newaxis]
            + frame_blur * (1 - mask_float[..., np.newaxis])
        ).astype(np.uint8)

        cv2.imshow("Result", result)
        if cv2.waitKey(1) == 27:
            break

    cv2.destroyAllWindows()


run(cam)
