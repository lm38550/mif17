import cv2
import numpy as np
from matplotlib import pyplot as plt

backSub = cv2.createBackgroundSubtractorMOG2(
    history=500,  # Nombre de frames utilisées pour apprendre le fond
    varThreshold=16,  # Sensibilité aux changements
    detectShadows=False,  # Désactive la détection des ombres
)


def get_frame(cam):
    ret, frame = cam.read()

    frame = cv2.resize(frame, (1280, 800))

    if not ret:
        cam.release()
        cv2.destroyAllWindows()
        raise ValueError("Impossible de lire la frame")

    return ret, frame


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

    _, masque = cv2.threshold(masque, 150, 255, cv2.THRESH_BINARY)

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
