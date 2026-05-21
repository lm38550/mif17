from __future__ import print_function

import argparse

import cv2 as cv
import numpy as np

from src.get_cam import cam

face_cascade = cv.CascadeClassifier(
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
)


def detectAndDisplay(frame):
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    frame_gray = cv.equalizeHist(frame_gray)

    blurred_frame = cv.GaussianBlur(frame, (11, 11), 5)

    mask = np.zeros_like(frame_gray, dtype=np.uint8)

    # -- Detect faces
    faces = face_cascade.detectMultiScale(frame_gray)
    for x, y, w, h in faces:
        center = (x + w // 2, y + h // 2)
        radius = max(w, h) // 2
        radius += round(radius * 0.5)

        cv.circle(mask, center, radius, 255, -1)

    mask_inv = cv.bitwise_not(mask)

    # Appliquer le masque :
    # 1. Garder les visages nets (masque original)
    frame_net = cv.bitwise_and(frame, frame, mask=mask)
    # 2. Garder le flou pour le reste (masque inversé)
    frame_flou = cv.bitwise_and(blurred_frame, blurred_frame, mask=mask_inv)

    final_frame = cv.add(frame_net, frame_flou)

    cv.imshow("Capture - Face detection", final_frame)


while True:
    ret, frame = cam.read()
    frame = cv.resize(frame, (640, 400))
    if frame is None:
        print("--(!) No captured frame -- Break!")
        break

    detectAndDisplay(frame)

    if cv.waitKey(10) == 27:
        break
