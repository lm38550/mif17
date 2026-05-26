import cv2

from src.get_cam import cap
from src.utils import run

LEARNING_FRAMES = 90  # Nb de frames de la phase d'apprentissage (≈3s à 30fps)
LEARNING_RATE_INIT = 0.001
LEARNING_RATE_LIVE = 0.0


def show_webcam(mirror=False, is_leo=False):
    if is_leo:
        from src.get_cam import cap

        cam = cap
    else:
        cam = cv2.VideoCatpure(0)
    run(cam)


def main():
    show_webcam(mirror=True)


if __name__ == "__main__":
    main()
