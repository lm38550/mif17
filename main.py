import cv2 as cv

from src.get_cam import cam
from src.get_yt_video import get_stream_url
from src.utils import get_frame, operation, run

# video_url = "https://www.youtube.com/watch?v=HDxUFtOezUw"
# stream_url = get_stream_url(video_url)

LEARNING_FRAMES = 90  # Nb de frames de la phase d'apprentissage (≈3s à 30fps)
LEARNING_RATE_INIT = 0.001
LEARNING_RATE_LIVE = 0.0


def show_webcam(mirror=False):

    phase_learning = True
    frame_count = 0

    run(cam)


def main():
    show_webcam(mirror=True)


if __name__ == "__main__":
    main()
