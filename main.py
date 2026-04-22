import cv2 as cv

from src.get_cam import cam
from src.get_yt_video import get_stream_url
from src.utils import get_frame, operation

# video_url = "https://www.youtube.com/watch?v=HDxUFtOezUw"
# stream_url = get_stream_url(video_url)

LEARNING_FRAMES = 90  # Nb de frames de la phase d'apprentissage (≈3s à 30fps)
LEARNING_RATE_INIT = 0.01
LEARNING_RATE_LIVE = 0.0


def show_webcam(mirror=False):

    phase_learning = True
    frame_count = 0

    ret: bool = True
    while ret:
        ret, frame = get_frame(cam)

        frame_count += 1

        if phase_learning and frame_count >= LEARNING_FRAMES:
            print("Learning phase finish")
            phase_learning = False

        lr = LEARNING_RATE_INIT if phase_learning else LEARNING_RATE_LIVE

        frame = operation(frame, lr)

        cv.imshow("my_webcam", frame)
        if cv.waitKey(1) == 27:
            break  # esc to quit
    cv.destroyAllWindows()


def main():
    show_webcam(mirror=True)


if __name__ == "__main__":
    main()
