import cv2 as cv
import numpy as np
import time

kernel = np.ones((3, 3), np.int8)

def show_webcam():
    cam = cv.VideoCapture(0)

    time.sleep(5)

    back_subtractor = cv.createBackgroundSubtractorMOG2(history=60, varThreshold=20,detectShadows=True)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    saved_frames = []

    for _ in range(60):
        ret_val, img = cam.read()
        if ret_val:
            saved_frames.append(img)
        else:
            break

    cam.release()

    for frame in saved_frames:
        back_subtractor.apply(frame)

    cam = cv.VideoCapture(0)

    while True:
        ret_val, img = cam.read()

        lab = cv.cvtColor(img, cv.COLOR_BGR2Lab)

        lab[..., 0] = clahe.apply(lab[..., 0])

        contrasted_img = cv.cvtColor(lab, cv.COLOR_Lab2BGR)
        contrasted_img_filtered = cv.bilateralFilter(contrasted_img, 3, 20, 20)

        img = back_subtractor.apply(contrasted_img_filtered)
        img = cv.morphologyEx(img, cv.MORPH_OPEN, kernel)

        cv.imshow('my webcam contrasted', img)
        if cv.waitKey(1) == 27: 
            break  # esc to quit
    cv.destroyAllWindows()


def main():
    show_webcam()

if __name__ == '__main__':
    main()