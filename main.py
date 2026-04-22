import cv2 as cv
import numpy as np

kernel = np.ones((3, 3), np.int8)

def show_webcam(mirror=False):
    cam = cv.VideoCapture(0)

    back_subtractor = cv.createBackgroundSubtractorMOG2(history=60, varThreshold=20,detectShadows=True)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    while True:
        ret_val, img = cam.read()
        if mirror: 
            img = cv.flip(img, 1)
        
        lab = cv.cvtColor(img, cv.COLOR_BGR2Lab)

        l, a, b = cv.split(lab)
        final_l = clahe.apply(l)

        final_lab = cv.merge((final_l, a, b))

        contrasted_img = cv.cvtColor(final_lab, cv.COLOR_Lab2BGR)

        """
        # Smoothing
        img = cv.bilateralFilter(img, 5, 75, 75)

        # Equalization
        hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
        h, s, v = cv.split(hsv)
        clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        v_eq = clahe.apply(v)
        hsv_eq = cv.merge([h, s, v_eq])
        img = cv.cvtColor(hsv_eq, cv.COLOR_HSV2BGR) 
        """

        # img = back_subtractor.apply(img)
        # img = cv.morphologyEx(img, cv.MORPH_OPEN, kernel)

        cv.imshow("my webcam", img)
        cv.imshow('my webcam contrasted', contrasted_img)
        if cv.waitKey(1) == 27: 
            break  # esc to quit
    cv.destroyAllWindows()


def main():
    show_webcam(mirror=True)


if __name__ == '__main__':
    main()