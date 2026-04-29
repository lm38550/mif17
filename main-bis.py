import cv2 as cv
import numpy as np

kernel = np.ones((3, 3), np.int8)

def show_webcam(mirror=False):
    cam = cv.VideoCapture(0)
    back_subtractor = cv.createBackgroundSubtractorMOG2(history=60, varThreshold=20,detectShadows=True)
    learning_rate = 0.02

    while True:
        ret_val, img = cam.read()
        if mirror: 
            img = cv.flip(img, 1)
        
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

        if(learning_rate >= 0.00005) :
            learning_rate = learning_rate / 1.01

        mask = back_subtractor.apply(img, learningRate= learning_rate)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.dilate(mask, kernel, iterations=3)

        # --- Background blur separation ---
        blur = cv.GaussianBlur(img, (43, 43), 0)
        _, fg_mask = cv.threshold(mask, 200, 255, cv.THRESH_BINARY)
        # Fill holes inside moving regions so the whole subject stays sharp
        fg_mask = cv.morphologyEx(fg_mask, cv.MORPH_CLOSE, kernel)
        fg_mask = cv.dilate(fg_mask, kernel, iterations=1)
        fg_mask_3 = cv.cvtColor(fg_mask, cv.COLOR_GRAY2BGR)
        bg_mask_3 = cv.bitwise_not(fg_mask_3)
        
        fg = cv.bitwise_and(img, fg_mask_3)
        bg = cv.bitwise_and(blur, bg_mask_3)
        img = cv.add(fg, bg)

        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        if contours:
            # garder le plus grand contour
            c = max(contours, key=cv.contourArea)

            # éviter les petits faux positifs
            if cv.contourArea(c) > 5000:
                x, y, w, h = cv.boundingRect(c)

                hull = cv.convexHull(c)
                cv.drawContours(img, [hull], -1, (0,255,0), 2)

                # silhouette entière
                cv.rectangle(img, (x, y), (x+w, y+h), 255, 2)

                # tête = haut
                head_h = int(h * 0.25)
                cv.rectangle(img, (x, y), (x+w, y+head_h), 180, 2)

                # torse = milieu
                torso_y = y + head_h
                torso_h = int(h * 0.45)
                cv.rectangle(img, (x, torso_y), (x+w, torso_y+torso_h), 120, 2)

                # bras/épaules = côtés du torse
                arm_w = int(w * 0.25)

                # bras gauche
                cv.rectangle(img, (x, torso_y), (x+arm_w, torso_y+torso_h), 80, 2)

                # bras droit
                cv.rectangle(img, (x+w-arm_w, torso_y), (x+w, torso_y+torso_h), 80, 2)

        cv.imshow('my webcam', img)
        if cv.waitKey(1) == 27: 
            break  # esc to quit
    cv.destroyAllWindows()


def main():
    show_webcam(mirror=True)


if __name__ == '__main__':
    main()