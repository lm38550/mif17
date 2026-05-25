import cv2 as cv
import numpy as np
import time

start = time.perf_counter()

KERNEL = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

# Correction de l'exposition du sujet
def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
    return cv.LUT(image, table)

# Définition de la zone d'intérêt (centre de l'image)
def get_roi_mask(shape):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv.rectangle(mask, (150, 50), (500, 450), 255, -1)
    mask = cv.GaussianBlur(mask, (51, 51), 0)
    return mask

def show_webcam():
    cam = cv.VideoCapture(0)

    time.sleep(5)

    back_subtractor = cv.createBackgroundSubtractorMOG2(history=120, 
                                                        varThreshold=40, 
                                                        detectShadows=False)
    
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # Sauvegarde des premières images sans le sujet sur la visioconférence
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
        elapsed = time.perf_counter() - start
        ret_val, img = cam.read()

        # Correction exposition et contraste
        img_gamma = adjust_gamma(img, gamma=1.2)

        lab = cv.cvtColor(img_gamma, cv.COLOR_BGR2Lab)
        l, a, b = cv.split(lab)
        l_norm = cv.normalize(l, None, 0, 255, cv.NORM_MINMAX)

        l_clahe = clahe.apply(l_norm)
        lab_final = cv.merge((l_clahe, a, b))
        contrasted_img = cv.cvtColor(lab_final, cv.COLOR_Lab2BGR)

        # Correction du bruit
        contrasted_img_filtered = cv.bilateralFilter(contrasted_img, 3, 20, 20)

        img_blurred = cv.GaussianBlur(contrasted_img_filtered, (51, 51), 0)

        if elapsed < 10:
            mog2_img = back_subtractor.apply(contrasted_img_filtered, learningRate=1.0)
        else:
            mog2_img = back_subtractor.apply(contrasted_img_filtered, learningRate=0.0)

        # Masque par MOG2 
        mog2_img = cv.morphologyEx(mog2_img, cv.MORPH_OPEN, KERNEL)
        mog2_img = cv.morphologyEx(mog2_img, cv.MORPH_CLOSE, KERNEL)

        _, mog2_binary = cv.threshold(mog2_img, 128, 255, cv.THRESH_BINARY)

        roi_mask = get_roi_mask(mog2_binary.shape)
        mog2_binary = cv.bitwise_and(mog2_binary, roi_mask)

        # Lissage du flou pour éviter les démarcations fortes "Feathering"
        mask_soft = cv.GaussianBlur(mog2_binary, (31, 31), 0)

        mask_3ch = cv.cvtColor(mask_soft, cv.COLOR_GRAY2BGR)
        mask_normalized = mask_3ch / 255.0

        output = (contrasted_img_filtered * mask_normalized + img_blurred * (1.0 - mask_normalized)).astype(np.uint8)

        line1 = np.hstack((img.astype(np.uint8), contrasted_img.astype(np.uint8)))
        line2 = np.hstack((mask_3ch.astype(np.uint8), output.astype(np.uint8)))
        dashboard = np.vstack((line1, line2))
        cv.imshow("tableau de bord", dashboard)

        if cv.waitKey(1) == 27: 
            break  # esc to quit
    cv.destroyAllWindows()

def main(): 
    show_webcam()

if __name__ == '__main__':
    main()