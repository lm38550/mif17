import cv2
import time
from open_cam import cam
# Ouvre le périphérique vidéo
cap = cam

# Vérifie si le périphérique est ouvert
if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir le périphérique vidéo.")
else:
    print("Périphérique ouvert avec succès.")

    # Configure le format et la résolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('B', 'G', 'R', '3'))

    # Vérifie les paramètres configurés
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fourcc_val = int(cap.get(cv2.CAP_PROP_FOURCC))  # Convertit en entier
    fourcc_str = "".join([chr((fourcc_val >> 8 * i) & 0xFF) for i in range(4)])
    print(f"Résolution configurée : {width}x{height}")
    print(f"Format configuré : {fourcc_str}")

    # Attendre que le flux soit prêt
    time.sleep(2)

    # Boucle de capture
    for i in range(10):
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(f"test_{i}.jpg", frame)
            print(f"Image {i} capturée avec succès !")
            break
        else:
            print(f"Tentative {i} échouée, réessai dans 0.5s...")
            time.sleep(0.5)
    else:
        print("Erreur : Impossible de capturer l'image après 10 tentatives.")

# Libère le périphérique
cap.release()