"""
Pipeline de floutage de fond - Visioconférence
===============================================
Utilise les outils natifs OpenCV :
  - GrabCut       : segmentation initiale
  - CamShift      : tracking entre deux GrabCuts
  - Haar Cascade  : détection de visage comme ancre
  - Alpha blending: composition finale

Contrôles clavier :
  [ESPACE]  : forcer un nouveau GrabCut (recalibration manuelle)
  [d]       : afficher/masquer le masque de debug
  [b]       : changer l'intensité du flou (3 niveaux)
  [e] / [E] : baisser / monter l'exposition (gamma)
  [c] / [C] : baisser / monter le contraste (CLAHE)
  [r]       : reset exposition + contraste
  [q]       : quitter
"""

import cv2
import numpy as np

from src.get_cam import cam

# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX = 0
GRABCUT_ITER = 5  # itérations GrabCut
CAMSHIFT_MOVE_THRESH = 25  # px de déplacement avant re-GrabCut
GRABCUT_COOLDOWN = 30  # frames minimum entre deux GrabCuts
TEMPORAL_ALPHA = 0.15  # lissage temporel du masque (0=figé, 1=instantané)
MASK_BLUR_KSIZE = 31  # douceur des bords du masque (impair)
BLUR_LEVELS = [21, 51, 101]  # kernels de flou du fond

# Correction d'exposition
GAMMA_DEFAULT = 0.6  # < 1 = assombrit, > 1 = éclaircit (0.6 pour surexpo)
GAMMA_STEP = 0.05  # incrément par appui sur e/E
GAMMA_MIN = 0.1
GAMMA_MAX = 2.0
CLAHE_CLIP_DEFAULT = 2.0  # limite d'amplification du contraste local
CLAHE_STEP = 0.5

# Haar cascade visage fourni avec OpenCV
HAAR_PATH = "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"


# ──────────────────────────────────────────────
#  CLASSE PRINCIPALE
# ──────────────────────────────────────────────
class BackgroundBlur:
    def __init__(self):
        self.cap = cam
        self.face_detector = cv2.CascadeClassifier(HAAR_PATH)
        self.blur_idx = 1  # niveau de flou actif
        self.debug_mode = True

        # Correction d'exposition
        self.gamma = GAMMA_DEFAULT
        self.clahe_clip = CLAHE_CLIP_DEFAULT
        self._build_lut()  # LUT gamma précalculée
        self._build_clahe()  # objet CLAHE

        # État interne
        self.mask_float = None  # masque lissé temporellement [0..1]
        self.camshift_window = None  # bounding box CamShift
        self.hist_target = None  # histogramme de la cible (CamShift)
        self.frames_since_gc = 999  # compteur cooldown GrabCut
        self.last_center = None  # dernier centre CamShift

        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Impossible d'ouvrir la caméra")
        self.h, self.w = frame.shape[:2]
        print(f"[INFO] Caméra ouverte : {self.w}x{self.h}")

    # ── Correction d'exposition ───────────────

    def _build_lut(self):
        """Précalcule la LUT de correction gamma (256 valeurs)."""
        inv_gamma = 1.0 / self.gamma
        table = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
        )
        self.gamma_lut = table

    def _build_clahe(self):
        """Crée l'objet CLAHE pour l'égalisation de contraste local."""
        self.clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=(8, 8))

    def correct_exposure(self, frame):
        """
        Corrige l'exposition en deux passes :
          1. Gamma sur les 3 canaux BGR (correction globale de luminosité)
          2. CLAHE sur le canal L en LAB (égalisation locale du contraste)
        """
        # ── Passe 1 : correction gamma ────────────────────────────────
        corrected = cv2.LUT(frame, self.gamma_lut)

        # ── Passe 2 : CLAHE sur la luminance ─────────────────────────
        if self.clahe_clip > 0:
            lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_eq = self.clahe.apply(l)
            lab_eq = cv2.merge([l_eq, a, b])
            corrected = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

        return corrected

    # ── Utilitaires ───────────────────────────

    def _get_face_roi(self, frame):
        """Détecte le visage et retourne un rect (x,y,w,h) ou None."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return None
        # Prendre le plus grand visage
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        return faces[0]

    def _make_grabcut_rect(self, frame):
        """
        Construit le rectangle d'amorce GrabCut.
        Priorité : visage détecté → sinon prior géométrique central.
        """
        face = self._get_face_roi(frame)
        if face is not None:
            fx, fy, fw, fh = face
            # Étendre vers le bas pour couvrir le buste (~3x la hauteur du visage)
            margin_x = int(fw * 1.2)
            bust_h = int(fh * 3.5)
            x = max(0, fx - margin_x)
            y = max(0, fy - int(fh * 0.3))
            x2 = min(self.w, fx + fw + margin_x)
            y2 = min(self.h, y + bust_h)
            print("[INFO] Amorce GrabCut : visage détecté")
            return (x, y, x2 - x, y2 - y)
        else:
            # Prior géométrique : 60% central
            margin_x = int(self.w * 0.20)
            margin_y = int(self.h * 0.10)
            print("[INFO] Amorce GrabCut : prior géométrique central")
            return (margin_x, margin_y, self.w - 2 * margin_x, self.h - 2 * margin_y)

    # ── GrabCut ───────────────────────────────

    def run_grabcut(self, frame):
        """Segmentation complète GrabCut → masque binaire uint8."""
        rect = self._make_grabcut_rect(frame)
        gc_mask = np.zeros((self.h, self.w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        cv2.grabCut(
            frame,
            gc_mask,
            rect,
            bgd_model,
            fgd_model,
            GRABCUT_ITER,
            cv2.GC_INIT_WITH_RECT,
        )

        # GC_FGD (certain FG) + GC_PR_FGD (probable FG) → 1
        binary = np.where(
            (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0
        ).astype(np.uint8)

        # Nettoyage morphologique
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)

        # Garder uniquement le plus grand composant connexe
        binary = self._keep_largest_component(binary)

        # Initialiser le tracking CamShift sur le résultat
        self._init_camshift(frame, binary)
        self.frames_since_gc = 0
        print("[INFO] GrabCut terminé")
        return binary

    def _keep_largest_component(self, binary):
        """Supprime tous les composants sauf le plus grand."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        if num_labels <= 1:
            return binary
        # Ignorer le label 0 (fond)
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        return (labels == largest).astype(np.uint8)

    # ── CamShift ──────────────────────────────

    def _init_camshift(self, frame, binary_mask):
        """Calcule l'histogramme HSV de la cible et la bounding box initiale."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Histogramme H+S sur la région premier plan
        mask8 = (binary_mask * 255).astype(np.uint8)
        hist = cv2.calcHist([hsv], [0, 1], mask8, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self.hist_target = hist

        # Bounding box initiale = bounding rect du masque
        coords = cv2.findNonZero(mask8)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            self.camshift_window = (x, y, w, h)
            self.last_center = (x + w // 2, y + h // 2)

    def run_camshift(self, frame):
        """
        Fait un pas de CamShift et retourne (nouvelle_window, déplacement).
        Retourne None si pas encore initialisé.
        """
        if self.hist_target is None or self.camshift_window is None:
            return None, 0

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        back_proj = cv2.calcBackProject(
            [hsv], [0, 1], self.hist_target, [0, 180, 0, 256], 1
        )

        # CamShift natif OpenCV
        term_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1)
        rotated_rect, new_window = cv2.CamShift(
            back_proj, self.camshift_window, term_crit
        )
        self.camshift_window = new_window
        cx, cy = rotated_rect[0]

        # Calculer le déplacement depuis le dernier centre
        displacement = 0
        if self.last_center is not None:
            dx = cx - self.last_center[0]
            dy = cy - self.last_center[1]
            displacement = np.sqrt(dx**2 + dy**2)
        self.last_center = (cx, cy)

        return new_window, displacement

    # ── Masque doux ───────────────────────────

    def _soften_mask(self, binary):
        """
        Transforme un masque binaire en masque float doux [0..1]
        avec bords progressifs (feathering).
        """
        mask_f = binary.astype(np.float32)
        # Flou gaussien pour adoucir les bords
        soft = cv2.GaussianBlur(mask_f, (MASK_BLUR_KSIZE, MASK_BLUR_KSIZE), 0)
        # Renormaliser entre 0 et 1
        soft = np.clip(soft, 0, 1)
        return soft

    def _update_temporal_mask(self, new_mask_float):
        """Filtre exponentiel pour lisser le masque dans le temps."""
        if self.mask_float is None:
            self.mask_float = new_mask_float
        else:
            self.mask_float = (
                TEMPORAL_ALPHA * new_mask_float + (1 - TEMPORAL_ALPHA) * self.mask_float
            )

    # ── Composition finale ────────────────────

    def _compose(self, frame, mask_float):
        """Alpha blending : fond flouté + personne nette."""
        ksize = BLUR_LEVELS[self.blur_idx]
        blurred = cv2.GaussianBlur(frame, (ksize, ksize), 0)

        # Étendre le masque à 3 canaux
        m = mask_float[:, :, np.newaxis]

        result = frame.astype(np.float32) * m + blurred.astype(np.float32) * (1 - m)
        return result.astype(np.uint8)

    # ── Boucle principale ─────────────────────

    def run(self):
        print("[INFO] Démarrage — appuyez sur ESPACE pour lancer GrabCut")
        current_binary = None
        force_grabcut = True  # GrabCut au premier frame

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frames_since_gc += 1

            # ── 0. Correction d'exposition ────────────────────────────
            frame = self.correct_exposure(frame)

            # ── 1. GrabCut si nécessaire ──────────────────────────────
            if force_grabcut or current_binary is None:
                current_binary = self.run_grabcut(frame)
                force_grabcut = False

            # ── 2. CamShift pour détecter un déplacement ─────────────
            else:
                new_win, displacement = self.run_camshift(frame)

                # Si déplacement important ET cooldown écoulé → re-GrabCut
                if (
                    displacement > CAMSHIFT_MOVE_THRESH
                    and self.frames_since_gc > GRABCUT_COOLDOWN
                ):
                    print(f"[INFO] Déplacement {displacement:.1f}px → re-GrabCut")
                    current_binary = self.run_grabcut(frame)
                else:
                    # Translater le masque selon la nouvelle position CamShift
                    if new_win is not None:
                        current_binary = self._translate_mask(current_binary, new_win)

            # ── 3. Masque doux + lissage temporel ────────────────────
            soft_mask = self._soften_mask(current_binary)
            self._update_temporal_mask(soft_mask)

            # ── 4. Composition ────────────────────────────────────────
            result = self._compose(frame, self.mask_float)

            # ── 5. Affichage debug optionnel ──────────────────────────
            if self.debug_mode:
                debug = self._make_debug_view(frame, result, self.mask_float)
                cv2.imshow("Debug", debug)
            else:
                cv2.destroyWindow("Debug") if cv2.getWindowProperty(
                    "Debug", cv2.WND_PROP_VISIBLE
                ) >= 1 else None

            cv2.imshow("Background Blur", result)

            # ── Contrôles clavier ─────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                force_grabcut = True
                print("[INFO] Re-GrabCut forcé par l'utilisateur")
            elif key == ord("d"):
                self.debug_mode = not self.debug_mode
                print(f"[INFO] Debug : {'ON' if self.debug_mode else 'OFF'}")
            elif key == ord("b"):
                self.blur_idx = (self.blur_idx + 1) % len(BLUR_LEVELS)
                print(f"[INFO] Flou kernel : {BLUR_LEVELS[self.blur_idx]}")
            elif key == ord("e"):
                self.gamma = max(GAMMA_MIN, self.gamma - GAMMA_STEP)
                self._build_lut()
                print(f"[INFO] Gamma : {self.gamma:.2f}  (assombrit)")
            elif key == ord("E"):
                self.gamma = min(GAMMA_MAX, self.gamma + GAMMA_STEP)
                self._build_lut()
                print(f"[INFO] Gamma : {self.gamma:.2f}  (éclaircit)")
            elif key == ord("c"):
                self.clahe_clip = max(0.0, self.clahe_clip - CLAHE_STEP)
                self._build_clahe()
                print(f"[INFO] CLAHE clip : {self.clahe_clip:.1f}")
            elif key == ord("C"):
                self.clahe_clip = min(10.0, self.clahe_clip + CLAHE_STEP)
                self._build_clahe()
                print(f"[INFO] CLAHE clip : {self.clahe_clip:.1f}")
            elif key == ord("r"):
                self.gamma = GAMMA_DEFAULT
                self.clahe_clip = CLAHE_CLIP_DEFAULT
                self._build_lut()
                self._build_clahe()
                print(
                    f"[INFO] Exposition reset → gamma={self.gamma}, CLAHE={self.clahe_clip}"
                )

        self.cap.release()
        cv2.destroyAllWindows()

    # ── Helpers ───────────────────────────────

    def _translate_mask(self, binary, new_window):
        """
        Translate le masque binaire pour suivre la nouvelle position CamShift.
        Approximation : déplace le masque entier du delta de position.
        """
        if self.last_center is None:
            return binary

        nx, ny, nw, nh = new_window
        new_cx = nx + nw // 2
        new_cy = ny + nh // 2

        # Trouver l'ancien centre via le masque lui-même
        moments = cv2.moments(binary)
        if moments["m00"] == 0:
            return binary
        old_cx = int(moments["m10"] / moments["m00"])
        old_cy = int(moments["m01"] / moments["m00"])

        dx = new_cx - old_cx
        dy = new_cy - old_cy

        M = np.float32([[1, 0, dx], [0, 1, dy]])
        translated = cv2.warpAffine(binary.astype(np.float32), M, (self.w, self.h))
        return (translated > 0.5).astype(np.uint8)

    def _make_debug_view(self, original, result, mask_float):
        """Grille 2x2 : original | résultat | masque | back-projection."""
        mask_vis = (mask_float * 255).astype(np.uint8)
        mask_bgr = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2BGR)

        # Back-projection CamShift si disponible
        if self.hist_target is not None:
            hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
            bp = cv2.calcBackProject(
                [hsv], [0, 1], self.hist_target, [0, 180, 0, 256], 1
            )
            bp_bgr = cv2.cvtColor(bp, cv2.COLOR_GRAY2BGR)
        else:
            bp_bgr = np.zeros_like(original)

        # Dessiner la fenêtre CamShift sur l'original
        orig_annot = original.copy()
        if self.camshift_window is not None:
            x, y, w, h = self.camshift_window
            cv2.rectangle(orig_annot, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Titres
        for img, label in [
            (orig_annot, "Original + CamShift"),
            (result, "Resultat"),
            (mask_bgr, f"Masque  gamma={self.gamma:.2f}"),
            (bp_bgr, f"BackProj  CLAHE={self.clahe_clip:.1f}"),
        ]:
            cv2.putText(
                img, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )

        scale = 0.5
        h_, w_ = original.shape[:2]
        nh, nw = int(h_ * scale), int(w_ * scale)
        imgs = [cv2.resize(i, (nw, nh)) for i in [orig_annot, result, mask_bgr, bp_bgr]]

        top = np.hstack([imgs[0], imgs[1]])
        bottom = np.hstack([imgs[2], imgs[3]])
        return np.vstack([top, bottom])


# ──────────────────────────────────────────────
#  POINT D'ENTRÉE
# ──────────────────────────────────────────────
if __name__ == "__main__":
    app = BackgroundBlur()
    app.run()
