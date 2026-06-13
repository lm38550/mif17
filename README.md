# Extraction de premier plan et segmentation des parties du corps

Le projet est découpé en trois branches chacune utilisant des modélisations différentes.  
Les codes sont indépendants.

* La branche de Raphaël HENG : `raph`.
	* Approche utilisée : MOG2.
	* Prétraitement :
		* Pré-entraînement pendant quelques secondes puis passage du learning rate à 0
		* Correction du Gamma
		* Correction du contraste par CLAHE.
		* Flou bilatéral
		* Isolement du sujet par un masque rectangulaire.
		* Floutage du masque pour des transitions plus douces entre le flou d'arrière-plan et le sujet au premier plan.
* La branche de Louis MOREL : `louis`.
# Extraction de premier plan et segmentation des parties du corps

Le projet est découpé en trois branches chacune utilisant des modélisations différentes.  
Les codes sont indépendants.

* La branche de Raphaël HENG : `raph`.
	* Approche utilisée : MOG2.
	* Prétraitement :
		* Pré-entraînement pendant quelques secondes puis passage du learning rate à 0
		* Correction du Gamma
		* Correction du contraste par CLAHE.
		* Flou bilatéral
		* Isolement du sujet par un masque rectangulaire.
		* Floutage du masque pour des transitions plus douces entre le flou d'arrière-plan et le sujet au premier plan.
* La branche de Louis MOREL : `louis`.
* La branche de Léo MORIN : `branch-leo`.
	- Approche utilisée:
		- Soustraction d'arrière-plan basée sur la différence HSV (insensible aux ombres grâce à la pondération des canaux Hue/Saturation/Value).
		- Calibration initiale via médiane de N frames pour obtenir un fond de référence robuste.
		- Mise à jour adaptative de l'arrière-plan en cas de changements significatifs (seuil configurable).
		- Segmentation par contours avec convex hull pour isoler les sujets au premier plan.

	- Prétraitement :
		- Capture de 30 frames pour calculer une image médiane (fond de référence).
		- Différence absolue sur les canaux Hue et Saturation (insensible aux variations de luminosité).
		- Combinaison avec le canal Value (poids réduit pour limiter l'impact des ombres).
		- Ouverture pour éliminer le bruit.
		- Fermeture pour combler les trous.
		- Flou gaussien sur le masque pour des transitions douces.
		- Seuil binaire dynamique pour extraire les zones de mouvement.