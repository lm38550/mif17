# Date

Ce projet a été réalisé pendant mon Master 1, de Février à Juin 2026

# Contexte

Dans le cadre de l'UE d'analyse d'image (MIF17) à l'UCBL Lyon 1  
Nous avons réalisé ce projet en groupe orienté sur la recherche et la compréhension des différentes techniques de segmentation  
Pour découvrir les différentes approches de chaque membre du groupe vous pouvez naviguer entre les différentes branches.  

# Pré-requis

Pour exécuter le code vous aurez besoin d'openCV que vous pouvez installer grâce à la commande : `pip install opencv-python`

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
	* Initialisation d’un modèle d’arrière-plan grâce à MOG2 avec une phase d’apprentissage progressive.
	* Diminution progressive du learning rate afin de permettre au modèle de s’adapter aux premiers changements puis de stabiliser l’arrière-plan.
	* Application d’une ouverture morphologique sur le masque pour supprimer le bruit et les petites zones parasites.
	* Détection des contours sur le masque obtenu afin d’isoler les objets au premier plan.
	* Sélection du plus grand contour pour conserver uniquement le sujet principal et éviter les faux positifs.
	* Utilisation d’une convex hull pour obtenir une silhouette plus complète et plus régulière du sujet.
	* Extraction de la zone occupée par le sujet grâce à une boîte englobante rectangulaire.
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
		
