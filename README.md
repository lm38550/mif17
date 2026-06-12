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