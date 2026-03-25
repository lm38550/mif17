# Résultats expérimentaux

Bien que le sujet nous suggère de prétraiter l'image avant d'extraire le premier plan. Nous constatons de meilleurs résultats avec l'algorithme MOG (Mixtures Of Gaussians) avec l'image brute.

Nous avons testé en ayant augmenter le contraste via l'approche CLAHE et en ayant appliqué un filtrage bilatéral consistant à réduire le bruit tout en préservant la netteté des contours.

**Remarque** : Il est préférable de garder l'image brute pour MOG2.
Ensuite, puisque cet algo se base sur des différences, lorsqu'on ne bouge pas, il ne nous extrait pas, donc il faut garder un historique des images passées.
