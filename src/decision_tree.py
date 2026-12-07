"""Arbre de décision — À COMPLÉTER.

Arbre binaire : chaque nœud interne pose la question  x[feature] <= threshold ?
(oui -> "left", non -> "right"), choisie pour maximiser le gain d'information IG.

Un arbre est un dictionnaire imbriqué :

    feuille :       {"leaf": True,  "label": classe prédite, "counts": effectifs}
    nœud interne :  {"leaf": False, "feature": j, "threshold": t,
                     "counts": effectifs, "left": sous-arbre, "right": sous-arbre}

"counts" : tableau (n_classes,), nombre d'exemples de chaque classe au nœud.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def candidate_thresholds(colonne, max_seuils=32):
    """FOURNIE — seuils à essayer pour une colonne, en ordre croissant
    (tableau vide si la colonne ne contient qu'une seule valeur)."""
    valeurs = np.unique(colonne)
    if valeurs.size < 2:
        return np.array([])
    milieux = (valeurs[:-1] + valeurs[1:]) / 2.0
    if milieux.size > max_seuils:
        positions = np.linspace(0, milieux.size - 1, max_seuils).round().astype(int)
        milieux = milieux[positions]
    return milieux


def entropy(y, n_classes):
    """Entropie en bits des étiquettes y. Renvoie un float.

      I(y) = - somme_c  p_c * log2(p_c)        p_c = proportion de la classe c

    Une classe absente ne contribue pas ; l'entropie d'un tableau vide vaut 0.0.
    """
    if len(y) == 0:
        return 0.0
    proportions = np.bincount(y, minlength=n_classes) / len(y)
    proportions = proportions[proportions > 0]
    return float(-np.sum(proportions * np.log2(proportions)))


def information_gain(y, mask, n_classes):
    """Gain d'information d'une coupure. Renvoie un float.

    mask : booléens, True = l'exemple va à gauche, False = à droite.

      Remainder = n_gauche / n * I(y_gauche) + n_droite / n * I(y_droite)
      IG        = I(y) - Remainder

    Si un des deux côtés est vide, le gain vaut 0.0.
    """
    y_gauche , y_droite = y[mask], y[~mask]
    n, n_gauche, n_droite = len(y), len(y_gauche), len(y_droite)
    if n_gauche == 0 or n_droite == 0:
        return 0.0
    reste = (n_gauche / n) * entropy(y_gauche, n_classes) + (n_droite / n) * entropy(y_droite, n_classes)
    return float(entropy(y, n_classes) - reste)

def best_split(X, y, n_classes):
    """Coupure  X[:, j] <= t  de plus grand IG, parmi toutes les colonnes j et
    les seuils candidate_thresholds(X[:, j]).

    Renvoie (feature, threshold, gain) : un int et deux float.
    À gain égal (à 1e-12 près), la première dans l'ordre des colonnes puis des
    seuils. Si aucun gain ne dépasse 1e-12 : (None, None, 0.0).
    """
    meilleur_attribut, meilleur_seuil, meilleur_gain = None, None, 0.0
    for j in range(X.shape[1]):
        colonne = X[:, j]
        for seuil in candidate_thresholds(colonne):
            gain = information_gain(y, colonne <= seuil, n_classes)
            if gain > meilleur_gain + 1e-12:
                meilleur_attribut, meilleur_seuil, meilleur_gain = j, float(seuil), gain
    if meilleur_attribut is None:
        return None, None, 0.0
    return int(meilleur_attribut), meilleur_seuil, float(meilleur_gain)


def build_tree(X, y, n_classes, max_depth, min_samples_split=2, depth=0):
    """Arbre appris sur les exemples (X, y). Renvoie son nœud racine.

    depth : profondeur du nœud courant (0 pour la racine).

    Le nœud est une feuille si :
      * depth >= max_depth ;
      * il reste moins de min_samples_split exemples ;
      * tous les exemples sont de la même classe ;
      * aucune coupure n'apporte de gain.

    "label" d'une feuille : la classe majoritaire (à égalité, le plus petit
    numéro). Sinon, "left" reçoit les exemples où X[:, feature] <= threshold.
    """
    counts = np.bincount(y, minlength=n_classes)
    feuille = {"leaf": True, "label": int(np.argmax(counts)), "counts":counts}

    if depth >= max_depth or len(y) < min_samples_split or np.count_nonzero(counts) <= 1:
        return feuille

    attribut, seuil, gain = best_split(X, y, n_classes)
    if attribut is None:
        return feuille

    gauche = X[:, attribut] <= seuil
    return {
        "leaf": False,
        "feature": attribut,
        "threshold": seuil,
        "counts": counts,
        "left": build_tree(X[gauche], y[gauche], n_classes, max_depth, min_samples_split, depth + 1),
        "right": build_tree(X[~gauche], y[~gauche], n_classes, max_depth, min_samples_split, depth + 1)
    }


def predict(tree, X):
    """Classe prédite pour chaque ligne de X : le "label" de la feuille
    atteinte. Renvoie un tableau (n,) d'entiers."""
    predictions = np.empty(len(X), dtype=int)
    for i, x in enumerate(X):
        noeud = tree
        while not noeud["leaf"]:
            noeud = noeud["left"] if x[noeud["feature"]] <= noeud["threshold"] else noeud["right"]
        predictions[i] = noeud["label"]
    return predictions
