"""Perceptron multicouche (MLP) — À COMPLÉTER.

Couches cachées ReLU, sortie softmax, perte d'entropie croisée, descente de
gradient stochastique par mini-lots.

Conventions :

  * params : liste de couples (W, b), un par couche.
    W a la forme (n_entrees, n_sorties), b la forme (n_sorties,).
  * Une couche calcule  Z = A @ W + b,  où A est la sortie de la couche
    précédente (X pour la première). Chaque ligne est un exemple.

Seul NumPy est permis. Ne changez ni les noms ni les paramètres des fonctions.
"""

import numpy as np


def init_params(layer_sizes, rng):
    """FOURNIE — poids initiaux aléatoires, biais nuls.

    layer_sizes : p. ex. [6, 64, 64, 3] = 6 attributs, deux couches cachées
                  de 64 neurones, 3 classes.
    """
    params = []
    for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:]):
        W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        b = np.zeros(n_out)
        params.append((W, b))
    return params


def relu(Z):
    """Activation des couches cachées : max(0, z) pour chaque élément de Z."""
    return np.maximum(0, Z) # works on on 2d arr

def softmax(Z):
    """Activation de la sortie : chaque ligne de Z (n, K) devient des probabilités.

      softmax(z)_k = exp(z_k) / somme_m exp(z_m)

    ATTENTION : le résultat doit rester juste pour des valeurs de l'ordre de
    1000, où np.exp déborde.
    """
    probs = np.zeros_like(Z, dtype=float)
    for i in range(Z.shape[0]):
        z = Z[i] - Z[i].max() # hadnle overflow
        probs[i] = np.exp(z)/np.exp(z).sum()
    return probs

def forward(params, X):
    """Propagation avant. Renvoie (probs, cache).

      probs : sortie du réseau, forme (n, n_classes).
      cache : {"A": [...], "Z": [...]}, réutilisé par backward.
          cache["A"][0] = X ;  cache["A"][i + 1] = sortie de la couche i
          cache["Z"][i] = Z de la couche i, avant activation
    """
    cache = {"A": [X], "Z": []}
    A = X
    last_layer = len(params) - 1
    for i, (W, b) in enumerate(params):
        Z = A@W + b
        A = softmax(Z) if i == last_layer else relu(Z)
        cache["Z"].append(Z)
        cache["A"].append(A)
    return (A, cache)

def cross_entropy(probs, y):
    """Entropie croisée moyenne sur le lot. Renvoie un float.

      perte = - moyenne_i  log( probs[i, y[i]] )

    y : vraie classe de chaque exemple, tableau (n,) d'entiers.
    Une probabilité inférieure à 1e-12 compte comme 1e-12 (jamais de log(0)).
    """
    n = y.shape[0]
    return float(-np.mean(np.log(np.maximum(probs[np.arange(n), y], 1e-12)))) # np.maximum works on arr not max

def backward(params, cache, y):
    """Rétropropagation : gradient de la perte moyenne par rapport à chaque
    paramètre. Renvoie une liste de couples (dW, db), de mêmes formes que params.

    Point de départ, à la couche de sortie :  delta = (probs - Y) / n
    (n : taille du lot, Y : encodage « one-hot » de y).

    Ne modifie ni cache ni params.
    """
    probs = cache["A"][-1]
    n = y.shape[0]
    Y = np.zeros_like(probs)
    Y[np.arange(n), y] = 1
    delta = (probs - Y)/n

    grads = [None]*len(params)
    for i in reversed(range(len(params))):
        W, _ = params[i]
        A_prev = cache["A"][i]
        grads[i] = (A_prev.T@delta, delta.sum(axis=0))
        if i > 0:
            delta = (delta@W.T)*(cache["Z"][i - 1] > 0)
    return grads

def train(params, X, y, lr, epochs, batch_size, rng, X_val=None, y_val=None):
    """Entraînement par descente de gradient stochastique : à chaque époque,
    une mise à jour des paramètres par lot. Ne modifie pas la liste params reçue.

    Lots imposés, pour des résultats comparables à ceux des tests :
      * ordre = rng.permutation(n), une fois par époque (seul usage de rng) ;
      * les lots sont les tranches successives de batch_size indices de ordre.

    Renvoie (params, history) :
      history["train_loss"] : perte sur tout (X, y) à la fin de chaque époque
      history["val_loss"]   : idem sur (X_val, y_val) ; vide si X_val est None
    """
    params = [(W.copy(), b.copy()) for W, b in params]
    history = {"train_loss": [], "val_loss": []}
    n = X.shape[0]

    for _ in range(epochs):
        ordre = rng.permutation(n)
        for debut in range(0, n, batch_size):
            lot = ordre[debut:debut + batch_size]
            _, cache = forward(params, X[lot])
            grads = backward(params, cache, y[lot])
            params = [(W - lr * dW, b - lr * db) for (W, b), (dW, db) in zip(params, grads)]

        history["train_loss"].append(cross_entropy(forward(params, X)[0], y))
        if X_val is not None:
            history["val_loss"].append(cross_entropy(forward(params, X_val)[0], y_val))

    return params, history


def predict(params, X):
    """Classe la plus probable pour chaque ligne de X. Tableau (n,) d'entiers."""
    probs, _ = forward(params, X)
    return np.argmax(probs, axis=1)
