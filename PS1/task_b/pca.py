import os
from B1 import X,y
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


class PtheCofA:
    def __init__(self, thearray):
        self.thearray = thearray
        self.mean = 0
        self.useful_V_t = 0
        self.variance_arr = 0
        self.ratio_var = 0
        self.scores = 0

    def ready(self,howmuchtoslice = 50, axis_of_data=0):
        self.mean = self.thearray.mean(axis=axis_of_data)
        shifted = self.thearray-self.mean
        useless, s, V_t = np.linalg.svd(shifted, full_matrices=False)
        self.useful_V_t = V_t[:howmuchtoslice]
        self.variance_arr = s[:howmuchtoslice]**2/(self.thearray.shape[axis_of_data] - 1)
        dummy = (s**2/(self.thearray.shape[axis_of_data]-1))
        self.ratio_var = self.variance_arr/dummy.sum()

    def getScores(self,arraytobescored = None):
        if arraytobescored is None:
            arraytobescored = self.thearray
        shifted = arraytobescored -self.mean
        if (arraytobescored is self.thearray):
            self.scores = shifted @ self.useful_V_t.T
            return self.scores
        return shifted @  self.useful_V_t.T

    def getFromScores(self,scorelist = None):
        if scorelist is None:
            scorelist = self.scores
        return (scorelist @ self.useful_V_t)+self.mean


if __name__ == "__main__":
    k = 50
    mine = PtheCofA(X)
    mine.ready(k)
    Z = mine.getScores()
    print(f"variance kept by {k} PCs: {mine.ratio_var.sum():.3f}")
    np.save(os.path.join(RESULTS, "pca50.npy"), Z)
    np.save(os.path.join(RESULTS, "pca2.npy"), Z[:, :2])
    print("saved results/pca50.npy and results/pca2.npy")
