import os
import numpy as np
import matplotlib.pyplot as plt
from B1 import X as pixels
from pca import PtheCofA

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
X = np.load(os.path.join(RESULTS, "pca50.npy"))


def kmeans(data,k, max_iter = 1000, seed = 42):

    def Initialize(HAHA):
        rng  =  np.random.default_rng(seed)
        randoarr = rng.choice(70000, size = k, replace = False)
        first_centroid_arr = HAHA[randoarr]
        return first_centroid_arr

    def Cook_theList(data,centroid_arr):
        broadcasted = data[:,None,:]-centroid_arr[None,:,:]
        sum_final = ((broadcasted)**2).sum(axis =2)
        inprocess_J =  sum_final.min(axis = 1).sum()
        closest_list = sum_final.argmin(axis = 1)
        return closest_list, inprocess_J

    def Update(Cc):
        for idx in range(k):
            Cc[idx] = data[List == idx].mean(axis = 0)

    def Checker(oldie,newbie):
        if np.array_equal(oldie, newbie):
            ITSOVER = 1
            return ITSOVER
        else:
            ITAINTOVER = 0
            return ITAINTOVER

    Z = Initialize(data)
    for it in range(max_iter):
        List, J = Cook_theList(data, Z)
        C = np.empty((k,50))
        Update(C)
        if (Checker(Z,C) == 1):
            break
        Z = C
    return C, List, J


if __name__ == "__main__":
    C, List, J = kmeans(X,10)
    p = PtheCofA(pixels)
    p.ready(50)
    t = p.getFromScores(C)
    o = t.reshape(10,28,28)
    figure, a = plt.subplots(2,5)
    for i in range(10):
        a.flat[i].imshow(o[i],cmap="gray")
        a.flat[i].axis("off")
    figure.savefig(os.path.join(RESULTS, "kmeans-visual.png"))
