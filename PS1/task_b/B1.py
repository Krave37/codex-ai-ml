import os
import torch
from torch.utils.data import Dataset
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

training_data = datasets.MNIST(
    root="~/ml-projects/data",
    train=True,
    download=False,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.MNIST(
    root="~/ml-projects/data",
    train=False,
    download=False,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)
a = training_data.data.numpy()
b = test_data.data.numpy()
c = np.concatenate([a,b],axis=0)
X = c.reshape(70000,784)
X = X/255
A = training_data.targets.numpy()
B = test_data.targets.numpy()
y = np.concatenate([A,B],axis = 0)

if __name__ == "__main__":
    print(X.shape,X.dtype, X.min(),X.max(), y.shape)
    rng = np.random.default_rng(42)
    rando = rng.choice(70000, size = 20, replace = False)
    figure, axes = plt.subplots(4,5)
    U = X[rando]
    F = U.reshape(20,28,28)
    for k in range(20):
        axes.flat[k].imshow(F[k],cmap="gray")
        axes.flat[k].axis("off")
    figure.savefig(os.path.join(RESULTS, "B1_digits.png"))
