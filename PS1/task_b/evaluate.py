import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, normalized_mutual_info_score, adjusted_rand_score
from kmeans import kmeans
from B1 import y

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
X = np.load(os.path.join(RESULTS, "pca50.npy"))

Ks = np.arange(2, 16)
J_path = os.path.join(RESULTS, "elbow-J-array.npy")
if os.path.exists(J_path):
    J = np.load(J_path)
else:
    J = np.empty(len(Ks))
    for n, K in enumerate(Ks):
        C, List, J[n] = kmeans(X, K)
    np.save(J_path, J)

fig, ax = plt.subplots()
ax.plot(Ks, J, marker="o")
ax.set_xlabel("K (number of clusters)")
ax.set_ylabel("J (inertia)")
ax.set_title("Elbow: k-means on PCA-50 features")
ax.set_xticks(Ks)
fig.savefig(os.path.join(RESULTS, "B4_elbow.png"), dpi=150, bbox_inches="tight")

lab_path = os.path.join(RESULTS, "kmeans10_labels.npy")
if os.path.exists(lab_path):
    labels = np.load(lab_path)
else:
    C, labels, J10 = kmeans(X, 10)
    np.save(lab_path, labels)

sil = silhouette_score(X, labels, sample_size=10000, random_state=0)
nmi = normalized_mutual_info_score(y, labels)
ari = adjusted_rand_score(y, labels)
print(f"silhouette: {sil:.3f}")
print(f"NMI:        {nmi:.3f}")
print(f"ARI:        {ari:.3f}")

table = np.zeros((10, 10), dtype=int)
np.add.at(table, (labels, y), 1)
print("\ncluster | digits 0..9                                        | majority")
for c in range(10):
    row = " ".join(f"{n:5d}" for n in table[c])
    print(f"{c:7d} | {row} | {table[c].argmax()}")

acc = table.max(axis=1).sum() / len(y)
print(f"\nmajority-mapped accuracy: {acc:.3f}")
print("digits with no cluster of their own:", sorted(set(range(10)) - set(table.argmax(axis=1))))

P2 = np.load(os.path.join(RESULTS, "pca2.npy"))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
sc1 = ax1.scatter(P2[:, 0], P2[:, 1], c=labels, cmap="tab10", s=1, alpha=0.4)
sc2 = ax2.scatter(P2[:, 0], P2[:, 1], c=y, cmap="tab10", s=1, alpha=0.4)
ax1.set_title("coloured by k-means cluster")
ax2.set_title("coloured by true digit")
for a in (ax1, ax2):
    a.set_xlabel("PC1")
    a.set_ylabel("PC2")
h, n = sc1.legend_elements()
ax1.legend(h, n, title="cluster", fontsize=8, markerscale=1.5)
h, n = sc2.legend_elements()
ax2.legend(h, n, title="digit", fontsize=8, markerscale=1.5)
fig.savefig(os.path.join(RESULTS, "B5_pca_scatter.png"), dpi=150, bbox_inches="tight")
print("\nsaved B4_elbow.png and B5_pca_scatter.png")
