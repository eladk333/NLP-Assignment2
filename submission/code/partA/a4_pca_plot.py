import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import gensim.downloader as dl
from sklearn import decomposition
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

model = dl.load("word2vec-google-news-300")

words = model.index_to_key[1:5000]
words = [w for w in words if w.endswith("ed") or w.endswith("ing")]
X = np.array([model[w] for w in words])
is_ed = np.array([w.endswith("ed") for w in words])
print(f"RES words kept: {len(words)}  (ed: {is_ed.sum()}, ing: {(~is_ed).sum()}), matrix {X.shape}")

pca = decomposition.PCA(n_components=2)
pca.fit(X)
Z = pca.transform(X)
print(f"RES Z shape {Z.shape}; explained variance ratio PC1={pca.explained_variance_ratio_[0]:.3f} PC2={pca.explained_variance_ratio_[1]:.3f} total={pca.explained_variance_ratio_.sum():.3f}")

plt.figure(figsize=(9, 7))
plt.scatter(Z[is_ed, 0], Z[is_ed, 1], c="blue", s=14, alpha=0.7, label="ends with 'ed'")
plt.scatter(Z[~is_ed, 0], Z[~is_ed, 1], c="green", s=14, alpha=0.7, label="ends with 'ing'")
plt.xlabel("PC 1"); plt.ylabel("PC 2")
plt.title("PCA of word2vec vectors: words ending with 'ed' vs 'ing' (708 words)")
plt.legend()
plt.tight_layout()
plt.savefig("a4_pca_plot.png", dpi=200)

# numbers for the discussion: how separable are the classes?
y = is_ed.astype(int)
print(f"RES majority-class baseline: {max(y.mean(), 1 - y.mean()):.3f}")
for name, M in [("2-D PCA", Z), ("full 300-D", X)]:
    acc = cross_val_score(LogisticRegression(max_iter=2000), M, y, cv=5).mean()
    print(f"RES 5-fold logistic-regression accuracy ({name}): {acc:.3f}")
print(f"RES class means in PCA space: ed=({Z[is_ed,0].mean():.2f},{Z[is_ed,1].mean():.2f}) ing=({Z[~is_ed,0].mean():.2f},{Z[~is_ed,1].mean():.2f})")
print(f"RES overall std in PCA space: PC1={Z[:,0].std():.2f} PC2={Z[:,1].std():.2f}")
# a few example words from each corner of the plot
def corner(mask_name, order, k=8):
    idx = order[:k]; print(f"RES {mask_name}: " + ", ".join(f"{words[i]}({'ed' if is_ed[i] else 'ing'})" for i in idx))
corner("lowest PC1", np.argsort(Z[:, 0]))
corner("highest PC1", np.argsort(-Z[:, 0]))
corner("lowest PC2", np.argsort(Z[:, 1]))
corner("highest PC2", np.argsort(-Z[:, 1]))
