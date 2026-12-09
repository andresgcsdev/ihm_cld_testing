import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":

    SEED = 5
    SPLITS = 5
    N_BINS = 4
    CLUSTER_STD = (0.3, 0.5, 0.6, 0.7, 0.8, 1.0)
    GRAPH_PATH = "./db/model_macroF1_results/img"
    POLY_DEG = 3  # degree of the trend polynomial
    os.makedirs(GRAPH_PATH, exist_ok=True)  # create the img folder if it doesn't exist

    for std in CLUSTER_STD:
        # ---------- load data ----------
        df = pd.read_csv(f"./db/datasets/IHM/DB-{std}-ihm.csv")
        X = df[["x", "y"]].to_numpy()          # features only (ihm is NOT in here)
        y = df["target"].to_numpy()            # real labels
        ihm = df["ihm"].to_numpy()             # hardness per instance, used only to build folds / pick removals
        n = len(ihm)                           # total number of instances

        # ---------- build the folds ONCE, on the full dataset ----------
        ihm_bin = pd.qcut(ihm, q=N_BINS, labels=False, duplicates="drop").astype(int)  # hardness -> group 0..3
        y_codes = pd.factorize(y)[0]                                                   # labels -> integers 0..C-1
        strat_key = y_codes * (ihm_bin.max() + 1) + ihm_bin                            # one key per (class, bin) pair

        _, counts = np.unique(strat_key, return_counts=True)                           # size of each (class, bin) cell
        assert counts.min() >= SPLITS, f"sparsest cell has {counts.min()} samples"     # each cell must fit in every fold

        skf = StratifiedKFold(n_splits=SPLITS, shuffle=True, random_state=SEED)
        folds = list(skf.split(X, strat_key))  # list of (train_idx, test_idx), indices into the FULL dataset
                                           # these never change below, so scores are comparable across i

        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))

        # easiest -> hardest ranking of the whole dataset (stable sort: ties broken by row order)
        rank = np.argsort(ihm, kind="stable")

        all_scores = {}                        # i -> array with one f1 per fold

        for i in range(11):                     # 0%, 10%, ..., 50% of the dataset removed from training

        # ---------- choose what to remove (global, from the original set) ----------
            n_remove = round(n * i * 0.05)                  # how many instances correspond to i*5%
            removed = rank[n - n_remove:]                   # the n_remove hardest ones (empty slice when i=0)
            is_removed = np.zeros(n, dtype=bool)            # boolean mask over the full dataset
            is_removed[removed] = True                      # True = this instance is banned from training

            fold_scores = []
            for train_idx, test_idx in folds:
            # drop banned instances from this fold's TRAIN indices only
                train_kept = train_idx[~is_removed[train_idx]]

            # sanity check: the SVM needs every class to still be present in training
                assert len(np.unique(y[train_kept])) == len(np.unique(y)), f"i={i}: a class vanished from a train split"

                m = clone(model)                            # fresh, unfitted copy of the pipeline
                m.fit(X[train_kept], y[train_kept])         # scaler + SVM fit on the reduced training data
                y_pred = m.predict(X[test_idx])             # test fold is untouched: hard instances included
                fold_scores.append(f1_score(y[test_idx], y_pred, average="macro"))

            all_scores[i] = np.array(fold_scores)

        # ---------- bar chart for this std ----------
        labels = [f"{i * 5}%" for i in range(11)]  # x tick labels: % of hardest instances removed
        means = np.array([all_scores[i].mean() * 100 for i in range(11)])  # mean macro F1 over the folds, in %

        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.bar(labels, means,
                      alpha=0.75)  # one bar per removal level (slightly transparent so the curve is visible)
        ax.bar_label(bars, fmt="%.2f", padding=2)  # exact value above each bar, 2 decimals since differences are small

        # zoomed y-axis: fit the range of the data instead of 0-100
        lo, hi = means.min(), means.max()
        pad = max((hi - lo) * 0.3, 0.5)  # breathing room, at least 0.5 points
        ax.set_ylim(max(0, lo - pad), min(100, hi + pad))  # never go outside 0-100

        # polynomial trend over the bar means
        x = np.arange(11)  # bar positions are 0..10
        coefs = np.polyfit(x, means, deg=POLY_DEG)  # least-squares polynomial fit
        x_dense = np.linspace(0, 10, 200)  # fine grid so the curve looks smooth
        ax.plot(x_dense, np.polyval(coefs, x_dense), color="crimson", linewidth=2,
                label=f"polynomial fit (degree {POLY_DEG})")  # evaluate the polynomial on the grid and draw it

        ax.set_xlabel("% of hardest instances removed from training")
        ax.set_ylabel("Mean macro F1 across folds (%)")
        ax.set_title(f"SVM (RBF), cluster std = {std}")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(f"{GRAPH_PATH}/modelf1_{std}.png", dpi=150)
        plt.close(fig)