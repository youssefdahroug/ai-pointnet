"""Classical baselines for the same split: majority class and a linear model
on 16x16x16 voxel occupancy grids."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

def majority(x_tr, y_tr, x_te, y_te):
    cls = np.bincount(y_tr).argmax()
    pred = np.full(len(y_te), cls)
    return {"accuracy": float(accuracy_score(y_te, pred)),
            "macro_f1": float(f1_score(y_te, pred, average="macro"))}

def voxelize(points, res=16):
    """points: (N, P, 3) in [-1, 1] -> (N, res^3) occupancy."""
    idx = np.clip(((points + 1) / 2 * res).astype(np.int32), 0, res - 1)
    out = np.zeros((len(points), res ** 3), dtype=np.float32)
    flat = (idx[:, :, 0] * res * res + idx[:, :, 1] * res + idx[:, :, 2])
    for i in range(len(points)):
        out[i, np.unique(flat[i])] = 1.0
    return out

def voxel_logreg(x_tr, y_tr, x_te, y_te, res=16):
    Ftr = voxelize(x_tr, res); Fte = voxelize(x_te, res)
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=2000, C=1.0, multi_class="multinomial")
    clf.fit(sc.transform(Ftr), y_tr)
    pred = clf.predict(sc.transform(Fte))
    return {"accuracy": float(accuracy_score(y_te, pred)),
            "macro_f1": float(f1_score(y_te, pred, average="macro"))}
