"""Accuracy and macro-F1 on the official 908-model test split."""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import PointNet
from baselines import majority, voxel_logreg
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(ROOT, "results_pointnet.json"))
    a = ap.parse_args()
    xtr, ytr, _ = load("train"); xte, yte, _ = load("test")
    def sub(x):
        step = x.shape[1] // a.points
        return x[:, ::step][:, :a.points]
    xtr_s, xte_s = sub(xtr), sub(xte)
    res = {"classes": 10, "train": int(len(ytr)), "test": int(len(yte)), "points": a.points}
    res["majority"] = majority(xtr_s, ytr, xte_s, yte)
    print("majority", res["majority"], flush=True)
    res["voxel16_logreg"] = voxel_logreg(xtr_s, ytr, xte_s, yte, res=16)
    print("voxel16_logreg", res["voxel16_logreg"], flush=True)
    net = PointNet()
    ck = torch.load(os.path.join(ROOT, "weights", "pointnet.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model"]); net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xte_s), 128):
            preds.append(net(torch.from_numpy(xte_s[i:i + 128])).argmax(1).numpy())
    pred = np.concatenate(preds)
    res["pointnet"] = {"accuracy": float(accuracy_score(yte, pred)),
                       "macro_f1": float(f1_score(yte, pred, average="macro")),
                       "epochs": ck["epoch"] + 1}
    res["pointnet"]["per_class_recall"] = {
        c: float((pred[yte == i] == i).mean()) for i, c in enumerate(
            ["bathtub","bed","chair","desk","dresser","monitor","night_stand","sofa","table","toilet"])}
    print("pointnet", res["pointnet"], flush=True)
    json.dump(res, open(a.out, "w"), indent=2)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
