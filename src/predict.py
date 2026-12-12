"""Classify one test model and print the top-3 classes."""
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load, CLASSES
from model import PointNet
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--points", type=int, default=512)
    a = ap.parse_args()
    x, y, files = load("test")
    step = x.shape[1] // a.points
    p = x[a.index:a.index + 1, ::step][:, :a.points].copy()
    net = PointNet()
    net.load_state_dict(torch.load(os.path.join(ROOT, "weights", "pointnet.pt"), map_location="cpu", weights_only=False)["model"])
    net.eval()
    with torch.no_grad():
        logits = net(torch.from_numpy(p))[0]
        probs = torch.softmax(logits, 0).numpy()
    order = np.argsort(-probs)[:3]
    print(os.path.basename(files[a.index]), "| true class:", CLASSES[y[a.index]])
    for i in order:
        print(f"  {CLASSES[i]:<12s} {probs[i]*100:5.1f}%")

if __name__ == "__main__":
    main()
