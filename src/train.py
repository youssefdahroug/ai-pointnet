"""Train PointNet on ModelNet10; checkpointed so it can run in short slices."""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import PointNet
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def augment(x, rng):
    """Random rotation about z, anisotropic scale, jitter - applied per batch."""
    b = x.shape[0]
    theta = torch.from_numpy(rng.uniform(-np.pi, np.pi, b).astype(np.float32))
    c, s = torch.cos(theta), torch.sin(theta)
    R = torch.zeros(b, 3, 3)
    R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c; R[:, 2, 2] = 1
    x = torch.einsum("bij,bnj->bni", R, x)
    scale = torch.from_numpy(rng.uniform(0.9, 1.1, (b, 1, 3)).astype(np.float32))
    x = x * scale
    x = x + torch.from_numpy(rng.normal(0, 0.01, x.shape).astype(np.float32))
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seconds", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--points", type=int, default=512)
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "pointnet.pt"))
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    x, y, _ = load("train")
    if a.points and a.points < x.shape[1]:
        step = x.shape[1] // a.points
        x = x[:, ::step][:, :a.points]
    X = torch.from_numpy(x.copy()); Y = torch.from_numpy(y)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    net = PointNet(); opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(8, a.epochs // 2), gamma=0.3)
    start = 0
    if os.path.exists(a.out):
        ck = torch.load(a.out, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); start = ck["epoch"] + 1
        print("resumed at epoch", start)
    t0 = time.time(); n = len(X)
    for ep in range(start, a.epochs):
        net.train()
        order = torch.randperm(n).numpy()
        tot = cor = 0; ls = 0.0
        for i in range(0, n, a.bs):
            idx = order[i:i + a.bs]
            if len(idx) < 2:
                continue
            xb = augment(X[idx], rng); yb = Y[idx]
            logits = net(xb); loss = nn.functional.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            ls += float(loss.detach()) * len(idx); cor += int((logits.argmax(1) == yb).sum()); tot += len(idx)
        sched.step()
        print(f"epoch {ep} loss {ls/tot:.3f} train_acc {cor/tot:.3f} elapsed {time.time()-t0:.0f}s", flush=True)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep}, a.out)
        if a.seconds and time.time() - t0 > a.seconds:
            print("time budget hit at epoch", ep)
            return
    print("saved", a.out)

if __name__ == "__main__":
    main()
