"""Sample 1024 surface points from each ModelNet10 mesh and cache them."""
import os, glob, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "ModelNet10")
CACHE = os.path.join(ROOT, "cache")
CLASSES = ["bathtub", "bed", "chair", "desk", "dresser", "monitor", "night_stand", "sofa", "table", "toilet"]

def read_off(path):
    with open(path, "rb") as f:
        first = f.readline().strip()
        if first != b"OFF":
            # some files start with a comment line before OFF
            while first and not first.startswith(b"OFF"):
                first = f.readline().strip()
        n, m, _ = map(int, f.readline().split())
        verts = np.array([list(map(float, f.readline().split())) for _ in range(n)], dtype=np.float64)
        faces = []
        for _ in range(m):
            parts = f.readline().split()
            k = int(parts[0])
            if k == 3:
                faces.append([int(parts[1]), int(parts[2]), int(parts[3])])
    return verts, np.array(faces, dtype=np.int64)

def sample_points(verts, faces, n=1024, rng=None):
    rng = rng or np.random.default_rng(0)
    tri = verts[faces]
    a = tri[:, 1] - tri[:, 0]; b = tri[:, 2] - tri[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    total = areas.sum()
    if total <= 0:
        return np.repeat(verts[:1], n, axis=0)
    idx = rng.choice(len(faces), size=n, p=areas / total)
    u = rng.random((n, 1)); v = rng.random((n, 1))
    flip = (u + v) > 1
    u[flip] = 1 - u[flip]; v[flip] = 1 - v[flip]
    t = tri[idx]
    pts = t[:, 0] + u * (t[:, 1] - t[:, 0]) + v * (t[:, 2] - t[:, 0])
    pts = pts - pts.mean(0)
    scale = np.linalg.norm(pts, axis=1).max()
    return pts / max(scale, 1e-9)

def build(split, n=1024, seed=0):
    files, labels = [], []
    for ci, c in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(DATA, c, split, "*.off"))):
            files.append(p); labels.append(ci)
    rng = np.random.default_rng(seed)
    pts = np.zeros((len(files), n, 3), dtype=np.float32)
    for i, p in enumerate(files):
        v, f = read_off(p)
        pts[i] = sample_points(v, f, n, rng)
        if i % 500 == 0:
            print(split, i, flush=True)
    return pts, np.array(labels, dtype=np.int64), files

def load(split, n=1024):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"{split}_{n}.npz")
    if os.path.exists(f):
        d = np.load(f, allow_pickle=True)
        return d["x"], d["y"], list(d["files"])
    x, y, files = build(split, n)
    np.savez_compressed(f, x=x, y=y, files=np.array(files))
    return x, y, files

if __name__ == "__main__":
    for s in ("train", "test"):
        x, y, f = load(s)
        print(s, x.shape, y.shape, "classes", np.bincount(y))
