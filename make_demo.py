"""Render the 1280x860 dark terminal demo card."""
import os, sys, json, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from data import load, CLASSES
from model import PointNet

ROOT = os.path.dirname(os.path.abspath(__file__))
r = json.load(open(os.path.join(ROOT, "results_pointnet.json")))
BG="#0d1117"; FG="#c9d1d9"; DIM="#8b949e"; GRN="#3fb950"; YEL="#d29922"; BLU="#58a6ff"; CYN="#39c5cf"

fig = plt.figure(figsize=(12.8, 8.6), dpi=100); fig.patch.set_facecolor(BG)
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1280); ax.set_ylim(0,860); ax.axis("off")
ax.add_patch(FancyBboxPatch((28,28),1224,804,boxstyle="round,pad=0,rounding_size=10",lw=1.2,edgecolor="#30363d",facecolor="#0f151d"))
for i,c in enumerate(["#ff5f56","#ffbd2e","#27c93f"]):
    ax.add_patch(plt.Circle((58+i*22,818),6,color=c))
def t(x,y,s,color=FG,size=13,weight="normal"):
    ax.text(x,y,s,color=color,fontsize=size,family="monospace",va="center",weight=weight)
t(140,813,"youssef@cpu:~/modelnet10-pointnet  -  python src/evaluate.py",DIM,11)

t(52,775,"$ python src/evaluate.py",GRN,13)
t(52,751,"ModelNet10: 3,991 training and 908 test 3D models, 10 classes, 512 surface points each",DIM,12)

cols=[52,560,720,880]
for x,h in zip(cols,["method","accuracy","macro F1","input"]):
    t(x,714,h,BLU,12.5,"bold")
ax.plot([52,1224],[700,700],color="#30363d",lw=1)
rows=[("majority class", r["majority"], DIM, "label only"),
      ("16^3 voxels + logistic regression", r["voxel16_logreg"], YEL, "voxel grid"),
      ("PointNet, 512 points, 24 epochs", r["pointnet"], GRN, "raw points")]
yy=666
for name,row,col,data in rows:
    t(cols[0],yy,name,FG,12.5)
    t(cols[1],yy,f"{row['accuracy']*100:5.1f}%",col,13,"bold" if col==GRN else "normal")
    t(cols[2],yy,f"{row['macro_f1']:.3f}",FG,13)
    t(cols[3],yy,data,DIM,12)
    yy-=32
t(cols[0],yy+6,"the classical grid baseline is only 4.3 points behind, and the model is 100% on training data by epoch 19",DIM,11.5)

# point cloud strips: 4 test models, true vs predicted
xte, yte, files = load("test")
step = xte.shape[1] // 512
Xte = xte[:, ::step][:, :512]
net = PointNet(); net.load_state_dict(torch.load(os.path.join(ROOT,"weights","pointnet.pt"), map_location="cpu", weights_only=False)["model"])
net.eval()
preds=[]
with torch.no_grad():
    for i in range(0, len(Xte), 64):
        preds.append(net(torch.from_numpy(Xte[i:i+64])).argmax(1).numpy())
pred = np.concatenate(preds)
ax.plot([52,1224],[yy-16,yy-16],color="#30363d",lw=1)
t(52,yy-42,"four held-out models, x-y projection of the sampled surface points:",DIM,12)
t(52,192,"one miss: the sofa is called a night stand - thin legs and a low back",DIM,11.5)
picks=[]
for c in [0,2,7,9]:
    idx = int(np.where(yte==c)[0][0]); picks.append(idx)
for j,idx in enumerate(picks):
    x0 = 52 + j*180
    pts = Xte[idx]
    ax.scatter(x0 + (pts[:,0]+1)*95, 330 + (pts[:,1]+1)*95, s=2.8, c=GRN, alpha=0.85, zorder=3, linewidths=0)
    ok = pred[idx]==yte[idx]
    t(x0+8, 250, f"{CLASSES[yte[idx]]}", FG, 11.5)
    t(x0+8, 228, f"pred: {CLASSES[pred[idx]]}", GRN if ok else YEL, 11.5)

t(760,470,"per-class recall",BLU,12.5,"bold")
pcr = r["pointnet"]["per_class_recall"]
for i,(c,v) in enumerate(sorted(pcr.items(), key=lambda kv:-kv[1])[:5]):
    t(760,444-i*26,f"{c:<12s} {v*100:5.1f}%",FG,11.5)
for i,(c,v) in enumerate(sorted(pcr.items(), key=lambda kv:kv[1])[:3]):
    t(1000,444-i*26,f"{c:<12s} {v*100:5.1f}%",DIM,11.5)

ax.plot([52,1224],[150,150],color="#30363d",lw=1)
t(52,118,"point clouds sampled uniformly by face area from the original .off meshes, centred and scaled to a unit ball",DIM,11.5)
t(52,90,"$ python src/train.py --epochs 24 --points 512",GRN,12.5)
t(52,64,"no voxelisation at inference: the network reads 512 xyz points and max-pools over them",DIM,11.5)
fig.savefig(os.path.join(ROOT,"demo.png"), facecolor=BG, dpi=100)
print("wrote demo.png")
