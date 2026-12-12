# 3D shape classification from point clouds on ModelNet10

Ten furniture classes recognised from 512 raw xyz points per model. No voxel grid, no
multi-view renders: the network reads coordinates and max-pools over them.

![demo](demo.png)

## Results

Official ModelNet10 split: 3,991 training models, 908 test models, 10 classes.

| method | accuracy | macro F1 | input |
|---|---|---|---|
| majority class | 11.0% | 0.020 | label only |
| 16^3 voxels + logistic regression | 83.6% | 0.832 | occupancy grid |
| **PointNet, 512 points, 24 epochs** | **87.9%** | **0.874** | raw points |

Per-class recall of the network: chair 100%, sofa 97%, monitor 95%, toilet 94%, bed 92%,
night stand 83%, bathtub 80%, table 86%, desk 74%, dresser 69%.

Two things worth saying out loud. A plain voxel grid with a linear model is only 4.3 points
behind, so most of this task is solved by "where is the mass", not by learned geometry. And
the network is at 100% on training data by epoch 19, which means the 87.9% is a converged,
overfitting model, not a lucky checkpoint.

## Data

[ModelNet10](https://modelnet.cs.princeton.edu/): 4,899 CAD models in 10 classes, 473 MB,
no login. Each `.off` mesh is turned into 1,024 points sampled uniformly by face area,
centred and scaled to a unit ball (`src/data.py`); training and evaluation use every other
point, i.e. 512.

```bash
curl -LO http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip && unzip -q ModelNet10.zip
python src/data.py            # samples and caches the point clouds (~1 min)
```

## Run it

```bash
pip install -r requirements.txt
python src/data.py
python src/train.py --epochs 24 --points 512     # ~12 min on 1 CPU core, checkpointed per epoch
python src/evaluate.py                           # writes results_pointnet.json
python src/predict.py --index 0                  # top-3 classes for one test model
python make_demo.py                              # renders demo.png
```

## Files

```
src/data.py       .off parsing, area-weighted surface sampling, 512/1024-point cache
src/model.py      PointNet: shared per-point MLPs, global max pool, MLP head
src/train.py      training with rotation / scale / jitter augmentation, per-epoch checkpoints
src/baselines.py  majority class and 16^3 voxel + logistic regression
src/evaluate.py   accuracy, macro F1 and per-class recall on the official test split
src/predict.py    top-3 classes for one test model
make_demo.py      renders demo.png from results_pointnet.json
```

## Notes

- This is PointNet without the input and feature transform networks, which is why it lands at
  87.9% rather than the ~91% in the paper. That is a deliberate trade for CPU time.
- Augmentation is random rotation about the vertical axis, ±10% anisotropic scale and 0.01
  jitter. ModelNet10 models are all upright, so the rotation is the only one that matters.
- The class split is uneven (106 bathtubs, 889 chairs), so macro F1 is reported next to
  accuracy; they agree to within half a point.
