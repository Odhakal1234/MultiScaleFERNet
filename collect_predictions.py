"""Reload every saved checkpoint and save per-sample test predictions.

Usage: python scripts/collect_predictions.py   (after training; needs runs/kdef/*.pt)
"""
import sys, os, json, math
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.stats import binomtest, pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, models, metrics
from src.datasets import FERDataset, read_manifest, stratified_split
from src.prepare_data import processed_dir_for
from src.joint_dataset import MultiResFERDataset
from src.proposed_model import MultiScaleFERNet

torch.set_num_threads(os.cpu_count() or 4)
dev = torch.device("cpu")
proc = processed_dir_for("kdef")
rows = read_manifest(proc)
_, test = stratified_split(rows)
N = len(test)
RUNS = config.RUNS_DIR / "kdef"
DISTRESS = [config.LABEL_TO_IDX[e] for e in metrics.DISTRESS]

@torch.no_grad()
def cnn_softmax(res):
    m = models.BUILDERS[res]().to(dev)
    m.load_state_dict(torch.load(RUNS / f"{m.name}.pt", map_location=dev)); m.eval()
    dl = DataLoader(FERDataset(proc, res, test, train=False), batch_size=64, shuffle=False)
    S, Y = [], []
    for x, yy in dl:
        S.append(F.softmax(m(x.to(dev)), 1).numpy()); Y.append(yy.numpy())
    return np.concatenate(S), np.concatenate(Y)

@torch.no_grad()
def joint_preds(model):
    model.eval()
    dl = DataLoader(MultiResFERDataset(proc, test, train=False), batch_size=64, shuffle=False)
    P, Y = [], []
    for x48, x96, x192, yy in dl:
        P.append(model(x48.to(dev), x96.to(dev), x192.to(dev)).argmax(1).numpy()); Y.append(yy.numpy())
    return np.concatenate(P), np.concatenate(Y)

preds, y_ref = {}, None
for res in ["cnn1", "cnn2", "cnn3"]:
    S, Y = cnn_softmax(res)
    name = res.upper().replace("CNN", "CNN")
    preds[f"CNN{res[-1]}"] = S.argmax(1)
    if y_ref is None: y_ref = Y
    else: assert np.array_equal(Y, y_ref)
    globals()[f"S_{res}"] = S
preds["SumRule"] = (globals()["S_cnn1"] + globals()["S_cnn2"] + globals()["S_cnn3"]).argmax(1)
preds["ProductRule"] = (globals()["S_cnn1"] * globals()["S_cnn2"] * globals()["S_cnn3"]).argmax(1)

prop = MultiScaleFERNet(); prop.load_state_dict(torch.load(RUNS / "proposed" / "MultiScaleFERNet.pt", map_location=dev))
p_prop, y_joint = joint_preds(prop)
assert np.array_equal(y_joint, y_ref), "label order mismatch"
preds["Proposed"] = p_prop

ABL = {
    "no_branch48": dict(branches=("96", "192")),
    "no_branch96": dict(branches=("48", "192")),
    "no_branch192": dict(branches=("48", "96")),
    "no_residual_se": dict(tail_mode="plain"),
    "no_se": dict(tail_mode="residual"),
    "no_learned_fusion": dict(fusion_mode="mean"),
}
for name, kw in ABL.items():
    m = MultiScaleFERNet(**kw); m.load_state_dict(torch.load(RUNS / "full_ablation" / name / "model.pt", map_location=dev))
    preds[name], _ = joint_preds(m)

y = y_ref
print(f"N_test={N}")
summary = {}
for k, p in preds.items():
    r = metrics.full_report(y, p)
    summary[k] = {kk: round(float(v), 4) for kk, v in r.items()}
    print(f"{k:20s} acc={r['accuracy']*100:6.2f} F1={r['macro_f1']*100:6.2f} CSS={r['clinical_safety_score']:.4f} DR={r['distress_group_recall']:.4f}")

np.savez(ROOT / "results" / "per_sample_predictions.npz", y=y, **preds)
json.dump({"N": N, "summary": summary}, open(ROOT / "results" / "reloaded_metrics.json", "w"), indent=2)
