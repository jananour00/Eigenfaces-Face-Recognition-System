"""Stages 6, 8, 9: ROC/EER, confusion matrix + error analysis, preprocessing comparison (TEST set)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src import config
from src.backend.service import load_split, best_config
from src.evaluation.experiment import build_features, evaluate_config
from src.evaluation.metrics import roc_auc, far_frr_curve, open_set_report
from src.models.pca import PCAScratch
from src.models.recognizer import EigenfacesRecognizer

out = config.RESULTS_DIR; out.mkdir(exist_ok=True)
split, cfg = load_split(), best_config()
print("Config:", cfg)

# --- final model, threshold calibrated on VALIDATION data only
model = EigenfacesRecognizer(cfg["pca_components"], cfg["k"], cfg["metric"], cfg["preprocessing"])
model.fit(split.x_train, split.y_train)
thr = model.calibrate_threshold(split.x_val_known, split.x_val_unknown)
pred, d_known = model.nearest_distances(split.x_test_known)
_, d_unk = model.nearest_distances(split.x_test_unknown)
report = open_set_report(pred, d_known, split.y_test_known, d_unk, thr)
f, a, auc = roc_auc(d_known, d_unk)
report.update(threshold=float(thr), test_auc=auc, config=cfg)
(out / "test_metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

# --- ROC + FAR/FRR
t, far, frr = far_frr_curve(d_known, d_unk)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(f, a); ax[0].plot([0, 1], [0, 1], "--", c="gray")
ax[0].set(title=f"ROC (AUC={auc:.3f})", xlabel="FAR", ylabel="TAR")
ax[1].plot(t, far, label="FAR"); ax[1].plot(t, frr, label="FRR")
ax[1].axvline(thr, ls="--", c="k", label=f"threshold={thr:.3f}")
ax[1].set(title="FAR / FRR vs threshold", xlabel="distance threshold"); ax[1].legend()
plt.tight_layout(); plt.savefig(out / "roc_far_frr.png", dpi=130); plt.close()

# --- confusion matrix (known test images)
labels = sorted(set(split.y_test_known))
cm = confusion_matrix(split.y_test_known, pred, labels=labels)
plt.figure(figsize=(11, 9))
sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels, cbar=False)
plt.title("Confusion matrix (known people, test set)"); plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=130); plt.close()

# --- error analysis: misidentified / rejected known faces + accepted unknown faces
errs = []
for i, (p, d, y) in enumerate(zip(pred, d_known, split.y_test_known)):
    if p != y: errs.append(("Misidentified", split.x_test_known[i], f"true {y} -> pred {p}\nd={d:.3f}"))
    elif d > thr: errs.append(("Falsely rejected", split.x_test_known[i], f"true {y}\nd={d:.3f}>thr"))
for i, d in enumerate(d_unk):
    if d <= thr: errs.append(("Unknown accepted", split.x_test_unknown[i], f"unknown {split.y_test_unknown[i]}\nd={d:.3f}"))
pd.DataFrame([(e[0], e[2].replace("\n", " ")) for e in errs], columns=["type", "detail"]).to_csv(out / "errors.csv", index=False)
if errs:
    n = min(len(errs), 12); cols = 6; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.9 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax in axs: ax.axis("off")
    for ax, (kind, im, txt) in zip(axs, errs[:n]):
        ax.imshow(im, cmap="gray"); ax.set_title(f"{kind}\n{txt}", fontsize=7)
    plt.tight_layout(); plt.savefig(out / "error_examples.png", dpi=130); plt.close()
print(f"Errors found: {len(errs)}")

# --- preprocessing comparison (same PCA/K/metric, threshold from validation)
rows = []
for prep in config.PREPROCESSING_GRID:
    feats = build_features(split, prep); pca = PCAScratch().fit(feats["train"])
    v = evaluate_config(split, feats, pca, cfg["pca_components"], cfg["k"], cfg["metric"], on="val")
    te = evaluate_config(split, feats, pca, cfg["pca_components"], cfg["k"], cfg["metric"], on="test")
    r = open_set_report(te["pred"], te["d_known"], split.y_test_known, te["d_unknown"], v["eer_threshold"])
    rows.append(dict(preprocessing=prep, val_accuracy=v["accuracy"], val_eer=v["eer"],
                     test_accuracy=te["accuracy"], test_eer=te["eer"], test_auc=te["auc"],
                     test_FAR=r["unknown_falsely_accepted (FAR)"], test_FRR=r["known_falsely_rejected (FRR)"]))
cmp = pd.DataFrame(rows); cmp.to_csv(out / "preprocessing_comparison.csv", index=False)
print(cmp.round(4).to_string(index=False))
cmp.set_index("preprocessing")[["test_accuracy", "test_auc"]].plot.bar(figsize=(8, 4), ylim=(0.5, 1.02), rot=15)
plt.title("Preprocessing comparison (test)"); plt.tight_layout(); plt.savefig(out / "preprocessing_comparison.png", dpi=130)
