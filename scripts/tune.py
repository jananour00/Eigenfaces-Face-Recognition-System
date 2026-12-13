"""Stage 7: grid search over PCA components x K x metric x preprocessing (validation only)."""
import json, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src import config
from src.backend.service import load_split
from src.evaluation.experiment import build_features, evaluate_config
from src.models.pca import PCAScratch

split = load_split()
rows = []
for prep in config.PREPROCESSING_GRID:
    feats = build_features(split, prep)
    pca = PCAScratch().fit(feats["train"])          # one SVD, reused for all n_components
    for n, k, metric in itertools.product(config.PCA_GRID, config.K_GRID, config.METRIC_GRID):
        r = evaluate_config(split, feats, pca, n, k, metric, on="val")
        rows.append(dict(preprocessing=prep, pca_components=n, k=k, metric=metric,
                         val_accuracy=r["accuracy"], val_eer=r["eer"], val_auc=r["auc"],
                         eer_threshold=r["eer_threshold"],
                         variance_kept=pca.variance_kept(n)))
df = pd.DataFrame(rows)
# Best = highest val accuracy, then lowest EER (open-set quality), then fewest components
df = df.sort_values(["val_accuracy", "val_eer", "pca_components", "k"],
                    ascending=[False, True, True, True]).reset_index(drop=True)
config.RESULTS_DIR.mkdir(exist_ok=True)
df.to_csv(config.RESULTS_DIR / "tuning_results.csv", index=False)
best = df.iloc[0]
cfg = {"pca_components": int(best.pca_components), "k": int(best.k),
       "metric": best.metric, "preprocessing": best.preprocessing}
(config.RESULTS_DIR / "best_config.json").write_text(json.dumps(cfg, indent=2))
print(df.head(10).to_string(index=False))
print("\nBest config:", cfg)
