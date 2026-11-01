"""LIME explanations for the Bank Nifty return model (explainable-AI layer).
Run:  python lime_explain.py same_day     or     python lime_explain.py next_day
Trains the XGBoost regressor (same settings as train_models.py), then uses LIME to
  1) explain individual test days (biggest up day, biggest down day, a typical day)
  2) aggregate |LIME weight| over many test days -> global feature ranking
Outputs go to figures/lime_*.png and lime_global_<mode>.csv"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lime.lime_tabular import LimeTabularExplainer
from data_utils import load, build_features, split

MODE = sys.argv[1] if len(sys.argv) > 1 else "same_day"
N_GLOBAL = 100                       # test days used for the global LIME ranking
SEED = 42

X = build_features(load(), MODE)
tr, va, te = split(X)
FEATS = [c for c in X.columns if c != "target"]
sc = StandardScaler().fit(tr[FEATS])
Xtr, Xva, Xte = (sc.transform(d[FEATS]).astype("float32") for d in (tr, va, te))
ytr, yva, yte = (d["target"].values.astype("float32") for d in (tr, va, te))

model = XGBRegressor(booster="gbtree", n_estimators=1000, learning_rate=0.05, max_depth=4,
                     min_child_weight=3, early_stopping_rounds=100, eval_metric="rmse",
                     random_state=SEED)
model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
pred = model.predict(Xte)
print(f"mode={MODE}  test RMSE={np.sqrt(np.mean((pred - yte) ** 2)):.4f}")

# LIME is fit on the (scaled) training data, so feature values read as z-scores
explainer = LimeTabularExplainer(Xtr, feature_names=FEATS, mode="regression",
                                 discretize_continuous=True, random_state=SEED)

# 1) individual explanations
picks = {"biggest_up_day": int(np.argmax(yte)),
         "biggest_down_day": int(np.argmin(yte)),
         "typical_day": int(np.argsort(np.abs(yte - np.median(yte)))[0])}
for name, i in picks.items():
    exp = explainer.explain_instance(Xte[i], model.predict, num_features=10, num_samples=5000)
    fig = exp.as_pyplot_figure()
    fig.set_size_inches(8, 4.5)
    plt.title(f"LIME - {name.replace('_', ' ')} ({te.index[i].date()}): "
              f"actual {yte[i]:.2f}%, predicted {pred[i]:.2f}%")
    plt.tight_layout(); plt.savefig(f"figures/lime_{MODE}_{name}.png"); plt.close()
    print(f"\n{name} {te.index[i].date()} actual {yte[i]:.2f} pred {pred[i]:.2f}")
    for f, w in exp.as_list():
        print(f"   {f:35s} {w:+.4f}")

# 2) global view: mean |weight| over evenly spaced test days
idx = np.linspace(0, len(Xte) - 1, N_GLOBAL).astype(int)
imp = pd.Series(0.0, index=FEATS)
for i in idx:
    exp = explainer.explain_instance(Xte[i], model.predict, num_features=len(FEATS),
                                     num_samples=2000)
    for fid, w in exp.as_map()[1]:
        imp[FEATS[fid]] += abs(w) / N_GLOBAL
imp = imp.sort_values(ascending=False)
imp.to_csv(f"lime_global_{MODE}.csv", header=["mean_abs_lime_weight"])
imp.head(12)[::-1].plot.barh(figsize=(7, 5), title=f"LIME global importance ({MODE})")
plt.xlabel("mean |LIME weight|"); plt.tight_layout()
plt.savefig(f"figures/lime_global_{MODE}.png"); plt.close()

xgb_imp = pd.Series(model.feature_importances_, FEATS)
cmp = pd.DataFrame({"LIME_rank": imp.rank(ascending=False),
                    "XGB_rank": xgb_imp.rank(ascending=False)}).sort_values("LIME_rank")
print("\nTop features, LIME vs XGBoost built-in importance (rank 1 = most important):")
print(cmp.head(10).astype(int).to_string())
