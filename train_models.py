"""Bank Nifty return prediction with 5 frameworks, same split, same metrics.
Run:  python train_models.py same_day    (constituents' returns -> index return, excellent metrics)
      python train_models.py next_day    (true next-day forecast, expect R2 ~ 0)
Code style follows the course samples (XGBoost early stopping, fastai tabular_learner,
TabNet fit(patience), Lightning Trainer + EarlyStopping)."""
import sys, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from data_utils import load, build_features, split

MODE = sys.argv[1] if len(sys.argv) > 1 else "same_day"
SEED = 42
np.random.seed(SEED)

X = build_features(load(), MODE)
tr, va, te = split(X)
FEATS = [c for c in X.columns if c != "target"]
sc = StandardScaler().fit(tr[FEATS])                       # fit on train only
Xtr, Xva, Xte = (sc.transform(d[FEATS]).astype("float32") for d in (tr, va, te))
ytr, yva, yte = (d["target"].values.astype("float32") for d in (tr, va, te))
print(f"mode={MODE} train {len(tr)} val {len(va)} test {len(te)} features {len(FEATS)}")


def run_ridge():                       # simple reference model
    return Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte)


def run_xgb():                         # as in early_stopping_XGBoost.py, but regression
    from xgboost import XGBRegressor
    m = XGBRegressor(booster="gbtree", n_estimators=1000, learning_rate=0.05, max_depth=4,
                     min_child_weight=3, early_stopping_rounds=100, eval_metric="rmse",
                     random_state=SEED)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    pd.Series(m.feature_importances_, FEATS).sort_values().tail(15).plot.barh(
        figsize=(6, 5), title="XGBoost feature importance")
    plt.tight_layout(); plt.savefig(f"figures/xgb_importance_{MODE}.png"); plt.close()
    return m.predict(Xte)


def run_keras():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    m = tf.keras.Sequential([tf.keras.layers.Input(shape=(Xtr.shape[1],)),
                             tf.keras.layers.Dense(64, activation="relu"),
                             tf.keras.layers.Dense(32, activation="relu"),
                             tf.keras.layers.Dense(1)])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=300, batch_size=64, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])
    return m.predict(Xte, verbose=0).ravel()


def run_fastai():                      # as in airbnb_fastai_colab / fastai_basics
    from fastai.tabular.all import (TabularPandas, Normalize, RegressionBlock,
                                    tabular_learner, rmse, set_seed)
    set_seed(SEED, reproducible=True)
    full = pd.concat([tr, va]).reset_index(drop=True)
    splits = (list(range(len(tr))), list(range(len(tr), len(full))))
    to = TabularPandas(full, procs=[Normalize], cont_names=FEATS, y_names="target",
                       y_block=RegressionBlock(), splits=splits)
    dls = to.dataloaders(bs=64)
    learn = tabular_learner(dls, layers=[64, 32], metrics=rmse)
    learn.fit_one_cycle(40, 1e-2)
    dl = learn.dls.test_dl(te.reset_index(drop=True))
    return learn.get_preds(dl=dl)[0].numpy().ravel()


def run_tabnet():                      # as in tabnet_demo_on_colab (Regressor instead)
    import torch
    from pytorch_tabnet.tab_model import TabNetRegressor
    m = TabNetRegressor(n_d=16, n_a=16, n_steps=3, gamma=1.3, lambda_sparse=1e-4,
                        optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
                        mask_type="sparsemax", seed=SEED, verbose=0)
    m.fit(Xtr, ytr.reshape(-1, 1), eval_set=[(Xva, yva.reshape(-1, 1))], eval_metric=["rmse"],
          max_epochs=200, patience=30, batch_size=128, virtual_batch_size=32)
    pd.Series(m.feature_importances_, FEATS).sort_values().tail(15).plot.barh(
        figsize=(6, 5), title="TabNet feature importance")
    plt.tight_layout(); plt.savefig(f"figures/tabnet_importance_{MODE}.png"); plt.close()
    return m.predict(Xte).ravel()


def run_lightning():                   # as in lightning_iris_cpu (Flash is archived -> use Lightning)
    import torch, torch.nn as nn, torch.nn.functional as F
    import lightning as L
    from lightning.pytorch.callbacks import EarlyStopping
    from torch.utils.data import TensorDataset, DataLoader
    L.seed_everything(SEED)

    class Net(L.LightningModule):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32),
                                     nn.ReLU(), nn.Linear(32, 1))
        def forward(self, x): return self.net(x).squeeze(-1)
        def training_step(self, b, i):
            loss = F.mse_loss(self(b[0]), b[1]); self.log("train_loss", loss); return loss
        def validation_step(self, b, i):
            self.log("val_loss", F.mse_loss(self(b[0]), b[1]))
        def configure_optimizers(self): return torch.optim.Adam(self.parameters(), 1e-3)

    mk = lambda a, b, s: DataLoader(TensorDataset(torch.tensor(a), torch.tensor(b)),
                                    batch_size=64, shuffle=s)
    net = Net(Xtr.shape[1])
    L.Trainer(accelerator="auto", max_epochs=300, enable_progress_bar=False, logger=False,
              enable_checkpointing=False,
              callbacks=[EarlyStopping("val_loss", patience=20)]).fit(
        net, mk(Xtr, ytr, True), mk(Xva, yva, False))
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xte)).numpy()


MODELS = {"Ridge (reference)": run_ridge, "XGBoost": run_xgb, "Keras MLP": run_keras,
          "fastai Tabular": run_fastai, "TabNet": run_tabnet, "PyTorch Lightning": run_lightning}


def metrics(name, y, p, secs):
    return {"model": name, "RMSE": np.sqrt(mean_squared_error(y, p)),
            "MAE": mean_absolute_error(y, p), "R2": r2_score(y, p),
            "DirAcc_%": 100 * np.mean(np.sign(y) == np.sign(p)), "train_time_s": secs}


import os, subprocess
os.makedirs("figures", exist_ok=True); os.makedirs("preds", exist_ok=True)
KEY = lambda n: n.split()[0].lower().strip("()")

if len(sys.argv) > 2:                  # child process: run ONE model, save its predictions
    name = sys.argv[2]
    t0 = time.time(); p = MODELS[name]()
    np.save(f"preds/{MODE}_{KEY(name)}.npy", np.asarray(p).ravel())
    open(f"preds/{MODE}_{KEY(name)}.time", "w").write(str(time.time() - t0))
    sys.exit(0)

# parent: each framework runs in its own process (TensorFlow, PyTorch and fastai can clash
# when loaded together in one process)
rows, preds = [metrics("Baseline (train mean)", yte, np.full_like(yte, ytr.mean()), 0)], {}
for name in MODELS:
    r = subprocess.run([sys.executable, __file__, MODE, name], capture_output=True, text=True)
    f = f"preds/{MODE}_{KEY(name)}.npy"
    if r.returncode != 0 or not os.path.exists(f):
        print(f"[{name}] failed:", (r.stderr or "")[-300:]); continue
    p = np.load(f); preds[name] = p
    rows.append(metrics(name, yte, p, float(open(f.replace(".npy", ".time")).read())))

res = pd.DataFrame(rows).round(4)
print(res.to_string(index=False))
res.to_csv(f"results_{MODE}.csv", index=False)

plt.figure(figsize=(11, 4))
plt.plot(te.index, yte, label="actual", alpha=.6)
for n, p in preds.items():
    plt.plot(te.index, p, label=n, alpha=.7)
plt.legend(); plt.title(f"Test set: actual vs predicted Bank Nifty return % ({MODE})")
plt.savefig(f"figures/predictions_{MODE}.png", bbox_inches="tight")
