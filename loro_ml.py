"""Leave-one-run-out (LORO) test of the four selected classical ML models.
The data, the split and the CatBoost, XGBoost and Random Forest models are taken from the corresponding
sections of ml_ann_R1.py, which are executed first; keep both files in the same folder.
Each of the 9 conditions (Runs 1-8 and the central-point mean) is left out in turn; the models keep their
hyperparameters and are refitted on the other 8 conditions (85 % fit / 15 % validation, seed 42, scalers on the fit part).
"""
import os, io, contextlib, numpy as np, pandas as pd
from sklearn.base import clone
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # read and write in the folder of this file
sections = {s.split('\n', 1)[0].strip(): s.split('\n', 1)[1] for s in open('ml_ann_R1.py', encoding='utf-8').read().split('\n# %%')[1:]}
for name in ('Packages', '1. Data', '2. Split and normalization', 'CatBoost', 'XGBoost', 'Random Forest'):
    exec(sections[name])
sel = {1: ML['CatBoost'][1], 2: ML['CatBoost'][2], 3: ML['XGBoost'][3], 4: ML['Random Forest'][4]}
alg = {1: 'CatBoost', 2: 'CatBoost', 3: 'XGBoost', 4: 'Random Forest'}
def fresh(m):
    return CatBoostRegressor(**m.get_params()) if isinstance(m, CatBoostRegressor) else clone(m)
groups = ml.run.values; order = [f'Run {i}' for i in range(1, 9)] + ['CP (mean)']
pred = {i: np.full(len(ml), np.nan) for i in range(1, 5)}
for g in order:
    te = np.where(groups == g)[0]; rest = np.where(groups != g)[0]
    fit, va = train_test_split(rest, test_size=0.15, random_state=42)
    sx_ = MinMaxScaler().fit(ml[xcols].values[fit]); Xa = sx_.transform(ml[xcols].values)
    for i in range(1, 5):
        sy_ = MinMaxScaler().fit(ml[[ycol[i]]].values[fit]); Ya = sy_.transform(ml[[ycol[i]]].values).ravel()
        m = fresh(sel[i])
        with contextlib.redirect_stdout(io.StringIO()):
            if isinstance(m, XGBRegressor): m.fit(Xa[fit], Ya[fit], eval_set=[(Xa[va], Ya[va])], verbose=False)
            else: m.fit(Xa[fit], Ya[fit])
        pred[i][te] = sy_.inverse_transform(m.predict(Xa[te]).reshape(-1, 1)).ravel()
rows, fold = [], []
for i in range(1, 5):
    y = ml[ycol[i]].values; p = pred[i]
    pr = SY[i].inverse_transform(sel[i].predict(X[TE]).reshape(-1, 1)).ravel()
    rows.append(dict(output=oname[i], model=alg[i], R2_random_test=r2_score(y[TE], pr), RMSE_random_test=np.sqrt(mean_squared_error(y[TE], pr)),
                     R2_LORO=r2_score(y, p), RMSE_LORO=np.sqrt(mean_squared_error(y, p))))
    for g in order:
        k = groups == g; fold.append(dict(output=oname[i], run=g, R2=r2_score(y[k], p[k]), RMSE=np.sqrt(mean_squared_error(y[k], p[k]))))
os.makedirs('loro_ml', exist_ok=True)
pd.DataFrame(rows).to_csv('loro_ml/loro_vs_random.csv', index=False); pd.DataFrame(fold).to_csv('loro_ml/loro_per_run.csv', index=False)

P = ml[['run'] + xcols].copy()
for i in range(1, 5):
    P[ycol[i]] = ml[ycol[i]]; P[ycol[i] + '_pred_LORO'] = pred[i]
P.to_csv('loro_ml/loro_predictions.csv', index=False)

# --- SHAP importance of the models refitted without each run (same settings as ml_ann_R1.py) ---
import shap
def mshap(m, Xbg, Xall):
    bg = shap.kmeans(Xbg, 10)
    v = shap.KernelExplainer(lambda Z, m=m: np.ravel(m.predict(Z)), bg).shap_values(Xall, nsamples=200, silent=True)
    return np.abs(v).mean(0)
rows = []
for i in range(1, 5):
    np.random.seed(0); rows.append(dict(fold='all runs (Table 3 models)', output=oname[i], **dict(zip(xcols, mshap(sel[i], X[TR], X)))))
for g in order:
    rest = np.where(groups != g)[0]; fit, va = train_test_split(rest, test_size=0.15, random_state=42)
    sx_ = MinMaxScaler().fit(ml[xcols].values[fit]); Xa = sx_.transform(ml[xcols].values)
    for i in range(1, 5):
        sy_ = MinMaxScaler().fit(ml[[ycol[i]]].values[fit]); Ya = sy_.transform(ml[[ycol[i]]].values).ravel()
        m = fresh(sel[i])
        with contextlib.redirect_stdout(io.StringIO()):
            if isinstance(m, XGBRegressor): m.fit(Xa[fit], Ya[fit], eval_set=[(Xa[va], Ya[va])], verbose=False)
            else: m.fit(Xa[fit], Ya[fit])
        np.random.seed(0); rows.append(dict(fold='without ' + g, output=oname[i], **dict(zip(xcols, mshap(m, Xa[fit], Xa)))))
pd.DataFrame(rows).to_csv('loro_ml/shap_loro.csv', index=False)
print(pd.read_csv('loro_ml/loro_vs_random.csv').round(3).to_string())
