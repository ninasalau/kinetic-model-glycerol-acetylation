# ANN architecture search, redone without the test set (R1 correction).
# Same split as the article (test 15 %, then validation 15 % of the rest, random_state=42),
# MinMax scalers fitted on the training set only, one search per response,
# same search space, 100 epochs and 2000 trials as the original PyTorch search.
# Objective: validation MSE. The test set is not used here.
# Started by ml_ann_R1.py when RUN_SEARCH = True; it is not run on its own.
import sys
if len(sys.argv) < 3: sys.exit('Set RUN_SEARCH = True in ml_ann_R1.py and run that file.')
import json, time, numpy as np, pandas as pd, torch, torch.nn as nn, optuna
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
optuna.logging.set_verbosity(optuna.logging.WARNING)
torch.set_num_threads(1)
ml = pd.read_csv(sys.argv[1]); out = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
xcols = ['Time (min)', 'Temperature (°C)', 'Catalyst Mass (g)', 'Molar Ratio (AA/G)']
ycol = {'conv': 'X', 'MAG': 'S_MAG', 'DAG': 'S_DAG', 'TAG': 'S_TAG'}[out]
idx = np.arange(len(ml)); a, TE = train_test_split(idx, test_size=0.15, random_state=42); TR, VA = train_test_split(a, test_size=0.15, random_state=42)
sx = MinMaxScaler().fit(ml.loc[TR, xcols]); sy = MinMaxScaler().fit(ml.loc[TR, [ycol]])
X = torch.tensor(sx.transform(ml[xcols]), dtype=torch.float32); Y = torch.tensor(sy.transform(ml[[ycol]]), dtype=torch.float32)
Xtr, Ytr, Xva, Yva = X[TR], Y[TR], X[VA], Y[VA]
ACT = {'relu': nn.ReLU, 'sigmoid': nn.Sigmoid, 'tanh': nn.Tanh}
def objective(t):
    nl = t.suggest_int('num_layers', 1, 4); layers = []; d = 4
    for i in range(nl):
        h = t.suggest_int(f'hidden_dim_{i}', 16, 128); dr = t.suggest_float(f'dropout_{i}', 0.0, 0.5); act = t.suggest_categorical(f'activation_{i}', ['relu', 'sigmoid', 'tanh'])
        layers += [nn.Linear(d, h), ACT[act](), nn.Dropout(dr)]; d = h
    lr = t.suggest_float('lr', 1e-4, 1e-1, log=True); bs = t.suggest_categorical('batch_size', [5, 10, 16, 32, 64, 128])
    torch.manual_seed(t.number); g = torch.Generator().manual_seed(t.number)
    m = nn.Sequential(*layers, nn.Linear(d, 1)); opt = torch.optim.Adam(m.parameters(), lr=lr); lf = nn.MSELoss()
    n = len(Xtr)
    for ep in range(100):
        m.train(); perm = torch.randperm(n, generator=g)
        for s in range(0, n, bs):
            b = perm[s:s + bs]; opt.zero_grad(); loss = lf(m(Xtr[b]), Ytr[b]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad(): return lf(m(Xva), Yva).item()
st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
t0 = time.time(); st.optimize(objective, n_trials=N)
p = st.best_params; nl = p['num_layers']
arch = dict(output=out, layers=[(p[f'hidden_dim_{i}'], p[f'activation_{i}'], p[f'dropout_{i}']) for i in range(nl)], lr=p['lr'], batch_size=p['batch_size'],
            best_val_mse=st.best_value, best_trial=st.best_trial.number, n_trials=N, minutes=round((time.time() - t0) / 60, 1))
json.dump(arch, open(f'arch_{out}.json', 'w'), indent=1); st.trials_dataframe().to_csv(f'search_trials_{out}.csv', index=False)
print(json.dumps(arch))
