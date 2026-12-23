"""Fronza et al. (2026), R1 — classical ML, ANN, optimization and SHAP

Reproduces Tables 3, 4, 5 and S3 and Figures 10–14 of the revised manuscript.

Corrected protocol (R1): min–max normalization fitted on the training set only; ANN early stopping on the validation set (patience 50, best weights restored); each ANN trained with five seeds (0–4), metrics averaged.

Hyperparameters of the classical models are those selected in the original search (`ml_search_original.py`). The ANN architecture search was redone here (Section 4), using only the training and validation sets, after it was found that the original search had used a different random partition that included most of the test observations.

Library versions used: see `requirements.txt` (scikit-learn 1.6.1, xgboost 3.1.2, lightgbm 4.6.0, catboost 1.2.10). The XGBoost and AdaBoost results of the original submission could not be reproduced exactly; the values in the revised tables are those produced by this script.
"""
# %% Packages
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # read and write in the folder of this file
import numpy as np, pandas as pd, importlib.util, warnings, contextlib, io
warnings.filterwarnings('ignore')
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr, spearmanr
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
import sklearn, xgboost, lightgbm, catboost
print('scikit-learn', sklearn.__version__, '| xgboost', xgboost.__version__, '| lightgbm', lightgbm.__version__, '| catboost', catboost.__version__)

# %% 1. Data
# Same spreadsheet and loader as the kinetic model (`kinetic_model.py`). Runs 1–8 and the mean of the central-point replicates: 153 observations.
spec = importlib.util.spec_from_file_location('km', 'kinetic_model.py'); km = importlib.util.module_from_spec(spec); spec.loader.exec_module(km)
D = km.load_data('glycerol_acetylation_data.xlsx')
runs = np.array(D['runs'])[D['idx']]
df = pd.DataFrame({'run': runs, 'Time (min)': D['t'], 'Temperature (°C)': D['T'], 'Catalyst Mass (g)': D['m'],
                   'Molar Ratio (AA/G)': D['MR'], 'X': D['X'], 'S_TAG': D['S_TAG'], 'S_DAG': D['S_DAG'], 'S_MAG': D['S_MAG']})
order = [f'Run {i}' for i in range(1, 9)] + ['CP (mean)']
ml = df[df.run.isin(order)].reset_index(drop=True)
xcols = ['Time (min)', 'Temperature (°C)', 'Catalyst Mass (g)', 'Molar Ratio (AA/G)']
ycol = {1: 'X', 2: 'S_TAG', 3: 'S_DAG', 4: 'S_MAG'}; oname = {1: 'conv', 2: 'TAG', 3: 'DAG', 4: 'MAG'}
print(len(ml), 'observations')

# %% 2. Split and normalization
# Test 15 % (seed 42), then validation 15 % of the rest (seed 42): 110 / 20 / 23 observations. Scalers fitted on the training set only.
idx = np.arange(len(ml)); a, TE = train_test_split(idx, test_size=0.15, random_state=42); TR, VA = train_test_split(a, test_size=0.15, random_state=42)
sx = MinMaxScaler().fit(ml[xcols].values[TR]); X = sx.transform(ml[xcols].values)
SY, Y = {}, {}
for i in range(1, 5):
    SY[i] = MinMaxScaler().fit(ml[[ycol[i]]].values[TR]); Y[i] = SY[i].transform(ml[[ycol[i]]].values)
g = globals()
for i in range(1, 5):
    g[f'x_train{i}'], g[f'y_train{i}'] = X[TR], Y[i][TR]
    g[f'x_val{i}'], g[f'y_val{i}'] = X[VA], Y[i][VA]
    g[f'x_test{i}'], g[f'y_test{i}'] = X[TE], Y[i][TE]
def metr(y, p):
    y, p = np.ravel(y), np.ravel(p); const = np.std(p) == 0
    return dict(R2=r2_score(y, p), R=np.nan if const else pearsonr(y, p)[0], rho=np.nan if const else spearmanr(y, p)[0],
                MSE=mean_squared_error(y, p), MAE=mean_absolute_error(y, p), RMSE=np.sqrt(mean_squared_error(y, p)))
def evaluate(alg, models, rows):
    for i in range(1, 5):
        m = models[i]
        for st, r in [('Training', TR), ('Validation', VA), ('Test', TE)]:
            rows.append(dict(algorithm=alg, output=oname[i], set=st, **metr(Y[i][r], m.predict(X[r]))))
S3rows = []; ML = {}

# %% 3. Classical ML models (Table S3)
# Hyperparameters as selected in the original search. `model1` = conversion, `model2` = TAG, `model3` = DAG, `model4` = MAG.

# %% CatBoost
with contextlib.redirect_stdout(io.StringIO()):
    model1 = CatBoostRegressor(allow_writing_files=False, 
        iterations=886,
        learning_rate=0.048841971998628074,
        depth=8,
        l2_leaf_reg=3.003634052687478,
        min_data_in_leaf=5,
        random_strength=0.719553908303525,
        border_count=92,
        grow_policy='Lossguide',
        max_leaves=41,
        bootstrap_type='Bayesian',
        bagging_temperature=0.09806162677003548,
        rsm=0.8121084401827917,
        loss_function='RMSE',
        score_function='Cosine',
        leaf_estimation_method='Newton',
        leaf_estimation_iterations=8,
        early_stopping_rounds=48,
        random_state=67
    )
    
    model1.fit(x_train1, y_train1)
    
    model2 = CatBoostRegressor(allow_writing_files=False, 
        iterations=379,
        learning_rate=0.07552094558336227,
        depth=7,
        l2_leaf_reg=7.6017553002316305,
        min_data_in_leaf=3,
        random_strength=5.689039969718431,
        border_count=82,
        grow_policy='Depthwise',
        bootstrap_type='MVS',
        subsample=0.8773354709218457,
        mvs_reg=5.538073661489121,
        rsm=0.5035220128746356,
        loss_function='Quantile:alpha=0.6675054011528699',
        score_function='L2',
        early_stopping_rounds=47,
        random_state=16,
        leaf_estimation_iterations=1
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = CatBoostRegressor(allow_writing_files=False, 
        iterations=909,
        learning_rate=0.0026724268724996458,
        depth=6,
        l2_leaf_reg=1.1576871781476081,
        min_data_in_leaf=1,
        random_strength=0.25732527812329753,
        border_count=56,
        grow_policy='Lossguide',
        max_leaves=42,
        bootstrap_type='Bayesian',
        bagging_temperature=0.6866689801652484,
        rsm=0.7968381380596725,
        loss_function='MAE',
        score_function='L2',
        early_stopping_rounds=28,
        random_state=29,
        leaf_estimation_iterations=1
    )
    
    model3.fit(x_train3, y_train3)
    
    model4 = CatBoostRegressor(allow_writing_files=False, 
        iterations=846,
        learning_rate=0.004244078702686236,
        depth=7,
        l2_leaf_reg=1.6168486583490769,
        min_data_in_leaf=7,
        random_strength=0.12431890037430594,
        border_count=56,
        grow_policy='SymmetricTree',
        boosting_type='Plain',
        bootstrap_type='MVS',
        subsample=0.9478439598923039,
        mvs_reg=0.4669031776000173,
        rsm=0.7188376689480032,
        loss_function='MAE',
        score_function='L2',
        early_stopping_rounds=16,
        random_state=52,
        leaf_estimation_iterations=1
    )
    
    model4.fit(x_train4, y_train4)
ML['CatBoost'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('CatBoost', ML['CatBoost'], S3rows)

# %% LightGBM
with contextlib.redirect_stdout(io.StringIO()):
    model1 = LGBMRegressor(
        n_jobs=1,
        n_estimators=972,
        learning_rate=0.01568726067343431,
        max_depth=12,
        num_leaves=53,
        min_child_samples=6,
        min_child_weight=5.3471547033269516e-05,
        boosting_type='goss',
        top_rate=0.3177915139806193,
        other_rate=0.17932790298332174,
        colsample_bytree=0.9754073211634992,
        reg_alpha=2.239004647779867,
        reg_lambda=3.732406848111658,
        min_split_gain=0.024970090402929728,
        max_bin=139,
        min_data_in_bin=6,
        objective='mape',
        path_smooth=0.6511052327923387,
        feature_fraction=0.8953865851874672,
        random_state=20,
        subsample=1.0,
        subsample_freq=0
    )
    
    model1.fit(x_train1, y_train1)
    
    model2 = LGBMRegressor(
        n_jobs=1,
        n_estimators=973,
        learning_rate=0.1962346521078229,
        max_depth=8,
        num_leaves=46,
        min_child_samples=5,
        min_child_weight=3.9224707714805196,
        boosting_type='goss',
        top_rate=0.15685111105611652,
        other_rate=0.23855044549626803,
        colsample_bytree=0.7635320441710062,
        reg_alpha=0.04924301694686306,
        reg_lambda=0.47193261369151807,
        min_split_gain=0.6506853259003962,
        max_bin=284,
        min_data_in_bin=5,
        objective='regression_l1',
        path_smooth=0.030624886517498163,
        feature_fraction=0.6438499444652244,
        subsample=1.0,
        subsample_freq=0,
        random_state=100,
        verbosity=-1
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = LGBMRegressor(
        n_jobs=1,
        n_estimators=631,
        learning_rate=0.14259395212489034,
        max_depth=13,
        num_leaves=212,
        min_child_samples=5,
        min_child_weight=2.0610199409093053e-05,
        boosting_type='gbdt',
        subsample=0.9376090326213088,
        subsample_freq=4,
        colsample_bytree=0.9993585550492551,
        reg_alpha=0.013536248319064468,
        reg_lambda=3.8138926756653455,
        min_split_gain=0.10809782363449533,
        max_bin=180,
        min_data_in_bin=3,
        objective='regression_l1',
        path_smooth=0.32307779869652803,
        feature_fraction=0.9686211487042744,
        random_state=83
    )
    
    model3.fit(x_train3, y_train3)
    
    model4 = LGBMRegressor(
        n_jobs=1,
        n_estimators=680,
        learning_rate=0.03006556153725729,
        max_depth=9,
        num_leaves=25,
        min_child_samples=5,
        min_child_weight=0.02444108817702234,
        boosting_type='goss',
        top_rate=0.23133369984841134,
        other_rate=0.19623940177998678,
        colsample_bytree=0.8954579382195378,
        reg_alpha=5.521142649140136,
        reg_lambda=2.0153415779375132,
        min_split_gain=0.0024005066837860453,
        max_bin=99,
        min_data_in_bin=6,
        objective='regression_l1',
        path_smooth=0.4212451891117018,
        feature_fraction=0.8886363408329105,
        random_state=51,
        subsample=1.0,
        subsample_freq=0
    )
    
    model4.fit(x_train4, y_train4)
ML['LightGBM'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('LightGBM', ML['LightGBM'], S3rows)

# %% XGBoost
with contextlib.redirect_stdout(io.StringIO()):
    model1 = XGBRegressor(
        n_jobs=1,
        n_estimators=904,
        learning_rate=0.09125884291645675,
        max_depth=15,
        min_child_weight=1,
        subsample=0.9712339190141942,
        colsample_bytree=0.8153597342751446,
        colsample_bylevel=0.8767625045052492,
        colsample_bynode=0.9888525174687474,
        reg_lambda=4.302360529387307,
        max_delta_step=10,
        grow_policy='depthwise',
        objective='reg:absoluteerror',
        booster='gbtree',
        early_stopping_rounds=11,
        random_state=82
    )
    
    model1.fit(
        x_train1,
        y_train1,
        eval_set=[(x_val1, y_val1)],
        verbose=False
    )
    
    model2 = XGBRegressor(
        n_jobs=1,
        n_estimators=764,
        learning_rate=0.01840146864487669,
        max_depth=10,
        min_child_weight=8,
        subsample=0.9631785853203697,
        colsample_bytree=0.5262244541518336,
        colsample_bylevel=0.6432646481197362,
        colsample_bynode=0.6825716348977645,
        gamma=0.0004436411455895281,
        reg_alpha=0.2557832876736988,
        reg_lambda=4.916630470572604,
        max_delta_step=10,
        grow_policy='depthwise',
        objective='reg:squarederror',
        booster='dart',
        sample_type='weighted',
        normalize_type='forest',
        rate_drop=0.06694276654972779,
        skip_drop=0.45151840511041624,
        random_state=20,
    
        eval_metric='rmse'
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = XGBRegressor(
        n_jobs=1,
        n_estimators=828,
        learning_rate=0.2707845428588792,
        max_depth=10,
        min_child_weight=2,
        subsample=0.7397320206623288,
        colsample_bytree=0.8750566891839131,
        colsample_bylevel=0.7019913147227863,
        colsample_bynode=0.5454009302827572,
        reg_lambda=7.570850066130363,
        max_delta_step=6,
        grow_policy='lossguide',
        max_leaves=238,
        objective='reg:pseudohubererror',
        booster='gbtree',
        early_stopping_rounds=43,
        random_state=69
    )
    
    model3.fit(
        x_train3,
        y_train3,
        eval_set=[(x_val3, y_val3)],
        verbose=False
    )
    
    model4 = XGBRegressor(
        n_jobs=1,
        n_estimators=786,
        learning_rate=0.005109321364879025,
        max_depth=13,
        min_child_weight=2,
        subsample=0.8537672009900954,
        colsample_bytree=0.9120089620419117,
        colsample_bylevel=0.5322266912909078,
        colsample_bynode=0.5881855384993924,
        gamma=7.395803162822945,
        reg_alpha=2.71093184642238,
        reg_lambda=0.8661986852116479,
        max_delta_step=4,
        grow_policy='lossguide',
        max_leaves=63,
        objective='reg:pseudohubererror',
        booster='gbtree',
    
        random_state=62
    )
    
    model4.fit(x_train4, y_train4)
ML['XGBoost'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('XGBoost', ML['XGBoost'], S3rows)

# %% Gradient Boosting
with contextlib.redirect_stdout(io.StringIO()):
    model1 = GradientBoostingRegressor(
        n_estimators=94,
        learning_rate=0.12670995576208996,
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features=0.9,
        max_leaf_nodes=492,
        min_impurity_decrease=0.0030163185950886633,
        subsample=0.9855652827909659,
        loss='absolute_error',
        ccp_alpha=0.010254375695599904,
        n_iter_no_change=11,
        validation_fraction=0.11627229797136697,
        tol=0.00034227214980141814,
        random_state=90
    )
    
    model1.fit(x_train1, y_train1)
    
    model2 = GradientBoostingRegressor(
        n_estimators=484,
        learning_rate=0.2080092667530154,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=1,
        max_features='log2',
        max_leaf_nodes=85,
        min_impurity_decrease=0.005191138869138711,
        subsample=0.9316509779659197,
        loss='quantile',
        alpha=0.5173464674540562,
        ccp_alpha=0.0017058058588078373,
        n_iter_no_change=5,
        validation_fraction=0.18632098287305668,
        tol=0.0004460677722073431,
        random_state=4
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = GradientBoostingRegressor(
        n_estimators=731,
        learning_rate=0.012960223100428755,
        max_depth=9,
        min_samples_split=5,
        min_samples_leaf=1,
        max_features=0.9,
        max_leaf_nodes=38,
        min_impurity_decrease=0.008226911513897454,
        subsample=0.7947090512697218,
        loss='absolute_error',
        ccp_alpha=0.004994738680489063,
        n_iter_no_change=19,
        validation_fraction=0.17452156166146515,
        tol=6.347495061193071e-05,
        random_state=34
    )
    
    model3.fit(x_train3, y_train3)
    
    model4 = GradientBoostingRegressor(
        n_estimators=79,
        learning_rate=0.14006335634317912,
        max_depth=7,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features=0.9,
        max_leaf_nodes=484,
        min_impurity_decrease=0.006009648467683057,
        subsample=0.9001327912869685,
        loss='absolute_error',
        ccp_alpha=0.02827655506513714,
        n_iter_no_change=20,
        validation_fraction=0.1946037973220558,
        tol=0.00517095223097662,
        random_state=98
    )
    
    
    model4.fit(x_train4, y_train4)
ML['Gradient Boosting'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('Gradient Boosting', ML['Gradient Boosting'], S3rows)

# %% SVR
with contextlib.redirect_stdout(io.StringIO()):
    model1 = SVR(
        kernel='rbf',
        C=225.3227293628227,
        epsilon=0.014079990629401077,
        tol=0.00024391962253555093,
        shrinking=True,
        cache_size=1600,
        gamma='scale'
    )
    
    model1.fit(x_train1, y_train1)
    
    model2 = SVR(
        kernel='poly',
        C=79.15245897995682,
        epsilon=0.009744609434163262,
        degree=5,
        coef0=1.1591987583457923,
        gamma='scale',
        tol=0.004512909033790795,
        shrinking=False,
        cache_size=1200
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = SVR(
        kernel='rbf',
        C=591.3514861529878,
        epsilon=0.02289102550090524,
        tol=1.3915504018352162e-05,
        shrinking=True,
        cache_size=1600,
        gamma='scale'
    )
    
    model3.fit(x_train3, y_train3)
    
    model4 = SVR(
        kernel='rbf',
        C=14.713489988668057,
        epsilon=0.02760144635068974,
        tol=0.008356637613352747,
        shrinking=False,
        cache_size=600,
        gamma='scale'
    )
    
    model4.fit(x_train4, y_train4)
ML['SVR'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('SVR', ML['SVR'], S3rows)

# %% AdaBoost
with contextlib.redirect_stdout(io.StringIO()):
    base_model1 = DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=7,
        min_samples_leaf=1,
        max_features=None,
        max_leaf_nodes=37,
        min_impurity_decrease=0.0005349809150533043
    )
    
    model1 = AdaBoostRegressor(
        estimator=base_model1,
        n_estimators=606,
        learning_rate=0.3182276526015021,
        loss='linear',
        random_state=57
    )
    
    model1.fit(x_train1, y_train1)
    
    base_model2 = DecisionTreeRegressor(
        max_depth=8,
        min_samples_split=3,
        min_samples_leaf=1,
        max_features='sqrt',
        max_leaf_nodes=25,
        min_impurity_decrease=2.543134319872891e-05
    )
    
    model2 = AdaBoostRegressor(
        estimator=base_model2,
        n_estimators=409,
        learning_rate=0.9838223642126938,
        loss='square',
        random_state=15
    )
    
    model2.fit(x_train2, y_train2)
    
    base_model3 = DecisionTreeRegressor(
        max_depth=9,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features='log2',
        max_leaf_nodes=37,
        min_impurity_decrease=1.0681245486877449e-05
    )
    
    model3 = AdaBoostRegressor(
        estimator=base_model3,
        n_estimators=365,
        learning_rate=0.9895238403920184,
        loss='linear',
        random_state=14
    )
    
    model3.fit(x_train3, y_train3)
    
    base_model4 = DecisionTreeRegressor(
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features='sqrt',
        max_leaf_nodes=26,
        min_impurity_decrease=1.0479183451361462e-05
    )
    
    model4 = AdaBoostRegressor(
        estimator=base_model4,
        n_estimators=287,
        learning_rate=0.6191537423970351,
        loss='square',
        random_state=11
    )
    
    model4.fit(x_train4, y_train4)
ML['AdaBoost'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('AdaBoost', ML['AdaBoost'], S3rows)

# %% Decision Tree
with contextlib.redirect_stdout(io.StringIO()):
    model1 = DecisionTreeRegressor(
        max_depth=23,
        min_samples_split=11,
        min_samples_leaf=17,
        max_features='sqrt',
        max_leaf_nodes=706,
        min_impurity_decrease=0.0034686049542870905,
        min_weight_fraction_leaf=0.08288628646022994,
        criterion='squared_error',
        splitter='best',
        ccp_alpha=0.001688965068390013,
        random_state=5
    )
    model1.fit(x_train1, y_train1)
    
    model2 = DecisionTreeRegressor(
        max_depth=16,
        min_samples_split=15,
        min_samples_leaf=10,
        max_features=0.9,
        max_leaf_nodes=329,
        min_impurity_decrease=0.0042076605912108305,
        min_weight_fraction_leaf=0.0982715737291783,
        criterion='poisson',
        splitter='best',
        ccp_alpha=0.0034184498815796934,
        random_state=32
    )
    model2.fit(x_train2, y_train2)
    
    model3 = DecisionTreeRegressor(
        max_depth=5,
        min_samples_split=3,
        min_samples_leaf=13,
        max_features=0.7,
        max_leaf_nodes=849,
        min_impurity_decrease=0.007595934671587488,
        min_weight_fraction_leaf=0.027903184249429912,
        criterion='poisson',
        splitter='random',
        ccp_alpha=0.0052230141273466235,
        random_state=78
    )
    model3.fit(x_train3, y_train3)
    
    model4 = DecisionTreeRegressor(
        max_depth=14,
        min_samples_split=11,
        min_samples_leaf=17,
        max_features=0.9,
        max_leaf_nodes=853,
        min_impurity_decrease=0.0019561185553437447,
        min_weight_fraction_leaf=0.04352039613982401,
        criterion='squared_error',
        splitter='best',
        ccp_alpha=0.0016596686421212403,
        random_state=27
    )
    model4.fit(x_train4, y_train4)
ML['Decision Tree'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('Decision Tree', ML['Decision Tree'], S3rows)

# %% Extra Trees
with contextlib.redirect_stdout(io.StringIO()):
    model1 = ExtraTreesRegressor(
        n_estimators=662,
        max_depth=28,
        min_samples_split=3,
        min_samples_leaf=1,
        max_features=None,
        bootstrap=False,
        max_leaf_nodes=917,
        min_impurity_decrease=2.8696757999914793e-05,
        min_weight_fraction_leaf=0.0003628353023818593,
        random_state=19
    )
    model1.fit(x_train1, y_train1)
    
    model2 = ExtraTreesRegressor(
        n_estimators=432,
        max_depth=25,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.5,
        bootstrap=False,
        max_leaf_nodes=179,
        min_impurity_decrease=2.0457827542651305e-06,
        min_weight_fraction_leaf=0.0075378511985209895,
        random_state=75
    )
    model2.fit(x_train2, y_train2)
    
    model3 = ExtraTreesRegressor(
        n_estimators=361,
        max_depth=10,
        min_samples_split=3,
        min_samples_leaf=1,
        max_features=None,
        bootstrap=False,
        max_leaf_nodes=419,
        min_impurity_decrease=5.424289447984229e-05,
        min_weight_fraction_leaf=0.0052759498690025455,
        random_state=93
    )
    model3.fit(x_train3, y_train3)
    
    model4 = ExtraTreesRegressor(
        n_estimators=60,
        max_depth=28,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        bootstrap=False,
        max_leaf_nodes=47,
        min_impurity_decrease=2.6517835997028104e-05,
        min_weight_fraction_leaf=0.008401372165637874,
        random_state=67
    )
    model4.fit(x_train4, y_train4)
ML['Extra Trees'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('Extra Trees', ML['Extra Trees'], S3rows)

# %% Random Forest
with contextlib.redirect_stdout(io.StringIO()):
    model1 = RandomForestRegressor(
        n_estimators=415,
        max_depth=20,
        min_samples_split=4,
        min_samples_leaf=1,
        max_features=0.7,
        bootstrap=False,
        max_leaf_nodes=633,
        min_impurity_decrease=2.3051698171416784e-05,
        random_state=60
    )
    
    model1.fit(x_train1, y_train1)
    
    model2 = RandomForestRegressor(
        n_estimators=199,
        max_depth=26,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt',
        bootstrap=False,
        max_leaf_nodes=939,
        min_impurity_decrease=9.920740938913012e-06,
        random_state=93
    )
    
    model2.fit(x_train2, y_train2)
    
    model3 = RandomForestRegressor(
        n_estimators=527,
        max_depth=17,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.7,
        bootstrap=False,
        max_leaf_nodes=788,
        min_impurity_decrease=1.6630694939304847e-06,
        random_state=89
    )
    
    model3.fit(x_train3, y_train3)
    
    model4 = RandomForestRegressor(
        n_estimators=909,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.9,
        bootstrap=False,
        max_leaf_nodes=522,
        min_impurity_decrease=2.859331535995652e-06,
        random_state=14
    )
    
    model4.fit(x_train4, y_train4)
ML['Random Forest'] = {1: model1, 2: model2, 3: model3, 4: model4}
evaluate('Random Forest', ML['Random Forest'], S3rows)

# %% Tables S3 and 3
S3 = pd.DataFrame(S3rows); S3.round(4).to_csv('tableS3.csv', index=False)
best = {1: 'CatBoost', 2: 'CatBoost', 3: 'XGBoost', 4: 'Random Forest'}
T3 = pd.concat([S3[(S3.algorithm == best[i]) & (S3.output == oname[i])] for i in [1, 4, 3, 2]])
T3.round(4).to_csv('table3.csv', index=False)
print(T3.round(4).to_string())

# %% 4. ANN architecture search (redone without the test set)
# One search per response, in PyTorch, with the same search space as the original: 1–4 hidden layers of 16–128 units, dropout 0–0.5, ReLU, sigmoid or tanh activation, learning rate 10⁻⁴–10⁻¹ (log scale), batch size 5–128, Adam, 100 epochs, 2000 Optuna TPE trials (sampler seed 42; network seed = trial number). Objective: validation MSE. The test set is not used. The four searches run in parallel as separate processes (`ann_search.py`) and take about 1 h. The selected architectures are stored in `arch_*.json`; with `RUN_SEARCH = False` they are read from these files and the search is skipped.
print('\n4. ANN architecture search (redone without the test set)', flush=True)
import subprocess, sys, os, json
RUN_SEARCH = False  # True repeats the architecture search (about 1 h) and overwrites arch_*.json
ml.to_csv('ml_dataset.csv', index=False)
env = {**os.environ, 'PYTHONPATH': os.pathsep.join(p for p in sys.path if p)}  # child processes see the same packages
outs = ['conv', 'MAG', 'DAG', 'TAG']
procs = {k: subprocess.Popen([sys.executable, 'ann_search.py', 'ml_dataset.csv', k, '2000'], env=env) for k in outs} if RUN_SEARCH else {}
for k, p in procs.items(): assert p.wait() == 0, k
ARCH = {}
for k in outs:
    a = json.load(open(f'arch_{k}.json')); ARCH[k] = ([tuple(l) for l in a['layers']], a['lr'], a['batch_size'])
    print(k, a['layers'], 'lr', round(a['lr'], 5), 'batch', a['batch_size'], 'val MSE', round(a['best_val_mse'], 5), 'best trial', a['best_trial'])

# %% 5. ANN final training (Table 4)
# Architectures from Section 4; final networks in Keras. Early stopping on the validation set (patience 50, best weights restored); five seeds per network. The test set is evaluated once, here.
print('\n5. ANN final training (Table 4)', flush=True)
import os; os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
from tensorflow import keras
inum = {v: k for k, v in oname.items()}
def fit_ann(k, seed, patience=50):
    keras.utils.set_random_seed(seed); tf.config.experimental.enable_op_determinism()
    L, lr, bs = ARCH[k]; i = inum[k]
    m = keras.Sequential([keras.Input((4,))])
    for u, act, dr in L: m.add(keras.layers.Dense(u, activation=act)); m.add(keras.layers.Dropout(dr))
    m.add(keras.layers.Dense(1)); m.compile(optimizer=keras.optimizers.Adam(lr), loss='mse')
    m.fit(X[TR], Y[i][TR], validation_data=(X[VA], Y[i][VA]), epochs=2000, batch_size=bs, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)])
    return m
ANN = {k: [fit_ann(k, s) for s in range(5)] for k in ['conv', 'MAG', 'DAG', 'TAG']}
rows = []
for k, ms in ANN.items():
    i = inum[k]
    for s, m in enumerate(ms):
        for st, r in [('Training', TR), ('Validation', VA), ('Test', TE)]:
            rows.append(dict(output=k, seed=s, set=st, **metr(Y[i][r], m.predict(X[r], verbose=0))))
T4s = pd.DataFrame(rows); T4s.round(4).to_csv('table4_per_seed.csv', index=False)
T4 = T4s.groupby(['output', 'set']).mean(numeric_only=True).drop(columns='seed'); T4.round(4).to_csv('table4.csv')
print(T4.round(4).to_string())

# %% 6. Optimization (Table 5)
# Target TAG selectivity of 27 %, inputs within the observed ranges; penalty when the prediction leaves the observed TAG range. Optuna TPE, 5000 trials.
print('\n6. Optimization (Table 5)', flush=True)
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
def optimize(predict, seed, n=5000, target=27):
    lims = {c: (ml[c].min(), ml[c].max()) for c in xcols}; lo, hi = ml.S_TAG.min(), ml.S_TAG.max()
    def obj(t):
        v = [t.suggest_float(c, *lims[c]) for c in xcols]; y = predict(v)
        P = max(0, lo - y, y - hi); return 1e4 * P ** 2 + (y - target) ** 2
    st = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed)); st.optimize(obj, n_trials=n)
    return {**st.best_params, 'TAG_pred': predict([st.best_params[c] for c in xcols])}
inv = lambda i, p: float(SY[i].inverse_transform(np.reshape(p, (-1, 1)))[0, 0])
cb_tag = ML['CatBoost'][2]
pred_ml = lambda v: inv(2, cb_tag.predict(sx.transform(np.array([v]))))
pred_ann = lambda v: inv(2, np.mean([m(sx.transform(np.array([v])).astype('float32'), training=False).numpy() for m in ANN['TAG']]))
print('ML at the reported point (654 min, 114.4 °C, 3.89 g, 5.37:1):', round(pred_ml([654, 114.4, 3.89, 5.37]), 2))
T5 = pd.DataFrame([dict(model='CatBoost', seed=s, **optimize(pred_ml, s)) for s in range(3)] + [dict(model='ANN', seed=0, **optimize(pred_ann, 0))])
T5.round(2).to_csv('table5_runs.csv', index=False)
print(T5.round(2).to_string())

# %% 7. SHAP (Figures 12 and 13)
# KernelExplainer, background = 10 k-means centres of the training inputs, 200 coalitions per observation, all 153 observations, normalized output.
print('\n7. SHAP (Figures 12 and 13)', flush=True)
import shap
bg = shap.kmeans(X[TR], 10); SH_ML, SH_ANN = {}, {}
for i in range(1, 5):
    m = ML[best[i]][i]; k = oname[i]
    SH_ML[k] = shap.KernelExplainer(lambda Z, m=m: np.ravel(m.predict(Z)), bg).shap_values(X, nsamples=200, silent=True)
    SH_ANN[k] = shap.KernelExplainer(lambda Z, k=k: np.mean([mm(np.asarray(Z, dtype='float32'), training=False).numpy().ravel() for mm in ANN[k]], axis=0), bg).shap_values(X, nsamples=200, silent=True)
SHm = pd.DataFrame({f'{n} {k}': np.abs(v).mean(0) for n, S_ in [('ML', SH_ML), ('ANN', SH_ANN)] for k, v in S_.items()}, index=xcols)
SHm.round(4).to_csv('shap_mean_abs.csv')
print(SHm.round(4).to_string())

# %% 8. Figures 10–14 and S2–S5
print('\n8. Figures 10–14 and S2–S5', flush=True)
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
                     'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
names = {'conv': 'Glycerol conversion', 'MAG': 'MAG selectivity', 'DAG': 'DAG selectivity', 'TAG': 'TAG selectivity'}
order4 = ['conv', 'MAG', 'DAG', 'TAG']; feat = ['Time', 'Temperature', 'Catalyst mass', 'Molar ratio (AA:G)']
def parity(path, pred, bars=None):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4))
    for ax, k, L in zip(axs.flat, order4, 'abcd'):
        i = inum[k]; y = Y[i][TE].ravel(); p = pred(k)
        ax.plot([-0.1, 1.1], [-0.1, 1.1], color='#6B6B6B', lw=0.8)
        if bars is not None:
            lo, hi = bars(k); ax.errorbar(y, p, yerr=[p - lo, hi - p], fmt='none', ecolor='#9A9A9A', elinewidth=0.8)
        ax.scatter(y, p, s=22, color='#C0392B', edgecolor='white', linewidth=0.4, zorder=3)
        ax.set_xlim(-0.08, 1.08); ax.set_ylim(-0.08, 1.1)
        ax.set_title(f'{names[k]} (test set, n = {len(y)})', loc='left'); ax.set_xlabel('Experimental (normalized)'); ax.set_ylabel('Predicted (normalized)')
        ax.text(0.04, 0.93, f'R² = {r2_score(y, p):.3f}', transform=ax.transAxes, fontsize=8)
        ax.text(-0.18, 1.02, L, transform=ax.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
parity('fig10_ml_parity.png', lambda k: np.ravel(ML[best[inum[k]]][inum[k]].predict(X[TE])))
annP = lambda k: np.array([m.predict(X[TE], verbose=0).ravel() for m in ANN[k]])
parity('fig11_ann_parity.png', lambda k: annP(k).mean(0), bars=lambda k: (annP(k).min(0), annP(k).max(0)))
def shapfig(path, S_):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6)); rng = np.random.default_rng(0); cmap = plt.get_cmap('viridis')
    for ax, k, L in zip(axs.flat, order4, 'abcd'):
        sv = S_[k]; o = np.argsort(np.abs(sv).mean(0))
        for row, j in enumerate(o):
            c = (X[:, j] - X[:, j].min()) / (np.ptp(X[:, j]) or 1)
            ax.scatter(sv[:, j], row + rng.uniform(-0.28, 0.28, len(sv)), c=c, cmap=cmap, vmin=0, vmax=1, s=7, linewidth=0, alpha=0.85)
        ax.axvline(0, color='#6B6B6B', lw=0.8, zorder=0); ax.set_yticks(range(4)); ax.set_yticklabels([feat[j] for j in o]); ax.set_ylim(-0.6, 3.6); ax.margins(x=0.06)
        ax.set_title(names[k], loc='left'); ax.set_xlabel('SHAP value (normalized output)'); ax.text(-0.42, 1.02, L, transform=ax.transAxes, fontweight='bold', fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.9, 1)); cax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=cax); cb.set_ticks([0, 1]); cb.set_ticklabels(['Low', 'High']); cb.set_label('Input value')
    fig.savefig(path, dpi=400, bbox_inches='tight'); plt.close(fig)
shapfig('fig12_ml_shap.png', SH_ML); shapfig('fig13_ann_shap.png', SH_ANN)
# Figure 14: central point (105 °C, 2.5 g, 4:1)
fit_rows = np.flatnonzero(D['kind'][D['idx']] != 'cp_replicate'); p_kin = km.fit(km.P0, D, fit_rows)['p']
rep = [k for k in range(len(D['runs'])) if D['kind'][k] == 'cp_replicate']; r0 = np.flatnonzero(D['idx'] == rep[0])[0]
tk = np.linspace(0, 720, 241); Yk = km.simulate(p_kin, D, r0, tk); tot = Yk[:, 1:4].sum(1)
with np.errstate(invalid='ignore', divide='ignore'):
    KIN = {'X': 100 * (1 - Yk[:, 0] / D['G0'][r0]), 'S_MAG': 100 * Yk[:, 1] / tot, 'S_DAG': 100 * Yk[:, 2] / tot, 'S_TAG': 100 * Yk[:, 3] / tot}
E = pd.DataFrame({'rep': D['idx'], 't': D['t'], 'X': D['X'], 'S_MAG': D['S_MAG'], 'S_DAG': D['S_DAG'], 'S_TAG': D['S_TAG']})
Eg = E[E.rep.isin(rep)].drop(columns='rep').groupby('t').agg(['mean', 'std'])
cp = lambda t: sx.transform(np.c_[t, np.full_like(t, 105.), np.full_like(t, 2.5), np.full_like(t, 4.)])
t45 = np.arange(0, 721, 45.0); t5 = np.arange(0, 721, 5.0)
cols = {'conv': 'X', 'MAG': 'S_MAG', 'DAG': 'S_DAG', 'TAG': 'S_TAG'}
ylab = {'conv': 'Glycerol conversion (%)', 'MAG': 'MAG selectivity (%)', 'DAG': 'DAG selectivity (%)', 'TAG': 'TAG selectivity (%)'}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.8))
for ax, k, L in zip(axs.flat, order4, 'abcd'):
    i = inum[k]; c = cols[k]
    mlp = SY[i].inverse_transform(np.reshape(ML[best[i]][i].predict(cp(t45)), (-1, 1))).ravel()
    annp = SY[i].inverse_transform(np.mean([m.predict(cp(t5), verbose=0) for m in ANN[k]], axis=0)).ravel()
    ax.plot(tk, KIN[c], color='#0072B2', lw=1.4, label='Kinetic model')
    ax.plot(t45, mlp, color='#E69F00', lw=1.2, marker='^', ms=4, label='Classical ML')
    ax.plot(t5, annp, color='#009E73', lw=1.4, ls='--', label='ANN')
    ax.errorbar(Eg.index, Eg[(c, 'mean')], yerr=Eg[(c, 'std')], fmt='s', ms=4, color='black', elinewidth=0.8, capsize=2, label='Experimental (mean ± SD, n = 3)', zorder=5)
    ax.set_xticks(range(0, 721, 120)); ax.set_xlabel('Time (min)'); ax.set_ylabel(ylab[k]); ax.margins(0.04)
    ax.text(-0.18, 1.02, L, transform=ax.transAxes, fontweight='bold', fontsize=10)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig('fig14_profiles.png', dpi=400, bbox_inches='tight'); plt.close(fig)

# %% Figures S2-S5
# Figures S2–S5: architectures selected in Section 4 (final Keras networks)
from matplotlib.patches import FancyBboxPatch
for fnum, k in zip([2, 3, 4, 5], order4):
    L, lr, bs = ARCH[k]
    boxes = [('Input layer (4)', 'Time, temperature, catalyst mass, molar ratio', '#E8E8E8')]
    boxes += [(f'Hidden layer {j + 1}', f'{u} neurons, {act} activation, dropout {dr:.3f}', '#D6E6F5') for j, (u, act, dr) in enumerate(L)]
    boxes += [('Output layer', f'1 neuron, linear: {names[k]} (normalized)', '#DCEFD9')]
    n = len(boxes); fig, ax = plt.subplots(figsize=(3.5, 0.75 * n + 0.6)); ax.set_xlim(0, 1); ax.set_ylim(-0.5, n - 0.3); ax.axis('off')
    for j, (title, txt, col) in enumerate(boxes):
        y = n - 1 - j
        ax.add_patch(FancyBboxPatch((0.04, y - 0.3), 0.92, 0.6, boxstyle='round,pad=0.01,rounding_size=0.04', fc=col, ec='#6B6B6B', lw=0.8))
        ax.text(0.5, y + 0.1, title, ha='center', va='center', fontsize=8, fontweight='bold'); ax.text(0.5, y - 0.13, txt, ha='center', va='center', fontsize=7)
        if j < n - 1: ax.annotate('', xy=(0.5, y - 0.68), xytext=(0.5, y - 0.32), arrowprops=dict(arrowstyle='->', color='#6B6B6B', lw=0.8))
    ax.text(0.5, -0.45, f'Adam, learning rate {lr:.2e}, batch size {bs}', ha='center', va='center', fontsize=7, color='#444444')
    fig.savefig(f'figS{fnum}_ann_{k}.png', dpi=400, bbox_inches='tight'); plt.close(fig)
