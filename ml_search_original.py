"""Original screening and hyperparameter search of the classical ML models (Figure S1 and Table S4).

Kept as a record of how the hyperparameters used in ml_ann_R1.py were selected. The functions are those of the
original search notebook; their names, the number of trials (now an argument) and the language of the messages and
variable names (translated from Portuguese) were changed, not the calculations.
Differences from the final protocol of ml_ann_R1.py:
  - here the min-max normalization is fitted on the complete dataset, as in the original search; in ml_ann_R1.py it
    is fitted on the training set only;
  - the samplers and most of the screened models have no fixed seed, so a new run selects different values.
The objective of every search is the validation MSE plus, for some algorithms, a small complexity penalty. The test
error is only printed at the end.
The CatBoost search is not included; its search space and selected values are given in Table S4.

Usage: choose ALGORITHM and RESPONSE below and run the file, or give them in the command line:
        python ml_search_original.py screening
        python ml_search_original.py <algorithm> <response> [n_trials]
"""
import os
import sys
import numpy as np
import scipy.stats
import optuna
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import Ridge, LinearRegression, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import kinetic_model as km

ALGORITHM = 'screening'   # screening, lightgbm, xgboost, gradient_boosting, svr, adaboost, decision_tree, extra_trees or random_forest
RESPONSE = 'conv'         # conv, TAG, DAG or MAG (not used by the screening)

RESPONSES = {'conv': 'X', 'TAG': 'S_TAG', 'DAG': 'S_DAG', 'MAG': 'S_MAG'}
N_TRIALS = {'lightgbm': 1000, 'xgboost': 1000, 'gradient_boosting': 1000, 'svr': 500, 'adaboost': 1000,
            'decision_tree': 1000, 'extra_trees': 1000, 'random_forest': 1000}


def dataset(response):
    """Normalized inputs and response of Runs 1-8 and of the central-point mean (153 observations)."""
    D = km.load_data(km.DATA)
    r = np.flatnonzero(D['kind'][D['idx']] == 'design')
    x = np.c_[D['t'], D['T'], D['m'], D['MR']][r]
    return MinMaxScaler().fit_transform(x), MinMaxScaler().fit_transform(D[RESPONSES[response]][r, None])


# --- Screening of thirteen algorithms with default parameters, 5-fold cross-validation (Figure S1) ---
def screening(x_traing, y_traing, x_testg, y_testg):

  models = [
      ('LinearRegression', LinearRegression()),
      ('Ridge', Ridge()),
      ('CatBoost', CatBoostRegressor(verbose=False)),
      ('LightGBM', LGBMRegressor(verbose=-1)),
      ('XGBoost', XGBRegressor()),
      ('GradientBoosting', GradientBoostingRegressor(verbose=False)),
      ('SVR', SVR(verbose=False)),
      ('AdaBoost', AdaBoostRegressor()),
      ('Lasso Regression', Lasso()),
      ('KNeighborsRegressor', KNeighborsRegressor()),
      ('DecisionTreeRegressor', DecisionTreeRegressor()),
      ('ExtraTreesRegressor', ExtraTreesRegressor(verbose=False)),
      ('RandomForestRegression', RandomForestRegressor(verbose=False))
  ]


  for name, model in models:

      scores_r2 = cross_val_score(model, x_traing, y_traing, cv=5, scoring='r2')

      scores_mse = cross_val_score(model, x_traing, y_traing, cv=5, scoring='neg_mean_squared_error')
      mse = -scores_mse

      rmse = np.sqrt(mse)

      model.fit(x_traing, y_traing)
      y_pred = model.predict(x_testg)

      y_testg_array = y_testg


      r_value, p_value = scipy.stats.pearsonr(y_testg_array.flatten(), y_pred.flatten())

      spearman = spearmanr(y_testg_array.flatten(), y_pred.flatten())

      print(f"Model: {name}")
      print(f"Mean R²: {np.mean(scores_r2):.3f} (+/- {np.std(scores_r2):.3f})")
      print(f"Mean MSE: {np.mean(mse):.3f} (+/- {np.std(mse):.3f})")
      print(f"Mean RMSE: {np.mean(rmse):.3f} (+/- {np.std(rmse):.3f})")
      print(f"Correlation coefficient (R): {r_value:.3f}")
      print(f"Spearman: {spearman}")
      print(f"p-value: {p_value:}")
      print()


# --- lightgbm ---
def search_lightgbm(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["lightgbm"]):
  def objective_lightgbm(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      learning_rate = trial.suggest_float("learning_rate", 0.001, 0.3, log=True)

      max_depth = trial.suggest_int("max_depth", 3, 15)
      num_leaves = trial.suggest_int("num_leaves", 20, 300)
      min_child_samples = trial.suggest_int("min_child_samples", 5, 100)
      min_child_weight = trial.suggest_float("min_child_weight", 1e-5, 10.0, log=True)

      boosting_type = trial.suggest_categorical("boosting_type", ["gbdt", "dart", "goss"])

      if boosting_type == "goss":
          top_rate = trial.suggest_float("top_rate", 0.1, 0.5)
          other_rate = trial.suggest_float("other_rate", 0.05, 0.3)
          subsample = 1.0
          subsample_freq = 0
      else:
          subsample = trial.suggest_float("subsample", 0.5, 1.0)
          subsample_freq = trial.suggest_int("subsample_freq", 0, 10)
          top_rate = 0.2
          other_rate = 0.1

      colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0)

      reg_alpha = trial.suggest_float("reg_alpha", 0.0, 10.0)
      reg_lambda = trial.suggest_float("reg_lambda", 0.0, 10.0)
      min_split_gain = trial.suggest_float("min_split_gain", 0.0, 1.0)

      max_bin = trial.suggest_int("max_bin", 63, 511)
      min_data_in_bin = trial.suggest_int("min_data_in_bin", 1, 10)

      if boosting_type == "dart":
          drop_rate = trial.suggest_float("drop_rate", 0.0, 0.5)
          max_drop = trial.suggest_int("max_drop", 10, 50)
          skip_drop = trial.suggest_float("skip_drop", 0.0, 0.5)
          uniform_drop = trial.suggest_categorical("uniform_drop", [True, False])
      else:
          drop_rate = 0.1
          max_drop = 50
          skip_drop = 0.5
          uniform_drop = False

      objective = trial.suggest_categorical("objective", [
          "regression",
          "regression_l1",
          "huber",
          "fair",
          "poisson",
          "quantile",
          "mape"
      ])

      if objective == "huber":
          alpha = trial.suggest_float("alpha", 0.5, 0.99)
      elif objective == "fair":
          fair_c = trial.suggest_float("fair_c", 0.1, 10.0)
          alpha = 0.9
      elif objective == "quantile":
          alpha = trial.suggest_float("alpha", 0.1, 0.9)
          fair_c = 1.0
      else:
          alpha = 0.9
          fair_c = 1.0

      path_smooth = trial.suggest_float("path_smooth", 0.0, 1.0)

      feature_fraction = trial.suggest_float("feature_fraction", 0.5, 1.0)

      early_stopping_rounds = trial.suggest_int("early_stopping_rounds", 10, 50)

      random_state = trial.suggest_int("random_state", 1, 100)

      model_lgbm = LGBMRegressor(
          n_estimators=n_estimators,
          learning_rate=learning_rate,
          max_depth=max_depth,
          num_leaves=num_leaves,
          min_child_samples=min_child_samples,
          min_child_weight=min_child_weight,
          subsample=subsample,
          subsample_freq=subsample_freq,
          colsample_bytree=colsample_bytree,
          reg_alpha=reg_alpha,
          reg_lambda=reg_lambda,
          min_split_gain=min_split_gain,
          max_bin=max_bin,
          min_data_in_bin=min_data_in_bin,
          boosting_type=boosting_type,
          drop_rate=drop_rate if boosting_type == "dart" else 0.1,
          max_drop=max_drop if boosting_type == "dart" else 50,
          skip_drop=skip_drop if boosting_type == "dart" else 0.5,
          uniform_drop=uniform_drop if boosting_type == "dart" else False,
          top_rate=top_rate if boosting_type == "goss" else 0.2,
          other_rate=other_rate if boosting_type == "goss" else 0.1,
          objective=objective,
          alpha=alpha if objective in ["huber", "quantile"] else 0.9,
          fair_c=fair_c if objective == "fair" else 1.0,
          path_smooth=path_smooth,
          feature_fraction=feature_fraction,
          random_state=random_state,
          n_jobs=-1,
          verbose=-1,
          force_col_wise=True,
      )

      model_lgbm.fit(
          x_train,
          y_train,
          eval_set=[(x_val, y_val)],
          callbacks=[]
      )

      y_pred_val = model_lgbm.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0

      max_leaves_for_depth = 2 ** max_depth
      if num_leaves > max_leaves_for_depth:
          penalty += 0.01

      best_iteration = model_lgbm.best_iteration_ if hasattr(model_lgbm, 'best_iteration_') else n_estimators
      if best_iteration < n_estimators * 0.3:
          penalty += 0.01

      if reg_alpha > 5 and reg_lambda > 5:
          penalty += 0.005

      if boosting_type != "goss" and subsample < 0.6:
          penalty += 0.005

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_lightgbm, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      best_params = study.best_params.copy()

      boosting_type = best_params.get('boosting_type')

      if boosting_type != 'dart':
          best_params.pop('drop_rate', None)
          best_params.pop('max_drop', None)
          best_params.pop('skip_drop', None)
          best_params.pop('uniform_drop', None)

      if boosting_type != 'goss':
          best_params.pop('top_rate', None)
          best_params.pop('other_rate', None)

      if boosting_type == 'goss':
          best_params['subsample'] = 1.0
          best_params['subsample_freq'] = 0

      objective = best_params.get('objective')
      if objective not in ['huber', 'quantile']:
          best_params.pop('alpha', None)
      if objective != 'fair':
          best_params.pop('fair_c', None)

      print(best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = LGBMRegressor(**best_params, n_jobs=-1, verbose=-1)
      best_model.fit(
          x_train,
          y_train,
          eval_set=[(x_val, y_val)]
      )

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"\nTest MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nModel information:")
      print(f"Number of estimators set: {best_model.n_estimators}")
      if hasattr(best_model, 'best_iteration_'):
          print(f"Best iteration (early stopping): {best_model.best_iteration_}")
      print(f"Learning rate: {best_model.learning_rate}")
      print(f"Boosting type: {best_model.boosting_type}")
      print(f"Objective: {best_model.objective}")
      print(f"Num leaves: {best_model.num_leaves}")
      print(f"Max depth: {best_model.max_depth}")

      if hasattr(best_model, 'feature_importances_'):
          print(f"\nTop 5 most important features:")
          importances = best_model.feature_importances_
          indices = importances.argsort()[-5:][::-1]
          for i, idx in enumerate(indices, 1):
              print(f"{i}. Feature {idx}: {importances[idx]:.4f}")

      return best_model, study

  return run_optimization()


# --- xgboost ---
def search_xgboost(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["xgboost"]):
  def objective_xgboost(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      learning_rate = trial.suggest_float("learning_rate", 0.001, 0.3, log=True)

      max_depth = trial.suggest_int("max_depth", 3, 15)
      min_child_weight = trial.suggest_int("min_child_weight", 1, 10)

      subsample = trial.suggest_float("subsample", 0.5, 1.0)
      colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0)
      colsample_bylevel = trial.suggest_float("colsample_bylevel", 0.5, 1.0)
      colsample_bynode = trial.suggest_float("colsample_bynode", 0.5, 1.0)

      reg_lambda = trial.suggest_float("reg_lambda", 0.0, 10.0)

      max_delta_step = trial.suggest_int("max_delta_step", 0, 10)
      grow_policy = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])

      if grow_policy == "lossguide":
          max_leaves = trial.suggest_int("max_leaves", 10, 500)
      else:
          max_leaves = 0

      objective = trial.suggest_categorical("objective", [
          "reg:squarederror",
          "reg:squaredlogerror",
          "reg:pseudohubererror",
          "reg:absoluteerror"
      ])

      booster = trial.suggest_categorical("booster", ["gbtree", "gblinear", "dart"])

      if booster == "dart":
          sample_type = trial.suggest_categorical("sample_type", ["uniform", "weighted"])
          normalize_type = trial.suggest_categorical("normalize_type", ["tree", "forest"])
          rate_drop = trial.suggest_float("rate_drop", 0.0, 0.5)
          skip_drop = trial.suggest_float("skip_drop", 0.0, 0.5)
      else:
          sample_type = "uniform"
          normalize_type = "tree"
          rate_drop = 0.0
          skip_drop = 0.0

      early_stopping_rounds = trial.suggest_int("early_stopping_rounds", 10, 50)

      random_state = trial.suggest_int("random_state", 1, 100)

      model_xgb = XGBRegressor(
          n_estimators=n_estimators,
          learning_rate=learning_rate,
          max_depth=max_depth,
          min_child_weight=min_child_weight,
          subsample=subsample,
          colsample_bytree=colsample_bytree,
          colsample_bylevel=colsample_bylevel,
          colsample_bynode=colsample_bynode,
          reg_lambda=reg_lambda,
          max_delta_step=max_delta_step,
          grow_policy=grow_policy,
          max_leaves=max_leaves if grow_policy == "lossguide" else 0,
          objective=objective,
          booster=booster,
          sample_type=sample_type if booster == "dart" else "uniform",
          normalize_type=normalize_type if booster == "dart" else "tree",
          rate_drop=rate_drop if booster == "dart" else 0.0,
          skip_drop=skip_drop if booster == "dart" else 0.0,
          random_state=random_state,
          n_jobs=-1,
          tree_method='auto',
          early_stopping_rounds=early_stopping_rounds,
      )

      model_xgb.fit(
          x_train,
          y_train,
          eval_set=[(x_val, y_val)],
          verbose=False
      )

      y_pred_val = model_xgb.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0

      best_iteration = model_xgb.best_iteration if hasattr(model_xgb, 'best_iteration') else n_estimators
      if best_iteration < n_estimators * 0.3:
          penalty += 0.01

      if colsample_bytree < 0.6 and colsample_bylevel < 0.6:
          penalty += 0.005

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_xgboost, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      best_params = study.best_params.copy()

      if best_params.get("grow_policy") != "lossguide":
          best_params.pop("max_leaves", None)
      if best_params.get("booster") != "dart":
          best_params.pop("sample_type", None)
          best_params.pop("normalize_type", None)
          best_params.pop("rate_drop", None)
          best_params.pop("skip_drop", None)

      print(best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = XGBRegressor(**best_params, n_jobs=-1)
      best_model.fit(
          x_train,
          y_train,
          eval_set=[(x_val, y_val)],
          verbose=False
      )

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"\nTest MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nModel information:")
      print(f"Number of estimators set: {best_model.n_estimators}")
      if hasattr(best_model, "best_iteration"):
          print(f"Best iteration (early stopping): {best_model.best_iteration}")
      print(f"Learning rate: {best_model.learning_rate}")
      print(f"Booster: {best_model.booster}")
      print(f"Objective: {best_model.objective}")

      if hasattr(best_model, "feature_importances_"):
          print(f"\nTop 5 most important features:")
          importances = best_model.feature_importances_
          indices = importances.argsort()[-5:][::-1]
          for i, idx in enumerate(indices, 1):
              print(f"{i}. Feature {idx}: {importances[idx]:.4f}")

      return best_model, study

  return run_optimization()


# --- gradient_boosting ---
def search_gradient_boosting(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["gradient_boosting"]):
  def objective_gradient_boosting(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      learning_rate = trial.suggest_float("learning_rate", 0.001, 0.3, log=True)

      max_depth = trial.suggest_int("max_depth", 3, 15)
      min_samples_split = trial.suggest_int("min_samples_split", 2, 50)
      min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
      max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None, 0.5, 0.7, 0.9])

      max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 10, 500)
      min_impurity_decrease = trial.suggest_float("min_impurity_decrease", 0.0, 0.01)

      subsample = trial.suggest_float("subsample", 0.5, 1.0)

      loss = trial.suggest_categorical("loss", ["squared_error", "absolute_error", "huber", "quantile"])

      if loss == "huber":
          alpha = trial.suggest_float("alpha", 0.1, 0.9)
      elif loss == "quantile":
          alpha = trial.suggest_float("alpha", 0.1, 0.9)
      else:
          alpha = 0.9

      ccp_alpha = trial.suggest_float("ccp_alpha", 0.0, 0.1)

      n_iter_no_change = trial.suggest_int("n_iter_no_change", 5, 20)
      validation_fraction = trial.suggest_float("validation_fraction", 0.1, 0.2)
      tol = trial.suggest_float("tol", 1e-5, 1e-2, log=True)

      random_state = trial.suggest_int("random_state", 1, 100)

      model_gb = GradientBoostingRegressor(
          n_estimators=n_estimators,
          learning_rate=learning_rate,
          max_depth=max_depth,
          min_samples_split=min_samples_split,
          min_samples_leaf=min_samples_leaf,
          max_features=max_features,
          max_leaf_nodes=max_leaf_nodes,
          min_impurity_decrease=min_impurity_decrease,
          subsample=subsample,
          loss=loss,
          alpha=alpha,
          ccp_alpha=ccp_alpha,
          n_iter_no_change=n_iter_no_change,
          validation_fraction=validation_fraction,
          tol=tol,
          random_state=random_state,
      )

      model_gb.fit(x_train, y_train)

      y_pred_val = model_gb.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0

      n_estimators_used = model_gb.n_estimators_

      if n_estimators_used < n_estimators * 0.5:
          penalty += 0.005

      if learning_rate < 0.01 and n_estimators > 500:
          penalty += 0.01

      if subsample < 0.6:
          penalty += (0.6 - subsample) * 0.05

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_gradient_boosting, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      print(study.best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = GradientBoostingRegressor(**study.best_params)
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"\nTest MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nModel information:")
      print(f"Number of estimators set: {best_model.n_estimators}")
      print(f"Number of estimators used: {best_model.n_estimators_}")
      print(f"Learning rate: {best_model.learning_rate}")
      print(f"Loss function: {best_model.loss}")
      print(f"Subsample: {best_model.subsample}")

      train_score = best_model.score(x_train, y_train)
      val_score = best_model.score(x_val, y_val)
      print(f"\nR² Score - Train: {train_score:.4f}, Validation: {val_score:.4f}")

      if hasattr(best_model, 'feature_importances_'):
          print(f"\nTop 5 most important features:")
          importances = best_model.feature_importances_
          indices = importances.argsort()[-5:][::-1]
          for i, idx in enumerate(indices, 1):
              print(f"{i}. Feature {idx}: {importances[idx]:.4f}")

      return best_model, study

  return run_optimization()


# --- svr ---
def search_svr(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["svr"]):
  def objective_svr(trial):

      kernel = trial.suggest_categorical("kernel", ["linear", "poly", "rbf", "sigmoid"])

      C = trial.suggest_float("C", 0.01, 1000.0, log=True)

      epsilon = trial.suggest_float("epsilon", 0.001, 1.0, log=True)

      if kernel == "poly":
          degree = trial.suggest_int("degree", 2, 5)
          coef0 = trial.suggest_float("coef0", 0.0, 10.0)
          gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
      elif kernel in ["rbf", "sigmoid"]:
          gamma = trial.suggest_categorical("gamma_choice", ["scale", "auto", "custom"])
          if gamma == "custom":
              gamma = trial.suggest_float("gamma_value", 1e-5, 1.0, log=True)
          degree = 3
          coef0 = 0.0
          if kernel == "sigmoid":
              coef0 = trial.suggest_float("coef0", 0.0, 10.0)
      else:
          gamma = "scale"
          degree = 3
          coef0 = 0.0

      tol = trial.suggest_float("tol", 1e-5, 1e-2, log=True)

      shrinking = trial.suggest_categorical("shrinking", [True, False])

      cache_size = trial.suggest_int("cache_size", 200, 2000, step=200)

      model_svr = SVR(
          kernel=kernel,
          C=C,
          epsilon=epsilon,
          degree=degree if kernel == "poly" else 3,
          gamma=gamma if isinstance(gamma, str) else gamma,
          coef0=coef0,
          tol=tol,
          shrinking=shrinking,
          cache_size=cache_size,
      )

      model_svr.fit(x_train, y_train)

      y_pred_val = model_svr.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0

      num_support_vectors = len(model_svr.support_)
      total_samples = len(x_train)
      support_ratio = num_support_vectors / total_samples

      if support_ratio > 0.7:
          penalty += (support_ratio - 0.7) * 0.1

      if kernel == "poly" and C > 100:
          penalty += 0.01

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_svr, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      best_params = study.best_params.copy()

      if best_params.get('kernel') == 'rbf' or best_params.get('kernel') == 'sigmoid':
          if best_params.get('gamma_choice') == 'custom':
              best_params['gamma'] = best_params.pop('gamma_value')
              best_params.pop('gamma_choice')
          else:
              best_params['gamma'] = best_params.pop('gamma_choice')

      print(best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = SVR(**best_params)
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"\nTest MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nModel information:")
      print(f"Kernel: {best_model.kernel}")
      print(f"Number of support vectors: {len(best_model.support_)}")
      print(f"Fraction of support vectors: {len(best_model.support_) / len(x_train):.2%}")

      return best_model, study

  return run_optimization()


# --- adaboost ---
def search_adaboost(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["adaboost"]):
  def objective_adaboost(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      learning_rate = trial.suggest_float("learning_rate", 0.01, 2.0, log=True)
      loss = trial.suggest_categorical("loss", ["linear", "square", "exponential"])

      base_max_depth = trial.suggest_int("base_max_depth", 1, 10)
      base_min_samples_split = trial.suggest_int("base_min_samples_split", 2, 20)
      base_min_samples_leaf = trial.suggest_int("base_min_samples_leaf", 1, 10)
      base_max_features = trial.suggest_categorical("base_max_features", ["sqrt", "log2", None, 0.5, 0.7, 0.9])

      base_max_leaf_nodes = trial.suggest_int("base_max_leaf_nodes", 5, 100)
      base_min_impurity_decrease = trial.suggest_float("base_min_impurity_decrease", 0.0, 0.01)

      random_state = trial.suggest_int("random_state", 1, 100)

      base_estimator = DecisionTreeRegressor(
          max_depth=base_max_depth,
          min_samples_split=base_min_samples_split,
          min_samples_leaf=base_min_samples_leaf,
          max_features=base_max_features,
          max_leaf_nodes=base_max_leaf_nodes,
          min_impurity_decrease=base_min_impurity_decrease,
          random_state=random_state,
      )

      model_ada = AdaBoostRegressor(
          estimator=base_estimator,
          n_estimators=n_estimators,
          learning_rate=learning_rate,
          loss=loss,
          random_state=random_state,
      )

      model_ada.fit(x_train, y_train)

      y_pred_val = model_ada.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0

      if learning_rate > 1.0 and n_estimators > 500:
          penalty += 0.01

      if n_estimators > 800:
          penalty += (n_estimators - 800) * 0.00001

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_adaboost, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      print(study.best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_params = study.best_params
      base_estimator = DecisionTreeRegressor(
          max_depth=best_params['base_max_depth'],
          min_samples_split=best_params['base_min_samples_split'],
          min_samples_leaf=best_params['base_min_samples_leaf'],
          max_features=best_params['base_max_features'],
          max_leaf_nodes=best_params['base_max_leaf_nodes'],
          min_impurity_decrease=best_params['base_min_impurity_decrease'],
          random_state=best_params['random_state'],
      )

      best_model = AdaBoostRegressor(
          estimator=base_estimator,
          n_estimators=best_params['n_estimators'],
          learning_rate=best_params['learning_rate'],
          loss=best_params['loss'],
          random_state=best_params['random_state'],
      )
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"\nTest MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nModel information:")
      print(f"Number of estimators: {len(best_model.estimators_)}")
      print(f"Learning rate: {best_model.learning_rate}")
      print(f"Loss function: {best_model.loss}")

      return best_model, study

  return run_optimization()


# --- decision_tree ---
def search_decision_tree(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["decision_tree"]):
  def objective_decision_tree(trial):

      max_depth = trial.suggest_int("max_depth", 3, 30)
      min_samples_split = trial.suggest_int("min_samples_split", 2, 50)
      min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
      max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None, 0.5, 0.7, 0.9])

      max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 10, 1000)
      min_impurity_decrease = trial.suggest_float("min_impurity_decrease", 0.0, 0.01)
      min_weight_fraction_leaf = trial.suggest_float("min_weight_fraction_leaf", 0.0, 0.1)

      criterion = trial.suggest_categorical("criterion", ["squared_error", "friedman_mse", "absolute_error", "poisson"])

      splitter = trial.suggest_categorical("splitter", ["best", "random"])

      ccp_alpha = trial.suggest_float("ccp_alpha", 0.0, 0.1)

      random_state = trial.suggest_int("random_state", 1, 100)

      model_dt = DecisionTreeRegressor(
          max_depth=max_depth,
          min_samples_split=min_samples_split,
          min_samples_leaf=min_samples_leaf,
          max_features=max_features,
          max_leaf_nodes=max_leaf_nodes,
          min_impurity_decrease=min_impurity_decrease,
          min_weight_fraction_leaf=min_weight_fraction_leaf,
          criterion=criterion,
          splitter=splitter,
          ccp_alpha=ccp_alpha,
          random_state=random_state,
      )

      model_dt.fit(x_train, y_train)

      y_pred_val = model_dt.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0
      num_leaf_nodes = model_dt.get_n_leaves()
      tree_depth = model_dt.get_depth()

      if num_leaf_nodes > 500:
          penalty += (num_leaf_nodes - 500) * 0.0001
      if tree_depth > 20:
          penalty += (tree_depth - 20) * 0.001

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_decision_tree, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      print(study.best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = DecisionTreeRegressor(**study.best_params)
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"Test MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      print(f"\nTree information:")
      print(f"Number of leaves: {best_model.get_n_leaves()}")
      print(f"Depth: {best_model.get_depth()}")

      return best_model, study

  return run_optimization()


# --- extra_trees ---
def search_extra_trees(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["extra_trees"]):
  def objective_extra_trees(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      max_depth = trial.suggest_int("max_depth", 3, 30)
      min_samples_split = trial.suggest_int("min_samples_split", 2, 50)
      min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
      max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None, 0.5, 0.7, 0.9])
      bootstrap = trial.suggest_categorical("bootstrap", [True, False])

      max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 10, 1000)
      min_impurity_decrease = trial.suggest_float("min_impurity_decrease", 0.0, 0.01)

      min_weight_fraction_leaf = trial.suggest_float("min_weight_fraction_leaf", 0.0, 0.1)

      max_samples = None
      if bootstrap:
          max_samples = trial.suggest_float("max_samples", 0.5, 1.0)

      oob_score = bootstrap

      random_state = trial.suggest_int("random_state", 1, 100)

      model_et = ExtraTreesRegressor(
          n_estimators=n_estimators,
          max_depth=max_depth,
          min_samples_split=min_samples_split,
          min_samples_leaf=min_samples_leaf,
          max_features=max_features,
          bootstrap=bootstrap,
          max_samples=max_samples,
          max_leaf_nodes=max_leaf_nodes,
          min_impurity_decrease=min_impurity_decrease,
          min_weight_fraction_leaf=min_weight_fraction_leaf,
          oob_score=oob_score,
          random_state=random_state,
      )

      model_et.fit(x_train, y_train)

      y_pred_val = model_et.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0
      if hasattr(model_et, 'oob_score_') and model_et.oob_score_ is not None:
          oob_mse = -model_et.oob_score_
          if mse > oob_mse * 1.1:
              penalty = (mse - oob_mse) * 0.1

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_extra_trees, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      print(study.best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = ExtraTreesRegressor(**study.best_params)
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"Test MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      return best_model, study

  return run_optimization()


# --- random_forest ---
def search_random_forest(x_train, y_train, x_val, y_val, x_test, y_test, n_trials=N_TRIALS["random_forest"]):
  def objective_random_forest(trial):

      n_estimators = trial.suggest_int("n_estimators", 50, 1000)
      max_depth = trial.suggest_int("max_depth", 3, 30)
      min_samples_split = trial.suggest_int("min_samples_split", 2, 50)
      min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 20)
      max_features = trial.suggest_categorical("max_features", ["sqrt", "log2", None, 0.5, 0.7, 0.9])
      bootstrap = trial.suggest_categorical("bootstrap", [True, False])

      max_leaf_nodes = trial.suggest_int("max_leaf_nodes", 10, 1000)
      min_impurity_decrease = trial.suggest_float("min_impurity_decrease", 0.0, 0.01)

      max_samples = None
      if bootstrap:
          max_samples = trial.suggest_float("max_samples", 0.5, 1.0)

      oob_score = bootstrap

      random_state = trial.suggest_int("random_state", 1, 100)

      model_rf = RandomForestRegressor(
          n_estimators=n_estimators,
          max_depth=max_depth,
          min_samples_split=min_samples_split,
          min_samples_leaf=min_samples_leaf,
          max_features=max_features,
          bootstrap=bootstrap,
          max_samples=max_samples,
          max_leaf_nodes=max_leaf_nodes,
          min_impurity_decrease=min_impurity_decrease,
          oob_score=oob_score,
          random_state=random_state,
      )

      model_rf.fit(x_train, y_train)

      y_pred_val = model_rf.predict(x_val)

      mse = mean_squared_error(y_val, y_pred_val)

      penalty = 0
      if hasattr(model_rf, 'oob_score_') and model_rf.oob_score_ is not None:
          oob_mse = -model_rf.oob_score_
          if mse > oob_mse * 1.1:
              penalty = (mse - oob_mse) * 0.1

      return mse + penalty

  def run_optimization():
      study = optuna.create_study(direction='minimize')

      study.optimize(objective_random_forest, show_progress_bar=True, n_trials=n_trials)

      print("Best parameters:")
      print(study.best_params)
      print(f"Best MSE: {study.best_value:.4f}")

      best_model = RandomForestRegressor(**study.best_params)
      best_model.fit(x_train, y_train)

      y_pred_test = best_model.predict(x_test)
      mse_test = mean_squared_error(y_test, y_pred_test)
      mae_test = mean_absolute_error(y_test, y_pred_test)

      print(f"Test MSE: {mse_test:.4f}")
      print(f"Test MAE: {mae_test:.4f}")

      return best_model, study

  return run_optimization()


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # read and write in the folder of this file
    args = sys.argv[1:] or [ALGORITHM, RESPONSE]
    if args[0] == 'screening':
        for name in RESPONSES:
            print(f'===== {name} =====')
            x, y = dataset(name)
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1275, random_state=42)  # as in the original
            screening(x_train, y_train.ravel(), x_test, y_test.ravel())
    else:
        algorithm, name = args[:2]
        x, y = dataset(name)
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.15, random_state=42)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.15, random_state=42)
        n = int(args[2]) if len(args) > 2 else N_TRIALS[algorithm]
        globals()[f'search_{algorithm}'](x_train, y_train.ravel(), x_val, y_val.ravel(), x_test, y_test.ravel(), n_trials=n)
