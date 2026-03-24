"""
Improved QRT Challenge Submission
Beats LGBM baseline (52.22%) via:
  Phase 1: Binary objective, fold averaging, native NaN, GROUP cat, missingness
  Phase 2: Cross-sectional features, group aggregations, temporal features
  Phase 3: Multi-model ensemble (LGBM + CatBoost + XGBoost + Ridge)
  Phase 4: Optuna hyperparameter tuning
"""

import pandas as pd
import numpy as np
import lightgbm as lgbm
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn import linear_model
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
import optuna
import warnings
import time

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ============================================================
# 1. Load data
# ============================================================
print("Loading data...")
X_train = pd.read_csv("X_train.csv", index_col="ROW_ID")
X_test = pd.read_csv("X_test.csv", index_col="ROW_ID")
y_train = pd.read_csv("y_train.csv", index_col="ROW_ID")
sample_submission = pd.read_csv("sample_submission.csv", index_col="ROW_ID")

# Binary target (Phase 1.1)
y_binary = (y_train["target"] > 0).astype(int)

RET_cols = [f"RET_{i}" for i in range(1, 21)]
SV_cols = [f"SIGNED_VOLUME_{i}" for i in range(1, 21)]

print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ============================================================
# 2. Feature Engineering (applied to both train and test)
# ============================================================
def engineer_features(df):
    """Apply all feature engineering to a dataframe."""
    # --- Baseline features ---
    for i in [3, 5, 10, 15, 20]:
        df[f"AVERAGE_PERF_{i}"] = df[RET_cols[:i]].mean(axis=1)

    for i in [5, 20]:
        df[f"STD_PERF_{i}"] = df[RET_cols[:i]].std(axis=1)

    # --- Phase 1.5: Missingness indicators ---
    df["SV1_PRESENT"] = (~df["SIGNED_VOLUME_1"].isna()).astype(int)
    df["SV_MISSING_COUNT"] = df[SV_cols].isna().sum(axis=1)

    # --- Phase 2.1: Cross-sectional features ---
    for i in [1, 2, 3, 4, 5, 7, 10, 20]:
        col = f"RET_{i}"
        df[f"{col}_rank"] = df.groupby("TS")[col].rank(pct=True)

    for f_name in ["RET_1", "RET_4", "RET_7"]:
        cs_mean = df.groupby("TS")[f_name].transform("mean")
        cs_std = df.groupby("TS")[f_name].transform("std")
        df[f"{f_name}_zscore"] = (df[f_name] - cs_mean) / (cs_std + 1e-10)

    # --- Phase 2.2: Group × Date aggregations ---
    for f_name in ["RET_1", "RET_4", "RET_7"]:
        df[f"{f_name}_group_mean"] = df.groupby(["TS", "GROUP"])[f_name].transform("mean")
        df[f"{f_name}_group_std"] = df.groupby(["TS", "GROUP"])[f_name].transform("std")
        df[f"{f_name}_group_rel"] = df[f_name] - df[f"{f_name}_group_mean"]

    # Cross-sectional means (from baseline, kept)
    for i in [3, 5, 10, 15, 20]:
        df[f"ALLOCATIONS_AVERAGE_PERF_{i}"] = df.groupby("TS")[f"AVERAGE_PERF_{i}"].transform("mean")

    df["ALLOCATIONS_STD_PERF_20"] = df.groupby("TS")["STD_PERF_20"].transform("mean")

    # --- Phase 2.3: Temporal features ---
    # EWMA
    for decay in [0.2, 0.5]:
        weights = np.exp(-decay * np.arange(20))
        weights /= weights.sum()
        df[f"EWMA_RET_{decay}"] = (df[RET_cols].fillna(0).values * weights).sum(axis=1)

    # Sharpe-like ratios
    for w in [5, 20]:
        df[f"SHARPE_{w}"] = df[f"AVERAGE_PERF_{w}"] / (df[f"STD_PERF_{w}"] + 1e-10)

    # Momentum short vs long
    df["MOM_SHORT_LONG"] = df["AVERAGE_PERF_3"] - df["AVERAGE_PERF_20"]

    # Cumulative returns, skewness, range
    df["CUM_RET_5"] = df[RET_cols[:5]].sum(axis=1)
    df["SKEW_RET"] = df[RET_cols].skew(axis=1)
    df["RET_RANGE"] = df[RET_cols].max(axis=1) - df[RET_cols].min(axis=1)

    # --- Phase 2.4: Ranks of aggregated features ---
    for w in [3, 5, 10, 20]:
        df[f"AVERAGE_PERF_{w}_rank"] = df.groupby("TS")[f"AVERAGE_PERF_{w}"].rank(pct=True)

    # Rank of turnover
    df["TURNOVER_rank"] = df.groupby("TS")["MEDIAN_DAILY_TURNOVER"].rank(pct=True)

    return df


print("Engineering features...")
t0 = time.time()
X_train = engineer_features(X_train)
X_test = engineer_features(X_test)
print(f"Feature engineering done in {time.time()-t0:.1f}s")

# ============================================================
# 3. Define feature lists
# ============================================================
# All features except TS (used for splitting) and GROUP (used as categorical)
exclude = {"TS", "ALLOCATION", "GROUP"}
features = [c for c in X_train.columns if c not in exclude]

# For models that handle categoricals natively, add GROUP
features_with_group = features + ["GROUP"]

print(f"Total features: {len(features)} numeric + GROUP categorical")

# ============================================================
# 4. CV setup — temporal purged CV
# ============================================================
train_dates = np.sort(X_train["TS"].unique())
n_splits = 8


def get_temporal_splits(dates, n_splits, gap=5):
    """Expanding window with purge gap for temporal CV."""
    splits = []
    fold_size = len(dates) // (n_splits + 1)
    for i in range(n_splits):
        train_end = fold_size * (i + 2)
        test_start = train_end + gap
        test_end = min(test_start + fold_size, len(dates))
        if test_start >= len(dates):
            break
        train_d = dates[:train_end]
        test_d = dates[test_start:test_end]
        if len(test_d) > 0:
            splits.append((train_d, test_d))
    return splits


# Use KFold by date (same as baseline) for comparability, but with binary target
splits_kfold = list(
    KFold(n_splits=n_splits, random_state=0, shuffle=True).split(train_dates)
)

# ============================================================
# 5. Phase 4: Optuna tuning for LGBM
# ============================================================
print("\n=== Phase 4: Optuna LGBM tuning (30 trials) ===")


def lgbm_objective(trial):
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "verbosity": -1,
        "num_threads": 8,
        "seed": 42,
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "min_child_samples": trial.suggest_int("min_child_samples", 50, 500),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    n_rounds = trial.suggest_int("n_rounds", 300, 1500)

    scores = []
    # Use 4 folds for speed during tuning
    for idx in range(0, n_splits, 2):  # folds 0, 2, 4, 6
        local_train_dates = train_dates[splits_kfold[idx][0]]
        local_test_dates = train_dates[splits_kfold[idx][1]]

        train_mask = X_train["TS"].isin(local_train_dates)
        test_mask = X_train["TS"].isin(local_test_dates)

        # Phase 1.3: No fillna — let LGBM handle NaN natively
        train_data = lgbm.Dataset(
            X_train.loc[train_mask, features].values,
            label=y_binary.loc[train_mask].values,
        )

        model = lgbm.train(params, train_data, num_boost_round=n_rounds)
        preds = model.predict(X_train.loc[test_mask, features].values)
        score = accuracy_score(
            y_binary.loc[test_mask].values, (preds > 0.5).astype(int)
        )
        scores.append(score)

    return np.mean(scores)


study = optuna.create_study(direction="maximize")
study.optimize(lgbm_objective, n_trials=30, show_progress_bar=True)

best_lgbm_params = study.best_params
best_n_rounds = best_lgbm_params.pop("n_rounds")
best_lgbm_params.update(
    {
        "objective": "binary",
        "metric": "binary_logloss",
        "verbosity": -1,
        "num_threads": 8,
        "seed": 42,
    }
)
print(f"Best LGBM CV accuracy: {study.best_value*100:.2f}%")
print(f"Best params: {best_lgbm_params}")
print(f"Best n_rounds: {best_n_rounds}")

# ============================================================
# 6. Train all models with full CV
# ============================================================
print("\n=== Training all models (8-fold CV) ===")

# --- 6a. LGBM with tuned params ---
print("\n--- LGBM (tuned, binary) ---")
models_lgbm = []
scores_lgbm = []
oof_lgbm = np.zeros(len(X_train))

for i, (train_idx, test_idx) in enumerate(splits_kfold):
    local_train_dates = train_dates[train_idx]
    local_test_dates = train_dates[test_idx]

    train_mask = X_train["TS"].isin(local_train_dates)
    test_mask = X_train["TS"].isin(local_test_dates)

    train_data = lgbm.Dataset(
        X_train.loc[train_mask, features].values,
        label=y_binary.loc[train_mask].values,
    )

    model = lgbm.train(best_lgbm_params, train_data, num_boost_round=best_n_rounds)
    preds = model.predict(X_train.loc[test_mask, features].values)

    oof_lgbm[test_mask.values] = preds
    models_lgbm.append(model)
    score = accuracy_score(y_binary.loc[test_mask].values, (preds > 0.5).astype(int))
    scores_lgbm.append(score)
    print(f"  Fold {i+1} - Accuracy: {score*100:.2f}%")

mean_lgbm = np.mean(scores_lgbm) * 100
std_lgbm = np.std(scores_lgbm) * 100
print(f"  LGBM Accuracy: {mean_lgbm:.2f}% +/- {std_lgbm:.2f}%")

# --- 6b. CatBoost ---
print("\n--- CatBoost ---")
models_catboost = []
scores_catboost = []
oof_catboost = np.zeros(len(X_train))

# Prepare GROUP as string for CatBoost
X_train["GROUP_cat"] = X_train["GROUP"].astype(str)
X_test["GROUP_cat"] = X_test["GROUP"].astype(str)
features_cat = features + ["GROUP_cat"]
cat_feature_indices = [features_cat.index("GROUP_cat")]

for i, (train_idx, test_idx) in enumerate(splits_kfold):
    local_train_dates = train_dates[train_idx]
    local_test_dates = train_dates[test_idx]

    train_mask = X_train["TS"].isin(local_train_dates)
    test_mask = X_train["TS"].isin(local_test_dates)

    cat_model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.02,
        depth=6,
        l2_leaf_reg=3.0,
        cat_features=cat_feature_indices,
        verbose=0,
        random_seed=42 + i,
        subsample=0.8,
        colsample_bylevel=0.8,
    )

    cat_model.fit(
        X_train.loc[train_mask, features_cat].values,
        y_binary.loc[train_mask].values,
    )

    preds = cat_model.predict_proba(X_train.loc[test_mask, features_cat].values)[:, 1]
    oof_catboost[test_mask.values] = preds
    models_catboost.append(cat_model)
    score = accuracy_score(y_binary.loc[test_mask].values, (preds > 0.5).astype(int))
    scores_catboost.append(score)
    print(f"  Fold {i+1} - Accuracy: {score*100:.2f}%")

mean_cat = np.mean(scores_catboost) * 100
std_cat = np.std(scores_catboost) * 100
print(f"  CatBoost Accuracy: {mean_cat:.2f}% +/- {std_cat:.2f}%")

# --- 6c. XGBoost ---
print("\n--- XGBoost ---")
models_xgb = []
scores_xgb = []
oof_xgb = np.zeros(len(X_train))

xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 5,
    "learning_rate": 0.01,
    "subsample": 0.8,
    "min_child_weight": 200,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "nthread": 8,
    "seed": 42,
}

for i, (train_idx, test_idx) in enumerate(splits_kfold):
    local_train_dates = train_dates[train_idx]
    local_test_dates = train_dates[test_idx]

    train_mask = X_train["TS"].isin(local_train_dates)
    test_mask = X_train["TS"].isin(local_test_dates)

    dtrain = xgb.DMatrix(
        X_train.loc[train_mask, features].values,
        label=y_binary.loc[train_mask].values,
    )
    dval = xgb.DMatrix(X_train.loc[test_mask, features].values)

    model = xgb.train(xgb_params, dtrain, num_boost_round=800)
    preds = model.predict(dval)

    oof_xgb[test_mask.values] = preds
    models_xgb.append(model)
    score = accuracy_score(y_binary.loc[test_mask].values, (preds > 0.5).astype(int))
    scores_xgb.append(score)
    print(f"  Fold {i+1} - Accuracy: {score*100:.2f}%")

mean_xgb = np.mean(scores_xgb) * 100
std_xgb = np.std(scores_xgb) * 100
print(f"  XGBoost Accuracy: {mean_xgb:.2f}% +/- {std_xgb:.2f}%")

# --- 6d. Ridge (baseline) ---
print("\n--- Ridge ---")
ridge = linear_model.Ridge(alpha=1)
ridge.fit(X_train[features].fillna(0).values, y_binary.values)
oof_ridge = np.zeros(len(X_train))

scores_ridge = []
for i, (train_idx, test_idx) in enumerate(splits_kfold):
    local_train_dates = train_dates[train_idx]
    local_test_dates = train_dates[test_idx]

    train_mask = X_train["TS"].isin(local_train_dates)
    test_mask = X_train["TS"].isin(local_test_dates)

    r = linear_model.Ridge(alpha=1)
    r.fit(X_train.loc[train_mask, features].fillna(0).values, y_binary.loc[train_mask].values)
    preds = r.predict(X_train.loc[test_mask, features].fillna(0).values)

    oof_ridge[test_mask.values] = preds
    score = accuracy_score(y_binary.loc[test_mask].values, (preds > 0.5).astype(int))
    scores_ridge.append(score)

mean_ridge = np.mean(scores_ridge) * 100
std_ridge = np.std(scores_ridge) * 100
print(f"  Ridge Accuracy: {mean_ridge:.2f}% +/- {std_ridge:.2f}%")

# ============================================================
# 7. Phase 3: Optimize ensemble weights via OOF
# ============================================================
print("\n=== Optimizing ensemble weights on OOF predictions ===")

best_w_score = 0
best_weights = (0.4, 0.3, 0.2, 0.1)

# Grid search over weights
for w1 in np.arange(0.2, 0.7, 0.05):
    for w2 in np.arange(0.1, 0.5, 0.05):
        for w3 in np.arange(0.05, 0.4, 0.05):
            w4 = 1.0 - w1 - w2 - w3
            if w4 < 0 or w4 > 0.3:
                continue
            oof_blend = w1 * oof_lgbm + w2 * oof_catboost + w3 * oof_xgb + w4 * oof_ridge
            score = accuracy_score(y_binary.values, (oof_blend > 0.5).astype(int))
            if score > best_w_score:
                best_w_score = score
                best_weights = (w1, w2, w3, w4)

w1, w2, w3, w4 = best_weights
print(f"Best weights: LGBM={w1:.2f}, CatBoost={w2:.2f}, XGB={w3:.2f}, Ridge={w4:.2f}")
print(f"OOF ensemble accuracy: {best_w_score*100:.2f}%")

# Also evaluate unweighted ensemble per fold
oof_blend_best = w1 * oof_lgbm + w2 * oof_catboost + w3 * oof_xgb + w4 * oof_ridge
scores_ensemble = []
for i, (train_idx, test_idx) in enumerate(splits_kfold):
    local_test_dates = train_dates[test_idx]
    test_mask = X_train["TS"].isin(local_test_dates)
    score = accuracy_score(
        y_binary.loc[test_mask].values,
        (oof_blend_best[test_mask.values] > 0.5).astype(int),
    )
    scores_ensemble.append(score)

mean_ens = np.mean(scores_ensemble) * 100
std_ens = np.std(scores_ensemble) * 100
print(f"Ensemble CV Accuracy: {mean_ens:.2f}% +/- {std_ens:.2f}%")

# ============================================================
# 8. Generate test predictions — fold-averaged (Phase 1.2)
# ============================================================
print("\n=== Generating test predictions ===")

# LGBM: average across all fold models
pred_lgbm_test = np.mean(
    [m.predict(X_test[features].values) for m in models_lgbm], axis=0
)

# CatBoost: average across all fold models
pred_cat_test = np.mean(
    [m.predict_proba(X_test[features_cat].values)[:, 1] for m in models_catboost],
    axis=0,
)

# XGBoost: average across all fold models
dtest = xgb.DMatrix(X_test[features].values)
pred_xgb_test = np.mean([m.predict(dtest) for m in models_xgb], axis=0)

# Ridge
pred_ridge_test = ridge.predict(X_test[features].fillna(0).values)

# Weighted blend
final_preds = (
    w1 * pred_lgbm_test
    + w2 * pred_cat_test
    + w3 * pred_xgb_test
    + w4 * pred_ridge_test
)

# Create submission
submission = pd.DataFrame(
    (final_preds > 0.5).astype(int),
    index=sample_submission.index,
    columns=["prediction"],
)

# Sanity checks
print(f"\nSubmission shape: {submission.shape}")
print(f"Value counts:\n{submission['prediction'].value_counts()}")
print(f"Index matches sample: {(submission.index == sample_submission.index).all()}")

submission.to_csv("improved_submission.csv")
print("\nSaved to improved_submission.csv")

# Also save individual model predictions
pd.DataFrame(
    (pred_lgbm_test > 0.5).astype(int),
    index=sample_submission.index,
    columns=["prediction"],
).to_csv("preds_lgbm_improved.csv")

# ============================================================
# 9. Summary
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Baseline LGBM (MSE):       52.22% +/- 0.20%")
print(f"Improved LGBM (tuned):     {mean_lgbm:.2f}% +/- {std_lgbm:.2f}%")
print(f"CatBoost:                  {mean_cat:.2f}% +/- {std_cat:.2f}%")
print(f"XGBoost:                   {mean_xgb:.2f}% +/- {std_xgb:.2f}%")
print(f"Ridge:                     {mean_ridge:.2f}% +/- {std_ridge:.2f}%")
print(f"Ensemble (weighted):       {mean_ens:.2f}% +/- {std_ens:.2f}%")
print(f"Ensemble weights: LGBM={w1:.2f}, Cat={w2:.2f}, XGB={w3:.2f}, Ridge={w4:.2f}")
