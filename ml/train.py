"""
XGBoost / LightGBM / CatBoost LambdaRank 训练 + Expanding Window CV

用每周 query group 训练排序模型，按年做 expanding window cross-validation。
支持 LightGBM (lambdarank)、XGBoost (rank:ndcg)、CatBoost (YetiRank)。
"""
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODEL_DIR = Path(__file__).parent / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Model selection
_USE_XGB = False
_USE_LGB = False
_USE_CB = False

try:
    import lightgbm as lgb
    _USE_LGB = True
except (ImportError, OSError):
    pass

if not _USE_LGB:
    try:
        import xgboost as xgb
        _USE_XGB = True
    except ImportError:
        pass

try:
    import catboost as cb
    _USE_CB = True
except ImportError:
    pass

_AVAILABLE = []
if _USE_LGB:
    _AVAILABLE.append("lgb")
if _USE_XGB:
    _AVAILABLE.append("xgb")
if _USE_CB:
    _AVAILABLE.append("catboost")

if not _AVAILABLE:
    raise ImportError("需要 XGBoost、LightGBM 或 CatBoost 中至少一个")

print(f"[train] 可用: {', '.join(_AVAILABLE)}")


DEFAULT_PARAMS_XGB = {
    "objective": "rank:ndcg",
    "eval_metric": ["ndcg@3", "ndcg@5", "ndcg@10"],
    "max_depth": 6,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "early_stopping_rounds": 50,
    "verbosity": 0,
    "seed": 42,
}

DEFAULT_PARAMS_LGB = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [3, 5, 10],
    "num_leaves": 63,
    "learning_rate": 0.03,
    "n_estimators": 500,
    "min_child_samples": 50,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "early_stopping_rounds": 50,
    "verbosity": -1,
    "seed": 42,
    "label_gain": [0, 1, 3, 7, 15],  # gains for labels [1,2,3,4,5]
}

DEFAULT_PARAMS_CB = {
    "loss_function": "YetiRank",
    "custom_metric": ["NDCG:top=3", "NDCG:top=5", "NDCG:top=10"],
    "depth": 6,
    "learning_rate": 0.03,
    "iterations": 500,
    "min_data_in_leaf": 30,
    "l2_leaf_reg": 3.0,
    "random_seed": 42,
    "verbose": False,
}


def _prepare_data(X: pd.DataFrame) -> pd.DataFrame:
    """填充 NaN，只保留数值列"""
    X_filled = X.fillna(0.0).copy()
    return X_filled.select_dtypes(include=[np.number])


def expanding_window_cv(
    X: pd.DataFrame,
    y_disc: pd.Series,
    groups: np.ndarray,
    years: np.ndarray,
    y_cont: Optional[pd.Series] = None,
    model_type: str = "lgb",
    verbose: bool = True,
) -> List[Dict]:
    """
    Expanding window walk-forward cross-validation by year.

    y_disc: discrete labels [0,4] for LGB/XGB training
    y_cont: continuous labels (0,1] for NDCG evaluation (and CatBoost training)
    model_type: "lgb", "xgb", or "catboost"
    """
    if model_type not in _AVAILABLE:
        raise ValueError(f"模型类型 {model_type} 不可用，可选: {_AVAILABLE}")

    unique_years = sorted(np.unique(years))

    if len(unique_years) < 4:
        raise ValueError(f"年份不足: {unique_years}, 至少需要 4 年")

    if y_cont is None:
        y_cont = y_disc

    results = []

    for fold_idx, val_year in enumerate(unique_years[3:]):
        train_years = unique_years[:3 + fold_idx]
        train_mask = np.isin(years, train_years)
        val_mask = years == val_year

        # _prepare_data 在切分后调用，避免未来统计量泄露到验证集
        X_train = _prepare_data(X[train_mask])
        X_val = _prepare_data(X[val_mask])
        y_val_cont = y_cont[val_mask]
        train_groups = groups[train_mask]
        val_groups = groups[val_mask]

        if model_type == "catboost":
            # CatBoost YetiRank 直接用连续 label 训练
            y_train_cb = y_cont[train_mask]
            y_val_cb = y_cont[val_mask]
        else:
            y_train_cb = y_disc[train_mask]
            y_val_cb = y_disc[val_mask]

        if verbose:
            print(f"\nFold {fold_idx + 1}: Train {train_years} → Val {val_year}")
            print(f"  Train: {len(X_train)} samples, "
                  f"{len(np.unique(train_groups))} groups")
            print(f"  Val:   {len(X_val)} samples, "
                  f"{len(np.unique(val_groups))} groups")

        if model_type == "lgb":
            model, ndcg_scores = _train_lgb_fold(
                X_train, y_train_cb, train_groups,
                X_val, y_val_cb, val_groups, y_val_cont,
            )
        elif model_type == "catboost":
            model, ndcg_scores = _train_cb_fold(
                X_train, y_train_cb, train_groups,
                X_val, y_val_cb, val_groups, y_val_cont,
            )
        else:
            model, ndcg_scores = _train_xgb_fold(
                X_train, y_train_cb, train_groups,
                X_val, y_val_cb, val_groups, y_val_cont,
            )

        # Feature importance
        if model_type == "lgb":
            imp_df = pd.DataFrame({
                "feature": X_train.columns,
                "gain": model.feature_importance(importance_type="gain"),
            }).sort_values("gain", ascending=False)
            top_features = imp_df.head(10)["feature"].tolist()
        elif model_type == "catboost":
            imp = model.get_feature_importance(
                type="PredictionValuesChange")
            imp_df = pd.DataFrame({
                "feature": X_train.columns,
                "gain": imp,
            }).sort_values("gain", ascending=False)
            top_features = imp_df.head(10)["feature"].tolist()
        else:
            imp = model.get_booster().get_score(importance_type="gain")
            top_features = sorted(imp, key=imp.get, reverse=True)[:10]

        fold_result = {
            "fold": fold_idx + 1,
            "train_years": [int(y) for y in train_years],
            "val_year": int(val_year),
            "ndcg_3": float(ndcg_scores.get(3, 0)),
            "ndcg_5": float(ndcg_scores.get(5, 0)),
            "ndcg_10": float(ndcg_scores.get(10, 0)),
            "n_train": len(X_train),
            "n_val": len(X_val),
            "top10_features": top_features,
        }
        results.append(fold_result)

        # Save fold model
        if model_type == "lgb":
            fold_path = MODEL_DIR / f"lgb_weekly_topn_fold{fold_idx + 1}.txt"
        elif model_type == "catboost":
            fold_path = MODEL_DIR / f"cb_weekly_topn_fold{fold_idx + 1}.cbm"
        else:
            fold_path = MODEL_DIR / f"lgb_weekly_topn_fold{fold_idx + 1}.json"
        model.save_model(str(fold_path))

        if verbose:
            print(f"  NDCG@3={ndcg_scores.get(3, 0):.4f}, "
                  f"NDCG@5={ndcg_scores.get(5, 0):.4f}, "
                  f"NDCG@10={ndcg_scores.get(10, 0):.4f}  → {fold_path.name}")

    return results


def _train_xgb_fold(X_train, y_train, train_groups, X_val, y_val, val_groups, y_val_cont=None):
    """Train XGBoost rank:ndcg for one fold"""
    import xgboost as xgb

    train_qids = _make_qids(train_groups)
    val_qids = _make_qids(val_groups)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtrain.set_group(train_qids)

    dval = xgb.DMatrix(X_val, label=y_val)
    dval.set_group(val_qids)

    params = DEFAULT_PARAMS_XGB.copy()
    n_estimators = params.pop("n_estimators", 500)
    early_stopping = params.pop("early_stopping_rounds", 50)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=n_estimators,
        evals=[(dval, "val")],
        early_stopping_rounds=early_stopping,
        verbose_eval=False,
    )

    y_pred = model.predict(dval)
    y_eval = y_val_cont.values if y_val_cont is not None else y_val.values
    ndcg = _compute_ndcg_by_group(y_eval, y_pred, val_groups)
    return model, ndcg


def _train_lgb_fold(X_train, y_train, train_groups, X_val, y_val, val_groups, y_val_cont=None):
    """Train LightGBM LambdaRank for one fold"""
    import lightgbm as lgb

    _, train_counts = np.unique(train_groups, return_counts=True)
    _, val_counts = np.unique(val_groups, return_counts=True)

    train_data = lgb.Dataset(X_train, label=y_train, group=train_counts.tolist())
    val_data = lgb.Dataset(X_val, label=y_val, group=val_counts.tolist(),
                            reference=train_data)

    params = DEFAULT_PARAMS_LGB.copy()
    n_estimators = params.pop("n_estimators", 500)
    params.pop("ndcg_eval_at", None)

    model = lgb.train(
        params,
        train_data,
        num_boost_round=n_estimators,
        valid_sets=[val_data],
        valid_names=["val"],
    )

    y_pred = model.predict(X_val)
    y_eval = y_val_cont.values if y_val_cont is not None else y_val.values
    ndcg = _compute_ndcg_by_group(y_eval, y_pred, val_groups)
    return model, ndcg


def _train_cb_fold(X_train, y_train, train_groups, X_val, y_val, val_groups, y_val_cont=None):
    """Train CatBoost YetiRank for one fold — uses continuous labels directly"""
    from catboost import CatBoost, Pool

    train_pool = Pool(X_train, label=y_train, group_id=train_groups)
    val_pool = Pool(X_val, label=y_val, group_id=val_groups)

    params = DEFAULT_PARAMS_CB.copy()

    model = CatBoost(params)
    model.fit(train_pool, eval_set=val_pool)

    y_pred = model.predict(X_val)
    y_eval = y_val_cont.values if y_val_cont is not None else y_val.values
    ndcg = _compute_ndcg_by_group(y_eval, y_pred, val_groups)
    return model, ndcg


def _make_qids(groups: np.ndarray) -> np.ndarray:
    """Convert group identifiers to qid counts for XGBoost"""
    unique, inverse = np.unique(groups, return_inverse=True)
    qids = np.zeros(len(unique), dtype=int)
    for g in range(len(unique)):
        qids[g] = (inverse == g).sum()
    return qids


def _compute_ndcg_by_group(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
) -> Dict[int, float]:
    """按 query group 计算平均 NDCG@k"""
    from sklearn.metrics import ndcg_score

    unique_groups = np.unique(groups)
    ndcg_by_k: Dict[int, List[float]] = {3: [], 5: [], 10: []}

    for g in unique_groups:
        mask = groups == g
        yt = y_true[mask]
        yp = y_pred[mask]

        if len(yt) < 2:
            continue

        for k in [3, 5, 10]:
            if len(yt) >= k:
                try:
                    score = ndcg_score([yt], [yp], k=k)
                    ndcg_by_k[k].append(score)
                except Exception:
                    pass

    return {k: float(np.mean(v)) if v else 0.0 for k, v in ndcg_by_k.items()}


def train_final_model(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    years: np.ndarray,
    model_type: str = "lgb",
    verbose: bool = True,
):
    """用全部数据训练最终模型"""
    X = _prepare_data(X)

    if verbose:
        print(f"\n[最终模型] 全量训练: {len(X)} 样本, "
              f"{len(np.unique(groups))} query groups")

    if model_type == "lgb":
        import lightgbm as lgb
        _, counts = np.unique(groups, return_counts=True)
        train_data = lgb.Dataset(X, label=y, group=counts.tolist())

        params = DEFAULT_PARAMS_LGB.copy()
        n_est = params.pop("n_estimators", 500)
        params.pop("ndcg_eval_at", None)
        params.pop("early_stopping_rounds", None)

        model = lgb.train(params, train_data, num_boost_round=n_est)
        model_path = MODEL_DIR / "lgb_weekly_topn.txt"
        model.save_model(str(model_path))

        importance = pd.DataFrame({
            "feature": X.columns,
            "gain": model.feature_importance(importance_type="gain"),
        }).sort_values("gain", ascending=False)
    elif model_type == "catboost":
        from catboost import CatBoost, Pool
        train_pool = Pool(X, label=y, group_id=groups)

        params = DEFAULT_PARAMS_CB.copy()

        model = CatBoost(params)
        model.fit(train_pool)
        model_path = MODEL_DIR / "cb_weekly_topn.cbm"
        model.save_model(str(model_path))

        imp = model.get_feature_importance(
            type="PredictionValuesChange")
        importance = pd.DataFrame({
            "feature": X.columns,
            "gain": imp,
        }).sort_values("gain", ascending=False)
    else:
        import xgboost as xgb
        qids = _make_qids(groups)
        dtrain = xgb.DMatrix(X, label=y)
        dtrain.set_group(qids)

        params = DEFAULT_PARAMS_XGB.copy()
        n_est = params.pop("n_estimators", 500)
        params.pop("early_stopping_rounds", None)

        model = xgb.train(params, dtrain, num_boost_round=n_est, verbose_eval=False)
        model_path = MODEL_DIR / "lgb_weekly_topn.json"
        model.save_model(str(model_path))

        imp_dict = model.get_booster().get_score(importance_type="gain")
        importance = pd.DataFrame({
            "feature": list(imp_dict.keys()),
            "gain": list(imp_dict.values()),
        }).sort_values("gain", ascending=False)

    if verbose:
        print(f"[最终模型] 保存 → {model_path}")
        print(f"[特征重要性] Top-15:")
        for _, row in importance.head(15).iterrows():
            print(f"  {row['feature']}: {row['gain']:.0f}")

    importance.to_csv(MODEL_DIR / "feature_importance.csv", index=False)
    return model, importance


def _to_discrete_labels(y: pd.Series) -> pd.Series:
    """Convert continuous rank percentile (0,1] to discrete relevance grades [0,4]"""
    y_disc = pd.cut(
        y, bins=[0, 0.1, 0.25, 0.5, 0.75, 1.0],
        labels=[4, 3, 2, 1, 0],  # 4=best (top decile), 0=worst
        include_lowest=True,
    ).astype(int)
    return y_disc


def run_full_pipeline(force_dataset: bool = False,
                      model_type: str = "lgb") -> Dict:
    """完整训练流程"""
    from ml.dataset import build_dataset

    X, y_cont, groups, years, codes = build_dataset(force_refresh=force_dataset)

    if model_type == "catboost":
        # CatBoost YetiRank 直接用连续 label，无需离散化
        y_train = y_cont
        print(f"[train] CatBoost 使用连续 rank percentile 标签 (YetiRank)")
    else:
        y_train = _to_discrete_labels(y_cont)
        print(f"[train] Label 分布: {dict(y_train.value_counts().sort_index())}")

    cv_results = expanding_window_cv(X, y_train, groups, years, y_cont,
                                     model_type=model_type)

    print("\n" + "=" * 60)
    print(f"Expanding Window CV 汇总 [{model_type}]")
    print("=" * 60)
    avg_ndcg3 = np.mean([r["ndcg_3"] for r in cv_results])
    avg_ndcg5 = np.mean([r["ndcg_5"] for r in cv_results])
    avg_ndcg10 = np.mean([r["ndcg_10"] for r in cv_results])
    print(f"  平均 NDCG@3:  {avg_ndcg3:.4f}")
    print(f"  平均 NDCG@5:  {avg_ndcg5:.4f}")
    print(f"  平均 NDCG@10: {avg_ndcg10:.4f}")

    model, importance = train_final_model(X, y_train, groups, years,
                                          model_type=model_type)

    return {
        "model_type": model_type,
        "cv_results": cv_results,
        "model": model,
        "importance": importance,
        "avg_ndcg_3": float(avg_ndcg3),
        "avg_ndcg_5": float(avg_ndcg5),
        "avg_ndcg_10": float(avg_ndcg10),
    }


if __name__ == "__main__":
    model_type = "lgb"
    force_dataset = False
    for arg in sys.argv[1:]:
        if arg.startswith("--model="):
            model_type = arg.split("=", 1)[1]
        elif arg == "--force":
            force_dataset = True

    print(f"[train] 模型: {model_type}")
    result = run_full_pipeline(force_dataset=force_dataset, model_type=model_type)
    cv_path = MODEL_DIR / "cv_results.json"
    with open(cv_path, "w") as f:
        json.dump(result["cv_results"], f, ensure_ascii=False, indent=2)
    print(f"\nCV 结果已保存 → {cv_path}")
