"""
ML 模型推理接口

提供与 lib/scoring.py METHODS 兼容的 scoring function。
支持 cross 型打分（接收全池 ETF data → 返回 {code: score}）。
"""
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).parent / "models"

# Check which model file exists (priority: LightGBM > CatBoost > XGBoost)
_MODEL_JSON = MODEL_DIR / "lgb_weekly_topn.json"
_MODEL_TXT = MODEL_DIR / "lgb_weekly_topn.txt"
_MODEL_CBM = MODEL_DIR / "cb_weekly_topn.cbm"
if _MODEL_TXT.exists():
    DEFAULT_MODEL = _MODEL_TXT
elif _MODEL_CBM.exists():
    DEFAULT_MODEL = _MODEL_CBM
elif _MODEL_JSON.exists():
    DEFAULT_MODEL = _MODEL_JSON
else:
    DEFAULT_MODEL = _MODEL_TXT  # will raise FileNotFoundError


class ETFMLScorer:
    """
    ML ETF 周轮动打分器。

    支持 XGBoost (JSON) 和 LightGBM (txt) 模型。

    Usage:
        scorer = ETFMLScorer("ml/models/lgb_weekly_topn.json")

        # 作为 cross 型 scoring_fn:
        scores = scorer(etf_data, as_of)
        # scores = {code: float, ...} 高分 = 更好

        # 注册到 METHODS:
        from lib.scoring import METHODS
        METHODS["ML周轮动"] = ("ml_weekly", "cross", scorer)
    """

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            model_path = str(DEFAULT_MODEL)
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"模型文件不存在: {self.model_path}\n"
                f"请先运行 python ml/train.py 训练模型"
            )

        self._model_type = None
        self.model = self._load_model()
        self._feature_names = None
        self._sector_map: Optional[Dict[str, str]] = None
        self._name_map: Optional[Dict[str, str]] = None
        self._etf_meta: Optional[pd.DataFrame] = None

    def _load_model(self):
        """Auto-detect and load model (XGBoost JSON, LightGBM txt, CatBoost cbm)"""
        suffix = self.model_path.suffix
        if suffix == ".json":
            import xgboost as xgb
            self._model_type = "xgboost"
            model = xgb.Booster()
            model.load_model(str(self.model_path))
            self._feature_names = model.feature_names
            return model
        elif suffix == ".txt":
            import lightgbm as lgb
            self._model_type = "lightgbm"
            model = lgb.Booster(model_file=str(self.model_path))
            self._feature_names = model.feature_name()
            return model
        elif suffix == ".cbm":
            from catboost import CatBoost
            self._model_type = "catboost"
            model = CatBoost()
            model.load_model(str(self.model_path))
            self._feature_names = model.feature_names_
            return model
        else:
            raise ValueError(f"未知模型格式: {suffix}")

    def _load_metadata(self):
        """延迟加载 ETF 元数据"""
        if self._sector_map is None:
            from ml.universe import get_sector_map, get_name_map, get_etf_universe
            self._sector_map = get_sector_map()
            self._name_map = get_name_map()
            self._etf_meta = get_etf_universe()

    def __call__(
        self,
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        """
        对给定日期的全池 ETF 打分。

        Args:
            etf_data: {code: DataFrame(日期, 收盘, ...)}
            as_of: 评分截止日（调仓日前一天）

        Returns:
            {code: score} 得分越高越好
        """
        from ml.features import compute_features

        self._load_metadata()

        # 计算特征
        X = compute_features(
            etf_data, as_of,
            sector_map=self._sector_map,
            name_map=self._name_map,
            etf_meta=self._etf_meta,
        )

        if X.empty:
            return {}

        # 获取模型期望的特征列
        expected = self._feature_names
        if expected is None:
            expected = list(X.columns)
        available = [c for c in expected if c in X.columns]
        missing = set(expected) - set(available)

        if missing:
            for col in missing:
                X[col] = 0.0

        X_input = X[expected].fillna(0.0)

        # 预测
        if self._model_type == "xgboost":
            import xgboost as xgb
            dmat = xgb.DMatrix(X_input.values)
            scores = self.model.predict(dmat)
        elif self._model_type == "catboost":
            scores = self.model.predict(X_input.values)
        else:
            scores = self.model.predict(X_input.values)

        return {code: float(s) for code, s in zip(X.index, scores)}


class YearAwareScorer:
    """
    按年份自动切换 fold 模型的 scorer，避免数据泄露。

    读取 cv_results.json 确定 fold→year 映射，对每个回测年份使用
    只训练到该年份之前数据的模型（expanding window walk-forward）。

    自动检测模型类型（LightGBM .txt / CatBoost .cbm / XGBoost .json）。

    Usage:
        scorer = YearAwareScorer()
        scores = scorer(etf_data, as_of)  # as_of.year 决定用哪个 fold 模型
    """

    def __init__(self, model_dir: Optional[Path] = None):
        if model_dir is None:
            model_dir = MODEL_DIR
        self.model_dir = Path(model_dir)
        self._scorers: Dict[int, ETFMLScorer] = {}
        self._year_to_fold: Dict[int, int] = {}
        self._model_prefix = "lgb_weekly_topn"  # default
        self._model_suffix = ".txt"              # default
        self._detect_model_type()
        self._load_fold_mapping()

    def _detect_model_type(self):
        """Auto-detect model type from available files"""
        # Check for CatBoost fold models
        if list(self.model_dir.glob("cb_weekly_topn_fold*.cbm")):
            self._model_prefix = "cb_weekly_topn"
            self._model_suffix = ".cbm"
        elif list(self.model_dir.glob("lgb_weekly_topn_fold*.txt")):
            self._model_prefix = "lgb_weekly_topn"
            self._model_suffix = ".txt"
        elif list(self.model_dir.glob("lgb_weekly_topn_fold*.json")):
            self._model_prefix = "lgb_weekly_topn"
            self._model_suffix = ".json"

    def _load_fold_mapping(self):
        """从 cv_results.json 读取 fold→val_year，建立 year→fold 映射"""
        cv_path = self.model_dir / "cv_results.json"
        if cv_path.exists():
            import json
            with open(cv_path) as f:
                cv = json.load(f)
            for r in cv:
                val_year = r["val_year"]
                fold = r["fold"]
                self._year_to_fold[val_year] = fold
            # 最新 fold 之后的年份也用最新 fold 模型
            self._max_fold = max(r["fold"] for r in cv)
            self._max_fold_year = max(r["val_year"] for r in cv)

    def _get_fold_for_year(self, year: int) -> int:
        """返回该年份应该使用的 fold 编号"""
        if year in self._year_to_fold:
            return self._year_to_fold[year]
        # 超过最后验证年份 → 用最新 fold
        if year > self._max_fold_year:
            return self._max_fold
        # 早于第一个 fold 年份 → 用 fold 1
        return 1

    def __call__(
        self,
        etf_data: Dict[str, pd.DataFrame],
        as_of: pd.Timestamp,
    ) -> Dict[str, float]:
        year = as_of.year
        if year not in self._scorers:
            fold = self._get_fold_for_year(year)
            path = self.model_dir / f"{self._model_prefix}_fold{fold}{self._model_suffix}"
            if not path.exists():
                # fallback: try final model
                path = DEFAULT_MODEL
            self._scorers[year] = ETFMLScorer(str(path))
        return self._scorers[year](etf_data, as_of)


def make_ml_scorer(model_path: Optional[str] = None):
    """
    工厂函数：创建 ML scorer。
    签名与 run_walk_forward 的 scoring_fn 兼容。
    """
    scorer = ETFMLScorer(model_path)
    return scorer
