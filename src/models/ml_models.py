"""
ml_models.py
-------------
Định nghĩa 3 mô hình Machine Learning truyền thống dùng làm baseline
trong paper (mục 5.1 "Machine learning models"):
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest

Siêu tham số lấy theo Table 4 (đã tìm bằng GridSearchCV trong paper),
được khai báo tại src/config.py -> ML_PARAMS.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from .. import config


def build_logistic_regression() -> LogisticRegression:
    params = config.ML_PARAMS["logistic_regression"]
    return LogisticRegression(
        C=params["C"],
        max_iter=1000,
        random_state=config.RANDOM_STATE,
    )


def build_svm() -> SVC:
    params = config.ML_PARAMS["svm"]
    return SVC(
        C=params["C"],
        gamma=params["gamma"],
        kernel=params["kernel"],
        random_state=config.RANDOM_STATE,
    )


def build_random_forest() -> RandomForestClassifier:
    params = config.ML_PARAMS["random_forest"]
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


# Registry để các script train có thể lặp qua tất cả model dễ dàng
ML_MODEL_BUILDERS = {
    "logistic_regression": build_logistic_regression,
    "svm": build_svm,
    "random_forest": build_random_forest,
}
