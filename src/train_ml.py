"""
train_ml.py
------------
Script huấn luyện & đánh giá 3 mô hình ML truyền thống
(Logistic Regression, SVM, Random Forest) trên 2 task:
  - constructive speech detection
  - toxic speech detection

Chạy:
    python -m src.train_ml --task constructive
    python -m src.train_ml --task toxic
    python -m src.train_ml --task all      (chạy cả 2 task)
"""

import argparse
import pandas as pd

from . import config
from .data_loader import load_all_splits, get_texts_labels
from .features_tfidf import build_tfidf_vectorizer, fit_transform_tfidf, transform_tfidf
from .models.ml_models import ML_MODEL_BUILDERS
from .evaluation import evaluate_predictions


def run_ml_for_task(task: str, train_df, test_df):
    """Huấn luyện & đánh giá toàn bộ 3 model ML cho 1 task cụ thể."""
    X_train_text, y_train = get_texts_labels(train_df, task)
    X_test_text, y_test = get_texts_labels(test_df, task)

    vectorizer = build_tfidf_vectorizer()
    X_train = fit_transform_tfidf(vectorizer, X_train_text)
    X_test = transform_tfidf(vectorizer, X_test_text)

    results = []
    for model_name, builder in ML_MODEL_BUILDERS.items():
        model = builder()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        result = evaluate_predictions(y_test, y_pred, model_name=model_name, task=task)
        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description="Train baseline ML models cho UIT-ViCTSD")
    parser.add_argument("--task", choices=["constructive", "toxic", "all"], default="all")
    args = parser.parse_args()

    train_df, _, test_df = load_all_splits()

    tasks = config.TASKS if args.task == "all" else [args.task]

    all_results = []
    for task in tasks:
        all_results.extend(run_ml_for_task(task, train_df, test_df))

    results_df = pd.DataFrame(all_results)
    print("\n===== Tổng hợp kết quả ML baseline =====")
    print(results_df)
    results_df.to_csv(f"{config.OUTPUT_DIR}/ml_results.csv", index=False)


if __name__ == "__main__":
    main()
