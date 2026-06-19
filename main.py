"""
main.py
--------
Entry point chạy toàn bộ baseline (ML + DL) cho cả 2 task,
tổng hợp kết quả vào 1 bảng giống Table 5 trong paper.

Chạy:
    python main.py                # chạy cả ML và DL
    python main.py --only ml       # chỉ chạy ML
    python main.py --only dl       # chỉ chạy DL
"""

import argparse
import pandas as pd

from src import config
from src.data_loader import load_all_splits
from src.train_ml import run_ml_for_task
from src.train_dl import run_dl_for_task, EMBEDDING_PATHS


def main():
    parser = argparse.ArgumentParser(description="Run full UIT-ViCTSD baseline")
    parser.add_argument("--only", choices=["ml", "dl", "all"], default="all")
    args = parser.parse_args()

    train_df, val_df, test_df = load_all_splits()

    all_results = []

    if args.only in ("ml", "all"):
        for task in config.TASKS:
            all_results.extend(run_ml_for_task(task, train_df, test_df))

    if args.only in ("dl", "all"):
        for task in config.TASKS:
            for embedding_name in EMBEDDING_PATHS.keys():
                all_results.extend(
                    run_dl_for_task(task, embedding_name, train_df, val_df, test_df)
                )

    results_df = pd.DataFrame(all_results)
    print("\n===== KẾT QUẢ BASELINE TỔNG HỢP (giống Table 5 trong paper) =====")
    print(results_df.pivot_table(index="model", columns="task", values=["accuracy", "f1"]))

    results_df.to_csv(f"{config.OUTPUT_DIR}/all_results.csv", index=False)
    print(f"\nĐã lưu kết quả vào {config.OUTPUT_DIR}/all_results.csv")


if __name__ == "__main__":
    main()
