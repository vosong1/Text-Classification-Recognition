"""
data_loader.py
---------------
Đọc dữ liệu train/val/test (UIT-ViCTSD) từ file CSV và áp dụng
tiền xử lý văn bản.

Định dạng CSV mong đợi (đặt trong thư mục data/):
    comment, constructive, toxic
    "Bài viết rất hữu ích...", 1, 0
    ...

Nếu bạn có dữ liệu gốc khác cấu trúc, chỉ cần sửa lại tên cột
trong config.py (TEXT_COL, CONSTRUCTIVE_COL, TOXIC_COL).
"""

import pandas as pd

from . import config
from .preprocessing import preprocess_corpus


def load_split(path: str) -> pd.DataFrame:
    """Đọc 1 file CSV (train/val/test) và trả về DataFrame đã preprocess."""
    df = pd.read_csv(path)
    df = df.dropna(subset=[config.TEXT_COL])
    df["clean_text"] = preprocess_corpus(df[config.TEXT_COL].tolist())
    return df


def load_all_splits():
    """Đọc đồng thời train/val/test, trả về 3 DataFrame."""
    train_df = load_split(config.TRAIN_PATH)
    val_df = load_split(config.VAL_PATH)
    test_df = load_split(config.TEST_PATH)
    return train_df, val_df, test_df


def get_texts_labels(df: pd.DataFrame, task: str):
    """
    Lấy ra (X, y) cho 1 task cụ thể ("constructive" hoặc "toxic").
    """
    label_col = config.CONSTRUCTIVE_COL if task == "constructive" else config.TOXIC_COL
    X = df["clean_text"].tolist()
    y = df[label_col].astype(int).tolist()
    return X, y


if __name__ == "__main__":
    train_df, val_df, test_df = load_all_splits()
    print("Train size:", len(train_df))
    print("Val size:", len(val_df))
    print("Test size:", len(test_df))
    print(train_df[["clean_text", config.CONSTRUCTIVE_COL, config.TOXIC_COL]].head())
