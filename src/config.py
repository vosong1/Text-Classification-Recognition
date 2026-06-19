"""
config.py
---------
Chứa toàn bộ cấu hình / hằng số dùng chung cho project baseline
của paper UIT-ViCTSD (arXiv:2103.10069).

Mọi đường dẫn, siêu tham số (theo Table 4 trong paper) được khai báo
tập trung tại đây để các file khác import vào dùng.
"""

import os

# ---------- Đường dẫn ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
VAL_PATH = os.path.join(DATA_DIR, "val.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")

# Cột dữ liệu (giả định format CSV: comment, constructive, toxicity)
TEXT_COL = "comment"
CONSTRUCTIVE_COL = "constructive"   # 0 / 1
TOXIC_COL = "toxic"                 # 0 / 1 (đã gộp very/quite/toxic -> toxic)

# ---------- Embedding pretrained ----------
FASTTEXT_PATH = os.path.join(DATA_DIR, "cc.vi.300.vec")     # fastText Vietnamese
PHOW2V_PATH = os.path.join(DATA_DIR, "word2vec_vi_words_300dims.txt")  # PhoW2V

EMBED_DIM = 300
MAX_SEQ_LEN = 100          # độ dài tối đa 1 comment (sau tokenize)
MAX_VOCAB_SIZE = 30000

# ---------- Siêu tham số ML (theo Table 4 của paper) ----------
ML_PARAMS = {
    "logistic_regression": {"C": 100},
    "svm": {"C": 1000, "gamma": 0.001, "kernel": "rbf"},
    "random_forest": {"n_estimators": 108, "max_depth": 400},
}

# ---------- Siêu tham số DL (theo Table 4 của paper) ----------
DL_PARAMS = {
    "lstm": {"units": 128, "activation": "sigmoid"},
    "bi_gru_lstm_cnn": {
        "cnn_dropout": 0.2,
        "bilstm_units": 128,
        "activation": "sigmoid",
    },
}

BATCH_SIZE = 32
EPOCHS = 15
RANDOM_STATE = 42

# Hai task của paper
TASKS = ["constructive", "toxic"]
