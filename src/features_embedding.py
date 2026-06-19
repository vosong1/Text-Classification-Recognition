"""
features_embedding.py
-----------------------
Chuẩn bị embedding cho các mô hình Deep Learning (LSTM, Bi-GRU-LSTM-CNN):
  - Xây dựng tokenizer (Keras) trên tập train
  - Load pretrained word vectors: fastText hoặc PhoW2V (mục 5.1 của paper)
  - Tạo embedding matrix để khởi tạo lớp Embedding

Lưu ý: file vector pretrained (.vec / .txt) cần tải về thủ công và đặt
đường dẫn trong config.py (FASTTEXT_PATH, PHOW2V_PATH) vì các file này
khá lớn (không tải kèm trong repo).
"""

import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from . import config


def build_tokenizer(train_texts, max_vocab=config.MAX_VOCAB_SIZE) -> Tokenizer:
    """Xây Keras Tokenizer dựa trên tập train (đã preprocess/tokenize)."""
    tokenizer = Tokenizer(num_words=max_vocab, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer: Tokenizer, texts, max_len=config.MAX_SEQ_LEN):
    """Chuyển văn bản thành sequence số nguyên rồi pad về độ dài cố định."""
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")


def load_pretrained_vectors(path: str, embed_dim: int = config.EMBED_DIM):
    """
    Đọc file word vector dạng text (mỗi dòng: `word v1 v2 ... vN`).
    Dùng được cho cả fastText (.vec) và PhoW2V (.txt).
    """
    embeddings_index = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            values = line.rstrip().split(" ")
            if len(values) < embed_dim + 1:
                continue  # bỏ qua dòng header (số lượng từ, số chiều) nếu có
            word = values[0]
            vector = np.asarray(values[1:embed_dim + 1], dtype="float32")
            embeddings_index[word] = vector
    return embeddings_index


def build_embedding_matrix(tokenizer: Tokenizer, embeddings_index: dict,
                            embed_dim: int = config.EMBED_DIM):
    """
    Tạo embedding matrix shape (vocab_size, embed_dim) để gán vào
    layer Embedding của Keras (weights=[embedding_matrix]).
    Từ không có trong pretrained sẽ được khởi tạo ngẫu nhiên nhỏ.
    """
    vocab_size = min(len(tokenizer.word_index) + 1, config.MAX_VOCAB_SIZE)
    embedding_matrix = np.random.normal(scale=0.1, size=(vocab_size, embed_dim))

    for word, idx in tokenizer.word_index.items():
        if idx >= vocab_size:
            continue
        vector = embeddings_index.get(word)
        if vector is not None:
            embedding_matrix[idx] = vector

    return embedding_matrix
