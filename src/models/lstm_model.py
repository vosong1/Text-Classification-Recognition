"""
lstm_model.py
--------------
Mô hình LSTM baseline (mục 5.1 "Neural networks models" trong paper).
Sử dụng embedding pretrained (fastText hoặc PhoW2V) làm input.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

from .. import config


def build_lstm_model(vocab_size: int, embedding_matrix=None,
                      embed_dim: int = config.EMBED_DIM,
                      max_len: int = config.MAX_SEQ_LEN) -> Sequential:
    """
    Xây mô hình LSTM:
      Embedding (pretrained, có thể fine-tune) -> LSTM(units=128) -> Dense(sigmoid)
    Siêu tham số lấy từ Table 4: units=128, activation="sigmoid".
    """
    params = config.DL_PARAMS["lstm"]

    embedding_kwargs = dict(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=max_len,
        trainable=True,
    )
    if embedding_matrix is not None:
        embedding_kwargs["weights"] = [embedding_matrix]

    model = Sequential([
        Embedding(**embedding_kwargs),
        LSTM(units=params["units"]),
        Dropout(0.3),
        Dense(1, activation=params["activation"]),
    ])

    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model
