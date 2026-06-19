"""
bi_gru_lstm_cnn_model.py
--------------------------
Mô hình Bi-GRU-LSTM-CNN baseline (Huynh et al., dẫn trong paper mục 5.1).
Là một mô hình ensemble kết hợp CNN-1D, Bidirectional LSTM và
Bidirectional GRU rồi concat lại trước khi đưa qua Dense output.
"""

from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, GlobalMaxPooling1D, Dropout,
    Bidirectional, LSTM, GRU, Dense, Concatenate
)

from .. import config


def build_bi_gru_lstm_cnn_model(vocab_size: int, embedding_matrix=None,
                                 embed_dim: int = config.EMBED_DIM,
                                 max_len: int = config.MAX_SEQ_LEN) -> Model:
    """
    Kiến trúc:
        Input -> Embedding (pretrained)
               -> nhánh CNN-1D (+ GlobalMaxPooling, dropout=0.2)
               -> nhánh Bidirectional LSTM (units=128)
               -> nhánh Bidirectional GRU (units=128)
        Concat 3 nhánh -> Dense(sigmoid)

    Siêu tham số theo Table 4 trong paper:
        CNN-1D: dropout=0.2 ; Bi-LSTM: units=128, activation="sigmoid"
    """
    params = config.DL_PARAMS["bi_gru_lstm_cnn"]

    inputs = Input(shape=(max_len,), name="input_tokens")

    embedding_kwargs = dict(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=max_len,
        trainable=True,
    )
    if embedding_matrix is not None:
        embedding_kwargs["weights"] = [embedding_matrix]
    embedding = Embedding(**embedding_kwargs)(inputs)

    # Nhánh CNN-1D
    cnn = Conv1D(filters=128, kernel_size=3, activation="relu", padding="same")(embedding)
    cnn = Dropout(params["cnn_dropout"])(cnn)
    cnn = GlobalMaxPooling1D()(cnn)

    # Nhánh Bidirectional LSTM
    bilstm = Bidirectional(LSTM(units=params["bilstm_units"]))(embedding)

    # Nhánh Bidirectional GRU
    bigru = Bidirectional(GRU(units=params["bilstm_units"]))(embedding)

    # Concat 3 nhánh
    merged = Concatenate()([cnn, bilstm, bigru])
    merged = Dropout(0.3)(merged)
    outputs = Dense(1, activation=params["activation"], name="output")(merged)

    model = Model(inputs=inputs, outputs=outputs, name="Bi_GRU_LSTM_CNN")
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model
