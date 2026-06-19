"""
train_dl.py
------------
Script huấn luyện & đánh giá các mô hình Deep Learning baseline
(LSTM, Bi-GRU-LSTM-CNN), mỗi mô hình kết hợp với 2 loại embedding
pretrained: fastText và PhoW2V, theo đúng setup trong paper (mục 5.1).

Chạy:
    python -m src.train_dl --task constructive --embedding fasttext
    python -m src.train_dl --task toxic --embedding phow2v
    python -m src.train_dl --task all --embedding all
"""

import argparse
import numpy as np
import pandas as pd

from . import config
from .data_loader import load_all_splits, get_texts_labels
from .features_embedding import (
    build_tokenizer, texts_to_padded_sequences,
    load_pretrained_vectors, build_embedding_matrix,
)
from .models.lstm_model import build_lstm_model
from .models.bi_gru_lstm_cnn_model import build_bi_gru_lstm_cnn_model
from .evaluation import evaluate_predictions

EMBEDDING_PATHS = {
    "fasttext": config.FASTTEXT_PATH,
    "phow2v": config.PHOW2V_PATH,
}

DL_MODEL_BUILDERS = {
    "lstm": build_lstm_model,
    "bi_gru_lstm_cnn": build_bi_gru_lstm_cnn_model,
}


def run_dl_for_task(task: str, embedding_name: str, train_df, val_df, test_df):
    """Train + evaluate tất cả model DL với 1 loại embedding cho 1 task."""
    X_train_text, y_train = get_texts_labels(train_df, task)
    X_val_text, y_val = get_texts_labels(val_df, task)
    X_test_text, y_test = get_texts_labels(test_df, task)

    tokenizer = build_tokenizer(X_train_text)
    X_train = texts_to_padded_sequences(tokenizer, X_train_text)
    X_val = texts_to_padded_sequences(tokenizer, X_val_text)
    X_test = texts_to_padded_sequences(tokenizer, X_test_text)

    vocab_size = min(len(tokenizer.word_index) + 1, config.MAX_VOCAB_SIZE)

    print(f"[INFO] Loading pretrained vectors: {embedding_name} ...")
    embeddings_index = load_pretrained_vectors(EMBEDDING_PATHS[embedding_name])
    embedding_matrix = build_embedding_matrix(tokenizer, embeddings_index)

    results = []
    for model_name, builder in DL_MODEL_BUILDERS.items():
        print(f"[INFO] Training {model_name} + {embedding_name} for task={task} ...")
        model = builder(vocab_size=vocab_size, embedding_matrix=embedding_matrix)
        model.fit(
            X_train, np.array(y_train),
            validation_data=(X_val, np.array(y_val)),
            epochs=config.EPOCHS,
            batch_size=config.BATCH_SIZE,
            verbose=2,
        )
        y_pred_prob = model.predict(X_test)
        y_pred = (y_pred_prob >= 0.5).astype(int).flatten()

        full_name = f"{model_name}_{embedding_name}"
        result = evaluate_predictions(y_test, y_pred, model_name=full_name, task=task)
        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description="Train baseline DL models cho UIT-ViCTSD")
    parser.add_argument("--task", choices=["constructive", "toxic", "all"], default="all")
    parser.add_argument("--embedding", choices=["fasttext", "phow2v", "all"], default="all")
    args = parser.parse_args()

    train_df, val_df, test_df = load_all_splits()

    tasks = config.TASKS if args.task == "all" else [args.task]
    embeddings = list(EMBEDDING_PATHS.keys()) if args.embedding == "all" else [args.embedding]

    all_results = []
    for task in tasks:
        for embedding_name in embeddings:
            all_results.extend(
                run_dl_for_task(task, embedding_name, train_df, val_df, test_df)
            )

    results_df = pd.DataFrame(all_results)
    print("\n===== Tổng hợp kết quả DL baseline =====")
    print(results_df)
    results_df.to_csv(f"{config.OUTPUT_DIR}/dl_results.csv", index=False)


if __name__ == "__main__":
    main()
