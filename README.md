## Cấu trúc project

```
victsd_baseline/
├── data/                       # đặt train.csv / val.csv / test.csv + pretrained vectors ở đây
├── outputs/                     # kết quả (csv) sẽ được lưu ở đây
├── requirements.txt
├── main.py                      # entry point chạy toàn bộ
└── src/
    ├── config.py                # toàn bộ cấu hình / siêu tham số (theo Table 4)
    ├── preprocessing.py         # tiền xử lý text (mục 4.2 paper)
    ├── data_loader.py           # đọc CSV + tiền xử lý
    ├── features_tfidf.py        # vector hóa TF-IDF cho ML
    ├── features_embedding.py    # tokenizer + load fastText/PhoW2V + embedding matrix
    ├── evaluation.py            # tính Accuracy / macro-F1 / confusion matrix
    ├── train_ml.py               # script train riêng cho 3 model ML
    ├── train_dl.py               # script train riêng cho 2 model DL
    └── models/
        ├── ml_models.py          # LogisticRegression, SVM, RandomForest
        ├── lstm_model.py         # mô hình LSTM
        └── bi_gru_lstm_cnn_model.py  # mô hình Bi-GRU-LSTM-CNN
```
## Siêu tham số
| Model | Params |
|---|---|
| Logistic Regression | C=100 |
| SVM | C=1000, gamma=0.001, kernel="rbf" |
| Random Forest | n_estimators=108, max_depth=400 |
| LSTM | units=128, activation="sigmoid" |
| Bi-GRU-LSTM-CNN | CNN dropout=0.2, BiLSTM units=128 |
