"""
features_tfidf.py
-------------------
Vector hóa văn bản bằng TF-IDF, dùng cho các mô hình Machine Learning
truyền thống (Logistic Regression, SVM, Random Forest) như mô tả trong
paper (mục 5.1 - 5.2: "vectorize texts from the training set ...").
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer(max_features: int = 20000) -> TfidfVectorizer:
    """Tạo 1 TfidfVectorizer mới với cấu hình hợp lý cho tiếng Việt đã tokenize."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )


def fit_transform_tfidf(vectorizer: TfidfVectorizer, train_texts):
    """Fit vectorizer trên tập train và transform luôn tập train."""
    return vectorizer.fit_transform(train_texts)


def transform_tfidf(vectorizer: TfidfVectorizer, texts):
    """Transform văn bản (val/test) bằng vectorizer đã fit từ trước."""
    return vectorizer.transform(texts)
