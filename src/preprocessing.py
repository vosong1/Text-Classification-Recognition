"""
preprocessing.py
-----------------
Tiền xử lý dữ liệu comment tiếng Việt theo mô tả mục 4.2 của paper:
  1. Loại bỏ thẻ HTML
  2. Tokenize bằng ViTokenizer (pyvi) - ghép âm tiết thành từ
  3. Chuẩn hóa các từ viết tắt phổ biến (Table 3)
  4. Loại bỏ ký tự đặc biệt, đưa về chữ thường (vẫn giữ số)
"""

import re

try:
    from pyvi import ViTokenizer
    _HAS_PYVI = True
except ImportError:
    _HAS_PYVI = False
    print("[WARN] Chưa cài 'pyvi'. Chạy: pip install pyvi --break-system-packages")

# Một số ví dụ chuẩn hóa viết tắt lấy từ Table 3 trong paper.
# Có thể mở rộng thêm tùy nhu cầu thực tế.
ABBREVIATION_DICT = {
    "k": "không",
    "kh": "không",
    "hok": "không",
    "hk": "không",
    "oke": "ok",
    "okay": "ok",
    "oki": "ok",
    "vn": "việt nam",
    "vietnam": "việt nam",
}

HTML_TAG_RE = re.compile(r"<[^>]+>")
# Giữ chữ cái có dấu tiếng Việt, số và khoảng trắng
SPECIAL_CHAR_RE = re.compile(
    r"[^a-zA-ZÀ-ỹà-ỹ0-9\s]"
)
MULTI_SPACE_RE = re.compile(r"\s+")


def remove_html(text: str) -> str:
    """Loại bỏ thẻ HTML khỏi văn bản."""
    return HTML_TAG_RE.sub(" ", text)


def normalize_abbreviations(text: str) -> str:
    """Thay các từ viết tắt phổ biến bằng từ chuẩn (Table 3)."""
    words = text.split()
    normalized = [ABBREVIATION_DICT.get(w.lower(), w) for w in words]
    return " ".join(normalized)


def tokenize_vietnamese(text: str) -> str:
    """Tách từ tiếng Việt bằng ViTokenizer (ghép âm tiết -> từ_ghép)."""
    if _HAS_PYVI:
        return ViTokenizer.tokenize(text)
    return text  # fallback nếu chưa cài pyvi


def remove_special_characters(text: str) -> str:
    """Loại bỏ ký tự đặc biệt, đưa về chữ thường, giữ lại số."""
    text = text.lower()
    text = SPECIAL_CHAR_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def preprocess_text(text: str) -> str:
    """
    Pipeline tiền xử lý đầy đủ cho một comment, theo đúng thứ tự
    mô tả trong paper (mục 4.2):
        HTML -> abbreviation normalize -> tokenize -> clean special chars
    """
    if not isinstance(text, str):
        return ""
    text = remove_html(text)
    text = normalize_abbreviations(text)
    text = tokenize_vietnamese(text)
    text = remove_special_characters(text)
    return text


def preprocess_corpus(texts):
    """Áp dụng preprocess_text cho một list/Series các văn bản."""
    return [preprocess_text(t) for t in texts]


if __name__ == "__main__":
    sample = "Đây là 1 comment <b>test</b> có chữ vn và okay ạ!!!"
    print("Trước:", sample)
    print("Sau:  ", preprocess_text(sample))
