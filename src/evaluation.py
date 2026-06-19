"""
evaluation.py
--------------
Tính các chỉ số đánh giá dùng trong paper (mục 5.3):
  - Accuracy
  - Macro-averaged F1-score
Và in confusion matrix (mục 5.4 Error Analysis).
"""

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report


def evaluate_predictions(y_true, y_pred, model_name: str = "", task: str = ""):
    """
    Tính accuracy + macro-F1 và in confusion matrix, trả về dict kết quả.
    """
    acc = accuracy_score(y_true, y_pred) * 100
    f1 = f1_score(y_true, y_pred, average="macro") * 100
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n===== {model_name} | Task: {task} =====")
    print(f"Accuracy: {acc:.2f}%")
    print(f"Macro F1-score: {f1:.2f}%")
    print("Confusion matrix:")
    print(cm)
    print(classification_report(y_true, y_pred, digits=4))

    return {"model": model_name, "task": task, "accuracy": acc, "f1": f1}
