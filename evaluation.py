# evaluation.py
"""
SAFE evaluation (no seaborn)
Handles:
- Missing classes in test set
- Classification report mismatch
- Returns metrics without crashing
"""

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


def evaluate_model(model, X_test, y_test, class_names):
    """
    Evaluates model safely even if some classes are missing from y_test.
    """

    # Predictions
    y_pred = model.predict(X_test)

    # Ensure labels are aligned
    unique_test_labels = sorted(set(y_test))

    # Build label index mapping only for classes present in y_test
    present_class_names = [class_names[i] for i in unique_test_labels]

    print("\n==== MODEL EVALUATION ====")
    print(f"Classes seen in test set: {present_class_names}")

    # SAFE classification report
    try:
        report = classification_report(
            y_test,
            y_pred,
            labels=unique_test_labels,
            target_names=present_class_names,
            zero_division=0
        )
        print(report)
    except Exception as e:
        print("⚠️ Classification report failed:", e)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=unique_test_labels)

    print("\nConfusion Matrix:")
    print(cm)

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")

    return {
        "report": report if 'report' in locals() else None,
        "confusion_matrix": cm,
        "accuracy": acc
    }
