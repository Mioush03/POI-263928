import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def train_and_evaluate(csv_path: str = "texture_features.csv", test_size: float = 0.3) -> None:
    df = pd.read_csv(csv_path)
    if df.empty or "label" not in df.columns:
        raise ValueError("Plik CSV jest pusty lub nie zawiera kolumny 'label'.")

    X = df.drop(columns=["label"])
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    clf = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42),
    )

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Dokładność klasyfikatora SVM (zbiór testowy): {acc:.4f} ({acc * 100:.2f}%)\n")
    print("Raport klasyfikacji:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_and_evaluate("Lab3/texture_features.csv")