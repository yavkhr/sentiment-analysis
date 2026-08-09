import io
import sys

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from text_utils import negate_english

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

dataset = load_dataset("AiresPucrs/sentiment-analysis", split="train")

LABEL_MAP = {0: "negative", 1: "positive"}

texts = [row["text"] for row in dataset if row["label"] in LABEL_MAP]
labels = [LABEL_MAP[row["label"]] for row in dataset if row["label"] in LABEL_MAP]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

model = Pipeline(
    [
        ("preprocess", FunctionTransformer(negate_english, validate=False)),
        ("vectorizer", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Строк: {len(texts)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model.joblib")
print("Model saved to model.joblib")
