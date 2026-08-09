import io
import sys

import joblib
import nltk
from datasets import load_dataset
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from text_utils import negate_russian

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

nltk.download("stopwords", quiet=True)
RUSSIAN_STOPWORDS = list(stopwords.words("russian"))

dataset = load_dataset("sy-volkov/russian-sentiment-analysis-dataset", split="train")

LABEL_MAP = {1: "positive", 2: "negative"}

texts = [row["processed_text"] for row in dataset if row["label"] in LABEL_MAP]
labels = [LABEL_MAP[row["label"]] for row in dataset if row["label"] in LABEL_MAP]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

model = Pipeline(
    [
        ("preprocess", FunctionTransformer(negate_russian, validate=False)),
        ("vectorizer", TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words=RUSSIAN_STOPWORDS, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Строк после фильтрации нейтральных: {len(texts)}")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print(classification_report(y_test, y_pred))

joblib.dump(model, "model_ru.joblib")
print("Model saved to model_ru.joblib")
