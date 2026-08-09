import io
import os
import sys

import joblib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_model(filename):
    path = os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        print(f"Модель {filename} не найдена.")
        print("Запустите сначала скрипты обучения: train_model.py и train_russian.py")
        sys.exit(1)
    return joblib.load(path)


model_en = load_model("model.joblib")
model_ru = load_model("model_ru.joblib")

CONFIDENCE_THRESHOLD = 55.0
SHORT_TEXT_WORDS = 3


def analyze(review):
    has_cyrillic = any("\u0400" <= char <= "\u04FF" for char in review)
    model = model_ru if has_cyrillic else model_en
    language = "русский" if has_cyrillic else "английский"

    label = model.predict([review])[0]
    confidence = max(model.predict_proba([review])[0]) * 100

    print(f"Отзыв: {review}")
    print(f"Язык: {language}")
    if len(review.split()) < SHORT_TEXT_WORDS:
        print(f"Подсказка: для точности лучше полный отзыв ({SHORT_TEXT_WORDS}+ слов).")
    if confidence < CONFIDENCE_THRESHOLD:
        print(f"Тональность: не уверен (почти 50/50) - дайте полный отзыв")
        print(f"Уверенность модели: {confidence:.1f}%")
    else:
        sentiment = "позитивная" if (label == "pos" or label == "positive") else "негативная"
        print(f"Тональность: {sentiment}")
        print(f"Уверенность модели: {confidence:.1f}%")


if len(sys.argv) > 1:
    analyze(" ".join(sys.argv[1:]))
else:
    print("Анализ тональности. Введите 'выход' (или Ctrl+C), чтобы выйти.")
    while True:
        try:
            review = input("Введите текст отзыва: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            print("Выход из программы.")
            break
        if not review:
            continue
        if review.lower() in ("выход", "exit", "quit"):
            print("Выход из программы.")
            break
        analyze(review)
