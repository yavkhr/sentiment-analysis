import re

EN_NEGATION_WORDS = {
    "not", "no", "never", "neither", "nor",
    "don't", "dont", "doesn't", "doesnt", "didn't", "didnt",
    "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt",
    "can't", "cant", "won't", "wont", "couldn't", "couldnt", "shouldn't", "shouldnt",
}

RU_NEGATION_WORDS = {"не", "ни", "нет", "нельзя", "никогда", "никуда", "нигде", "ничего"}

PUNCTUATION = ".,!?;:"

NEGATION_WINDOW = 3


def _negate_one(text, negation_words):
    words = text.split()
    out = []
    pending = 0
    for word in words:
        lower = word.lower()
        if lower in negation_words:
            out.append(word)
            pending = NEGATION_WINDOW
        elif pending > 0:
            if any(char in word for char in PUNCTUATION):
                out.append(word)
                pending = 0
            else:
                out.append("NEG_" + word)
                pending -= 1
        else:
            out.append(word)
    return " ".join(out)


def _split_merged_negation(text):
    result = []
    for word in text.split():
        lower = word.lower()
        split_done = False
        for prefix in ("не", "ни"):
            if (
                lower.startswith(prefix)
                and len(word) >= len(prefix) + 3
                and lower not in RU_NEGATION_WORDS
            ):
                result.append(word[: len(prefix)])
                result.append(word[len(prefix):])
                split_done = True
                break
        if not split_done:
            result.append(word)
    return " ".join(result)


def _negate(texts, negation_words):
    return [_negate_one(text, negation_words) for text in texts]


def negate_english(texts):
    cleaned = [re.sub(r"http\S+|@\w+|#\w+", " ", text) for text in texts]
    return _negate(cleaned, EN_NEGATION_WORDS)


def negate_russian(texts):
    return [_negate_one(_split_merged_negation(text), RU_NEGATION_WORDS) for text in texts]
