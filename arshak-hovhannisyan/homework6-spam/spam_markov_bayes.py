import math
import re
from collections import Counter, defaultdict

import pandas as pd

DATA_PATH = "spam.csv"
RANDOM_STATE = 42
TRAIN_RATIO = 0.8


def load_data(path):
    # The file uses the columns "Category" and "Message".
    # The assignment names the label column "label"; it is renamed here.
    df = pd.read_csv(path, encoding="latin-1")
    df = df.rename(columns={"Category": "label", "Message": "message"})
    df = df[["label", "message"]].dropna()
    return df


def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def train(train_df):
    n_total = len(train_df)
    classes = ["spam", "ham"]

    class_counts = Counter(train_df["label"])
    log_prior = {c: math.log(class_counts[c] / n_total) for c in classes}

    initial_counts = {c: Counter() for c in classes}
    transition_counts = {c: defaultdict(Counter) for c in classes}
    vocab = set()

    for label, message in zip(train_df["label"], train_df["message"]):
        tokens = preprocess(message)
        if not tokens:
            continue
        vocab.update(tokens)
        initial_counts[label][tokens[0]] += 1
        for w1, w2 in zip(tokens[:-1], tokens[1:]):
            transition_counts[label][w1][w2] += 1

    vocab_size = len(vocab)
    model = {
        "log_prior": log_prior,
        "initial_counts": initial_counts,
        "class_counts": class_counts,
        "transition_counts": transition_counts,
        "vocab_size": vocab_size,
    }
    return model


def initial_probability(model, c, word):
    # P(w1|c) with add-one smoothing
    count = model["initial_counts"][c][word]
    return (count + 1) / (model["class_counts"][c] + model["vocab_size"])


def transition_probability(model, c, w1, w2):
    # P(w2|w1, c) with add-one smoothing
    row = model["transition_counts"][c][w1]
    total_after_w1 = sum(row.values())
    return (row[w2] + 1) / (total_after_w1 + model["vocab_size"])


def log_likelihood(tokens, c, model):
    # log P(M|c) = log P(w1|c) + sum over t of log P(wt|wt-1, c)
    if not tokens:
        return 0.0
    total = math.log(initial_probability(model, c, tokens[0]))
    for w1, w2 in zip(tokens[:-1], tokens[1:]):
        total += math.log(transition_probability(model, c, w1, w2))
    return total


def classify(message, model):
    tokens = preprocess(message)
    scores = {
        c: log_likelihood(tokens, c, model) + model["log_prior"][c]
        for c in ["spam", "ham"]
    }
    return "spam" if scores["spam"] > scores["ham"] else "ham"


def main():
    df = load_data(DATA_PATH)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    split = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:split]
    test_df = df.iloc[split:]

    print(f"Total messages: {len(df)}")
    print(f"Train: {len(train_df)}  Test: {len(test_df)}")
    print(f"Train label counts:\n{train_df['label'].value_counts().to_string()}\n")

    model = train(train_df)
    print(f"Vocabulary size: {model['vocab_size']}")
    print(f"log P(spam) = {model['log_prior']['spam']:.4f}")
    print(f"log P(ham)  = {model['log_prior']['ham']:.4f}\n")

    predictions = [classify(msg, model) for msg in test_df["message"]]
    correct = sum(p == t for p, t in zip(predictions, test_df["label"]))
    accuracy = correct / len(test_df)
    print(f"Test accuracy: {accuracy:.4f} ({correct}/{len(test_df)})")


if __name__ == "__main__":
    main()
