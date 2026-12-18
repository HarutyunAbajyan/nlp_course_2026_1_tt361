"""Place spam.csv next to this script.
Install with python3 -m pip install -r requirements.txt and run python3 Homework_6.py.
"""

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


EPSILON = 0.01


def tokenize(text):
    # Split hyphenated words and keep useful SMS symbols and smileys.
    text = text.lower().replace("’", "'")
    return tuple(re.findall(r"[^\W_]+(?:'[^\W_]+)*|[£$!]|:-?\)", text))


def read_messages(path):
    messages = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            # The supplied CSV uses Category and Message.
            label = row.get("Category", row.get("label", "")).strip().lower()
            words = tokenize(row.get("Message", row.get("message", "")))
            if label not in ("spam", "ham"):
                raise ValueError(f"Invalid or missing label on row {reader.line_num}")
            if words:
                # Keep identical cleaned messages on just one side of the split.
                messages.setdefault(words, label)
    return list(messages), list(messages.values())


def train(messages, total_messages):
    starts = Counter()
    transitions = defaultdict(Counter)
    outgoing = Counter()
    for words in messages:
        starts[words[0]] += 1
        for previous, current in zip(words, words[1:]):
            transitions[previous][current] += 1
            outgoing[previous] += 1

    log_prior = math.log(len(messages) / total_messages)
    return log_prior, len(messages), starts, transitions, outgoing


def log_score(words, model, vocabulary_size):
    log_prior, size, starts, transitions, outgoing = model
    # Compute smoothed probabilities only for the words and pairs we need.
    initial = (starts[words[0]] + EPSILON) / (size + EPSILON * vocabulary_size)
    score = log_prior + math.log(initial)
    for previous, current in zip(words, words[1:]):
        count = transitions.get(previous, {}).get(current, 0)
        probability = (count + EPSILON) / (outgoing[previous] + EPSILON * vocabulary_size)
        score += math.log(probability)
    return score


def main(path):
    messages, labels = read_messages(path)
    x_train, x_test, y_train, y_test = train_test_split(
        messages, labels, test_size=0.2, stratify=labels, random_state=42
    )
    # Both models use the same training vocabulary plus one unknown-word state.
    vocabulary = {word for words in x_train for word in words}
    vocabulary_size = len(vocabulary) + 1
    models = {}
    for label in ("ham", "spam"):
        group = [words for words, y in zip(x_train, y_train) if y == label]
        models[label] = train(group, len(x_train))

    predictions = []
    for message in x_test:
        words = [word if word in vocabulary else "<UNK>" for word in message]
        spam = log_score(words, models["spam"], vocabulary_size)
        ham = log_score(words, models["ham"], vocabulary_size)
        predictions.append("spam" if spam > ham else "ham")

    print("Unique messages:", len(messages))
    print("Train:", len(x_train), " Test:", len(x_test))
    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")
    print(classification_report(y_test, predictions, digits=3, zero_division=0))
    print("Confusion matrix (rows = actual, columns = predicted, order = ham, spam)")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("spam.csv")
    try:
        main(path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not classify messages: {error}")
