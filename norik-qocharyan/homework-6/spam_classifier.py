# Norik Qocharyan, tt361
# Lab 6: SMS classification with Markov chains and Bayes' theorem
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSES = ('ham', 'spam')
UNK = '<UNK>'

def tokenize(message):
    return re.findall(r"[a-z0-9]+", message.lower())

def load_data(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        # The given CSV uses Category and Message instead of label and message.
        columns = {name.lower(): name for name in reader.fieldnames}
        label_key = columns.get('label', columns.get('category', columns.get('v1')))
        text_key = columns.get('message', columns.get('v2'))
        if label_key is None or text_key is None:
            raise ValueError('The CSV must have label/category and message columns.')
        return [(row[label_key].strip().lower(), row[text_key])
                for row in reader if row[label_key].strip().lower() in CLASSES]

class MarkovSpamClassifier:
    def fit(self, rows):
        self.vocab = {w for _, text in rows for w in tokenize(text)} | {UNK}
        self.priors = Counter(label for label, _ in rows)
        self.total = len(rows)
        self.initial = {label: Counter() for label in CLASSES}
        self.transitions = {label: defaultdict(Counter) for label in CLASSES}
        for label, text in rows:
            words = tokenize(text)
            if not words:
                continue
            self.initial[label][words[0]] += 1
            for a, b in zip(words, words[1:]):
                self.transitions[label][a][b] += 1
        return self

    def score(self, text, label):
        words = [w if w in self.vocab else UNK for w in tokenize(text)]
        # log P(class) + log P(first word | class) + log transitions
        score = math.log(self.priors[label] / self.total)
        if not words:
            return score
        size = len(self.vocab)
        # Laplace smoothing prevents log(0) on unseen words and transitions.
        initial = self.initial[label]
        score += math.log((initial[words[0]] + 1) / (sum(initial.values()) + size))
        for a, b in zip(words, words[1:]):
            counts = self.transitions[label].get(a, {})
            score += math.log((counts.get(b, 0) + 1) / (sum(counts.values()) + size))
        return score

    def predict(self, text):
        return max(CLASSES, key=lambda label: self.score(text, label))

def main():
    rows = load_data(HERE / 'spam.csv')
    random.Random(42).shuffle(rows)
    split = int(len(rows) * 0.8)
    train, test = rows[:split], rows[split:]
    model = MarkovSpamClassifier().fit(train)
    confusion = Counter((label, model.predict(text)) for label, text in test)
    correct = sum(confusion[label, label] for label in CLASSES)
    print(f'Total messages: {len(rows)}')
    print(f'Train: {len(train)} | Test: {len(test)}')
    print(f'Accuracy: {correct / len(test):.2%} ({correct}/{len(test)})')
    print('           predicted ham   predicted spam')
    for label in CLASSES:
        print(f'{label:5s}     {confusion[label, "ham"]:13d} {confusion[label, "spam"]:16d}')
    print('\nExamples:')
    for message in ['Can we meet after class?', 'Congratulations! Claim your free cash prize now!']:
        print(f'{model.predict(message)}: {message}')

if __name__ == '__main__':
    main()
