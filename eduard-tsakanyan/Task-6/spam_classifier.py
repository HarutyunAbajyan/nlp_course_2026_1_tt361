# Lab 6 - SMS spam detection with a class-conditional Markov model
# Eduard Tsakanyan, TT361

import csv
import re
from collections import Counter
from math import log
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
LABELS = ('ham', 'spam')
START = '<START>'
UNKNOWN = '<UNK>'


def words(text):
    return re.findall(r'[a-z0-9]+', text.lower())


def read_messages():
    with (ROOT / 'spam.csv').open(encoding='utf-8-sig', newline='') as stream:
        return [(r['Category'].lower().strip(), words(r['Message']))
                for r in csv.DictReader(stream)
                if r['Category'].lower().strip() in LABELS]


def pair_counts(messages):
    transitions, totals = Counter(), Counter()
    for tokens in messages:
        sequence = [START] + tokens
        for left, right in zip(sequence, sequence[1:]):
            transitions[left, right] += 1
            totals[left] += 1
    return transitions, totals


def train(rows):
    vocabulary = {word for _, tokens in rows for word in tokens}
    vocabulary.add(UNKNOWN)
    data = {}
    for label in LABELS:
        subset = [tokens for target, tokens in rows if target == label]
        transitions, totals = pair_counts(subset)
        data[label] = (len(subset) / len(rows), transitions, totals)
    return vocabulary, data


def classify(tokens, model):
    vocabulary, data = model
    sequence = [START] + [w if w in vocabulary else UNKNOWN for w in tokens]
    scores = {}
    for label, (prior, transitions, totals) in data.items():
        score = log(prior)
        for left, right in zip(sequence, sequence[1:]):
            probability = (transitions[left, right] + 1) / (totals[left] + len(vocabulary))
            score += log(probability)
        scores[label] = score
    return max(scores, key=scores.get)


def main():
    rows = read_messages()
    Random(19).shuffle(rows)
    boundary = int(0.8 * len(rows))
    training, testing = rows[:boundary], rows[boundary:]
    model = train(training)
    counts = Counter((actual, classify(tokens, model)) for actual, tokens in testing)
    correct = sum(counts[label, label] for label in LABELS)
    print(f'Dataset: {len(rows)} SMS')
    print(f'Training set: {len(training)} | Test set: {len(testing)}')
    print(f'Accuracy: {correct / len(testing):.2%} ({correct}/{len(testing)})')
    print('Actual / predicted       ham    spam')
    for label in LABELS:
        print(f'{label:21s} {counts[label, "ham"]:5d} {counts[label, "spam"]:7d}')
    recall = counts['spam', 'spam'] / (counts['spam', 'ham'] + counts['spam', 'spam'])
    print(f'Spam recall: {recall:.2%}')
    print('\nNew messages:')
    for message in ('Please send me the homework after lunch.', 'Claim your free prize. Call now!'):
        print(f'{classify(words(message), model)}: {message}')


if __name__ == '__main__':
    main()
