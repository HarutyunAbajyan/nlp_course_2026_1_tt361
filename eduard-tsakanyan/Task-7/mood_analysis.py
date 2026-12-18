# Lab 7 - Hidden Markov model for students' moods
# Eduard Tsakanyan, TT361

import csv
from collections import Counter
from itertools import groupby, product
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MOODS = ('H', 'S')
SHIRTS = ('R', 'G', 'B')


def normalize(counter, options):
    total = sum(counter.values())
    return {option: counter[option] / total for option in options}


def estimate():
    with (ROOT / 'student_data.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = sorted(csv.DictReader(stream),
                      key=lambda row: (row['StudentID'], int(row['Day'])))
    starting = Counter()
    moves = {m: Counter() for m in MOODS}
    colors = {m: Counter() for m in MOODS}
    for _, records in groupby(rows, key=lambda row: row['StudentID']):
        days = list(records)
        starting[days[0]['Mood']] += 1
        previous = None
        for day in days:
            mood = day['Mood']
            colors[mood][day['ShirtColor']] += 1
            if previous is not None:
                moves[previous][mood] += 1
            previous = mood
    return (normalize(starting, MOODS),
            {m: normalize(moves[m], MOODS) for m in MOODS},
            {m: normalize(colors[m], SHIRTS) for m in MOODS})


def path_probability(path, observations, initial, transition, emission):
    factors = [initial[path[0]], emission[path[0]][observations[0]]]
    for previous, current, color in zip(path, path[1:], observations[1:]):
        factors += [transition[previous][current], emission[current][color]]
    return factors, prod(factors)


def show_matrix(title, matrix, columns):
    print('\n' + title)
    print('     ' + ' '.join(f'{c:>10s}' for c in columns))
    for mood in MOODS:
        print(f'{mood:>4s} ' + ' '.join(f'{matrix[mood][c]:10.6f}' for c in columns))


def main():
    initial, transition, emission = estimate()
    print('Initial distribution:', ', '.join(f'{m}={p:.6f}' for m, p in initial.items()))
    show_matrix('Transition matrix', transition, MOODS)
    show_matrix('Emission matrix', emission, SHIRTS)
    observations = ('R', 'B', 'G')
    print('\nObserved shirt colors:', ' - '.join(observations))
    results = {}
    for path in product(MOODS, repeat=3):
        factors, probability = path_probability(path, observations, initial, transition, emission)
        label = ''.join(path)
        results[label] = probability
        print(f'{label}: ' + ' * '.join(f'{p:.6f}' for p in factors) + f' = {probability:.9f}')
    best = max(results, key=results.get)
    print(f'\nMost likely path: {" - ".join(best)}')
    print(f'Joint probability: {results[best]:.9f}')
    print(f'Conditional probability given colors: {results[best] / sum(results.values()):.2%}')


if __name__ == '__main__':
    main()
