# Norik Qocharyan, tt361
# Lab 7: Hidden Markov Model - Student Mood Analysis
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATES = ('H', 'S')
COLORS = ('R', 'G', 'B')

def learn(path):
    students = defaultdict(list)
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            students[row['StudentID']].append((int(row['Day']), row['Mood'], row['ShirtColor']))
    start = Counter()
    transition = defaultdict(Counter)
    emission = defaultdict(Counter)
    for records in students.values():
        records.sort()
        start[records[0][1]] += 1
        for _, mood, color in records:
            emission[mood][color] += 1
        for today, tomorrow in zip(records, records[1:]):
            transition[today[1]][tomorrow[1]] += 1
    pi = {mood: start[mood] / len(students) for mood in STATES}
    A = {a: {b: transition[a][b] / sum(transition[a].values()) for b in STATES} for a in STATES}
    B = {a: {c: emission[a][c] / sum(emission[a].values()) for c in COLORS} for a in STATES}
    return pi, A, B

def score(path, observations, pi, A, B):
    factors = [pi[path[0]], B[path[0]][observations[0]]]
    for i in range(1, len(observations)):
        factors.extend([A[path[i-1]][path[i]], B[path[i]][observations[i]]])
    probability = 1.0
    for factor in factors:
        probability *= factor
    return factors, probability

def main():
    pi, A, B = learn(HERE / 'student_data.csv')
    print('Initial probabilities:')
    print(' '.join(f'{m}={pi[m]:.6f}' for m in STATES))
    print('\nTransition matrix (from -> to):')
    print('           H          S')
    for m in STATES:
        print(m, ' '.join(f'{A[m][n]:10.6f}' for n in STATES))
    print('\nEmission matrix:')
    print('           R          G          B')
    for m in STATES:
        print(m, ' '.join(f'{B[m][c]:10.6f}' for c in COLORS))
    observations = ('R', 'B', 'G')
    print('\nSequence: R, B, G')
    best = None
    maximum = -1
    for path in product(STATES, repeat=len(observations)):
        factors, probability = score(path, observations, pi, A, B)
        print(''.join(path), ':', ' * '.join(f'{p:.6f}' for p in factors), f'= {probability:.9f}')
        if probability > maximum:
            best, maximum = path, probability
    print(f'\nMost likely mood sequence: {", ".join(best)}')
    print(f'Joint probability: {maximum:.9f}')

if __name__ == '__main__':
    main()
