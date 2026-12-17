# Norik Qocharyan, tt361
# Lab 6: Markov chain poetry generator
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

HERE = Path(__file__).resolve().parent
END = '<END>'

def normalize(counter):
    total = sum(counter.values())
    return {word: count / total for word, count in counter.items()}

def choose(distribution):
    r = random.random()
    total = 0
    for word, probability in distribution.items():
        total += probability
        if r < total:
            return word
    return next(reversed(distribution))

def train(path):
    starts = Counter()
    first = defaultdict(Counter)
    second = defaultdict(Counter)
    lines = [line for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    # The provided file contains several poems. The Road Not Taken is the first 20 lines.
    for line in lines[:20]:
        words = re.findall(r"[a-z]+", line.lower())
        if not words:
            continue
        starts[words[0]] += 1
        words.append(END)
        for a, b in zip(words, words[1:]):
            first[a][b] += 1
        for a, b, c in zip(words, words[1:], words[2:]):
            second[a, b][c] += 1
    if not starts:
        raise ValueError('No training lines found.')
    return (normalize(starts), {w: normalize(c) for w, c in first.items()},
            {pair: normalize(c) for pair, c in second.items()})

def generate_line(initial, first, second):
    words = [choose(initial)]
    while len(words) < 60:
        if len(words) == 1:
            distribution = first.get(words[-1], {END: 1.0})
        else:
            distribution = second.get(tuple(words[-2:]), first.get(words[-1], {END: 1.0}))
        word = choose(distribution)
        if word == END:
            break
        words.append(word)
    return ' '.join(words).capitalize()

def main():
    try:
        model = train(HERE / 'robert_frost.txt')
    except (OSError, ValueError) as error:
        print('Cannot train:', error)
        return
    print('Generated poem:')
    for _ in range(4):
        print(generate_line(*model))

if __name__ == '__main__':
    main()
