# Lab 6 - Poetry with Markov chains
# Eduard Tsakanyan, TT361

import re
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parent
STOP = '<END>'


def probabilities(counts):
    total = sum(counts.values())
    return {word: number / total for word, number in counts.items()}


def build_chains(lines):
    initial, order_one, order_two = Counter(), defaultdict(Counter), defaultdict(Counter)
    for line in lines:
        tokens = re.findall('[a-z]+', line.lower())
        if not tokens:
            continue
        initial[tokens[0]] += 1
        tokens.append(STOP)
        for i in range(len(tokens) - 1):
            order_one[tokens[i]][tokens[i + 1]] += 1
            if i > 0:
                order_two[tuple(tokens[i - 1:i + 1])][tokens[i + 1]] += 1
    return probabilities(initial), {
        w: probabilities(c) for w, c in order_one.items()
    }, {pair: probabilities(c) for pair, c in order_two.items()}


def sample(distribution, rng):
    return rng.choices(list(distribution), weights=list(distribution.values()))[0]


def make_line(chains, rng):
    starts, one, two = chains
    line = [sample(starts, rng)]
    for _ in range(59):
        options = two.get(tuple(line[-2:])) if len(line) > 1 else None
        options = options or one.get(line[-1], {STOP: 1})
        word = sample(options, rng)
        if word == STOP:
            break
        line.append(word)
    return ' '.join(line).capitalize()


def main():
    source = (ROOT / 'robert_frost.txt').read_text(encoding='utf-8-sig')
    lines = [line for line in source.splitlines() if line.strip()][:20]
    chains = build_chains(lines)
    rng = Random(22)
    print('Initial word probabilities:')
    for word, probability in sorted(chains[0].items()):
        print(f'{word}: {probability:.3f}')
    print(f'First-order contexts: {len(chains[1])}')
    print(f'Second-order contexts: {len(chains[2])}')
    print('\nGenerated stanza:')
    for _ in range(4):
        print(make_line(chains, rng))


if __name__ == '__main__':
    main()
