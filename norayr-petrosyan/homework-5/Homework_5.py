"""Put robert_frost.txt beside this script and run python3 Homework_5.py.
Use python3 Homework_5.py --seed 46 to reproduce output.txt.
"""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


def read_poem(path):
    # The supplied file starts with the four stanzas of The Road Not Taken.
    lines = []
    stanzas = 0
    in_stanza = False
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                in_stanza = False
                continue
            if not in_stanza:
                stanzas += 1
                if stanzas > 4:
                    break
                in_stanza = True

            # Hyphens separate words. Keep apostrophes inside contractions.
            words = re.findall(r"[a-z]+(?:'[a-z]+)*", line.lower().replace("’", "'"))
            if words:
                lines.append(words)
    if not lines:
        raise ValueError("The file contains no words.")
    return lines


def probabilities(counts):
    total = sum(counts.values())
    return {word: count / total for word, count in counts.items()}


def train(lines):
    starts = Counter()
    pairs = defaultdict(Counter)
    triples = defaultdict(Counter)

    for line in lines:
        starts[line[0]] += 1
        words = line + ["END"]
        for i in range(1, len(words)):
            pairs[words[i - 1]][words[i]] += 1
            if i >= 2:
                previous_two = (words[i - 2], words[i - 1])
                triples[previous_two][words[i]] += 1

    initial = probabilities(starts)
    first_order = {word: probabilities(counts) for word, counts in pairs.items()}
    second_order = {pair: probabilities(counts) for pair, counts in triples.items()}
    return initial, first_order, second_order


def choose(distribution):
    # Each word gets an interval as wide as its probability.
    target = random.random()
    cumulative = 0
    for word, probability in distribution.items():
        cumulative += probability
        if target < cumulative:
            return word
    return word  # Allow for rounding if the sum is slightly below 1.


def generate_line(initial, first_order, second_order):
    words = [choose(initial)]
    next_word = choose(first_order[words[0]])
    while next_word != "END":
        if len(words) >= 40:
            return ""  # Discard a looping path and start another line.
        words.append(next_word)
        next_word = choose(second_order[words[-2], words[-1]])
    return " ".join(words)


def generate_poem(lines):
    initial, first_order, second_order = train(lines)
    poem = []
    for _ in range(100):
        line = generate_line(initial, first_order, second_order)
        if len(line.split()) >= 2 and line not in poem:
            poem.append(line)
        if len(poem) == 4:
            return "\n".join(poem)
    raise ValueError("Could not generate four different lines from this text.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    source = Path(__file__).with_name("robert_frost.txt")
    parser.add_argument("file", nargs="?", type=Path, default=source)
    parser.add_argument("--seed", type=int, help="Repeat a particular random sample")
    args = parser.parse_args()
    random.seed(args.seed)
    try:
        print(generate_poem(read_poem(args.file)))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not generate a poem: {error}")
