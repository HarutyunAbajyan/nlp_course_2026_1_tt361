"""Place student_data.csv beside this file and run python3 Homework_7.py."""

import csv
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path


MOODS = ("H", "S")
COLORS = ("R", "G", "B")


def read_students(path):
    students = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            student = row["StudentID"]
            day = int(row["Day"])
            mood, color = row["Mood"], row["ShirtColor"]
            if mood not in MOODS or color not in COLORS:
                raise ValueError(f"Invalid mood or color for student {student}, day {day}")
            if day in students[student]:
                raise ValueError(f"Repeated day {day} for student {student}")
            students[student][day] = (mood, color)
    return students


def probabilities(counts, labels):
    total = sum(counts.values())
    if not total:
        raise ValueError("Cannot estimate a distribution without observations.")
    return {label: Fraction(counts[label], total) for label in labels}


def learn(students):
    starts = Counter()
    transitions = {m: Counter() for m in MOODS}
    emissions = {m: Counter() for m in MOODS}

    for student, days in students.items():
        if 1 not in days:
            raise ValueError(f"Missing first day for student {student}")
        starts[days[1][0]] += 1
        for day, (mood, color) in days.items():
            emissions[mood][color] += 1
            # Only count a transition if this student has a record the next day.
            if day + 1 in days:
                next_mood = days[day + 1][0]
                transitions[mood][next_mood] += 1

    initial = probabilities(starts, MOODS)
    transition = {m: probabilities(transitions[m], MOODS) for m in MOODS}
    emission = {m: probabilities(emissions[m], COLORS) for m in MOODS}
    return initial, transition, emission


def print_table(title, columns, rows):
    print(title)
    print(" " * 8 + "".join(f"{col:>12}" for col in columns))
    for label, row in rows.items():
        print(f"{label:<8}" + "".join(f"{float(row[col]):12.6f}" for col in columns))
    print()


def main(path):
    students = read_students(path)
    initial, transition, emission = learn(students)
    print("H = Happy, S = Sad. R = Red, G = Green, B = Blue.\n")
    print_table("Initial distribution", MOODS, {"Day 1": initial})
    print_table("Transition matrix (row = current mood, column = next mood)", MOODS, transition)
    print_table("Emission matrix (row = mood, column = shirt color)", COLORS, emission)

    print("Observed shirts: R B G")
    print("Joint probability of the moods and the three shirt colors")
    print("P(M1) * P(R|M1) * P(M2|M1) * P(B|M2) * P(M3|M2) * P(G|M3)\n")
    scores = {}
    for moods in product(MOODS, repeat=3):
        first, second, third = moods
        factors = [
            initial[first], emission[first]["R"],
            transition[first][second], emission[second]["B"],
            transition[second][third], emission[third]["G"],
        ]
        scores[moods] = prod(factors)
        calculation = " * ".join(map(str, factors))
        print(f"{' '.join(moods)}: {calculation:<43} = {float(scores[moods]):.10f}")

    best = max(scores, key=scores.get)
    names = {"H": "Happy", "S": "Sad"}
    print("\nMost likely moods:", " -> ".join(names[m] for m in best))
    print(f"Joint probability: {float(scores[best]):.10f}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("student_data.csv")
    try:
        main(path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Could not analyze student data: {error}")
