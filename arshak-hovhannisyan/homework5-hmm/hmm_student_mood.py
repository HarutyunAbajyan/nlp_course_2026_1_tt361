import itertools
from collections import Counter, defaultdict

import pandas as pd

DATA_PATH = "student_data.csv"
STATES = ["H", "S"]
OBSERVATIONS = ["R", "G", "B"]
TEST_SEQUENCE = ["R", "B", "G"]


def load_sequences(path):
    df = pd.read_csv(path)
    sequences = {}
    for student_id, group in df.groupby("StudentID"):
        group = group.sort_values("Day")
        sequences[student_id] = list(group["Mood"])
        # keep shirt colors in the same order for emission counts
    return df, sequences


def initial_probabilities(sequences):
    # P(M1) = count(M1 on day 1) / number of students
    counts = Counter(moods[0] for moods in sequences.values())
    total = len(sequences)
    return {s: counts[s] / total for s in STATES}


def transition_matrix(sequences):
    # P(M2|M1) = count(M1 -> M2) / count(M1)
    pair_counts = defaultdict(int)
    state_counts = defaultdict(int)
    for moods in sequences.values():
        for m1, m2 in zip(moods[:-1], moods[1:]):
            pair_counts[(m1, m2)] += 1
            state_counts[m1] += 1
    return {
        m1: {m2: pair_counts[(m1, m2)] / state_counts[m1] for m2 in STATES}
        for m1 in STATES
    }


def emission_matrix(df):
    # P(C|M) = count(C, M) / count(M)
    pair_counts = defaultdict(int)
    state_counts = defaultdict(int)
    for mood, color in zip(df["Mood"], df["ShirtColor"]):
        pair_counts[(mood, color)] += 1
        state_counts[mood] += 1
    return {
        m: {c: pair_counts[(m, c)] / state_counts[m] for c in OBSERVATIONS}
        for m in STATES
    }


def sequence_probability(moods, colors, pi, A, B):
    # P(M1..Mn, C1..Cn) = P(M1) * P(C1|M1) * prod P(Mt|Mt-1) * P(Ct|Mt)
    p = pi[moods[0]] * B[moods[0]][colors[0]]
    for t in range(1, len(moods)):
        p *= A[moods[t - 1]][moods[t]] * B[moods[t]][colors[t]]
    return p


def print_matrix(title, matrix, columns):
    print(title)
    print("      " + "  ".join(f"{c:>8}" for c in columns))
    for row, values in matrix.items():
        print(f"{row:>5} " + "  ".join(f"{values[c]:>8.4f}" for c in columns))
    print()


def main():
    df, sequences = load_sequences(DATA_PATH)

    pi = initial_probabilities(sequences)
    A = transition_matrix(sequences)
    B = emission_matrix(df)

    print("=== Part 1: Parameter learning ===\n")
    print("Initial probabilities P(M1):")
    for s in STATES:
        print(f"  P({s}) = {pi[s]:.4f}")
    print()
    print_matrix("Transition matrix P(M2|M1):", A, STATES)
    print_matrix("Emission matrix P(C|M):", B, OBSERVATIONS)

    print("=== Part 2: Testing the model ===\n")
    print(f"Observed shirt colors: {', '.join(TEST_SEQUENCE)}\n")

    results = []
    for moods in itertools.product(STATES, repeat=len(TEST_SEQUENCE)):
        p = sequence_probability(list(moods), TEST_SEQUENCE, pi, A, B)
        results.append(("".join(moods), p))
        print(f"P({', '.join(moods)}, R, B, G) = {p:.8f}")

    best_seq, best_p = max(results, key=lambda x: x[1])
    print()
    print(f"Most likely mood sequence: {', '.join(best_seq)}  (probability {best_p:.8f})")


if __name__ == "__main__":
    main()
