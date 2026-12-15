import pandas as pd
import numpy as np
from pathlib import Path

data_file = Path(__file__).parent / "student_data.csv"
df = pd.read_csv(data_file)

first_day = df[df["Day"] == 1]
moods = first_day["Mood"].values
initial_H = np.sum(moods == "H") / len(moods)
initial_S = np.sum(moods == "S") / len(moods)

print("Initial Probability Distribution:")
print(f"P(H) = {initial_H:.4f}")
print(f"P(S) = {initial_S:.4f}")
print()

transitions = {"H": {"H": 0, "S": 0}, "S": {"H": 0, "S": 0}}
for student_id in df["StudentID"].unique():
    student_data = df[df["StudentID"] == student_id].sort_values("Day")
    mood_seq = student_data["Mood"].values
    for i in range(len(mood_seq) - 1):
        transitions[mood_seq[i]][mood_seq[i + 1]] += 1

trans_matrix = {}
for from_mood in ["H", "S"]:
    total = transitions[from_mood]["H"] + transitions[from_mood]["S"]
    trans_matrix[from_mood] = {
        "H": transitions[from_mood]["H"] / total,
        "S": transitions[from_mood]["S"] / total
    }

print("Transition Matrix:")
for from_mood in ["H", "S"]:
    for to_mood in ["H", "S"]:
        print(f"P({to_mood}|{from_mood}) = {trans_matrix[from_mood][to_mood]:.4f}")
print()

emissions = {"H": {"R": 0, "G": 0, "B": 0}, "S": {"R": 0, "G": 0, "B": 0}}
for student_id in df["StudentID"].unique():
    student_data = df[df["StudentID"] == student_id]
    for _, row in student_data.iterrows():
        emissions[row["Mood"]][row["ShirtColor"]] += 1

emit_matrix = {}
for mood in ["H", "S"]:
    total = emissions[mood]["R"] + emissions[mood]["G"] + emissions[mood]["B"]
    emit_matrix[mood] = {
        "R": emissions[mood]["R"] / total,
        "G": emissions[mood]["G"] / total,
        "B": emissions[mood]["B"] / total
    }

print("Emission Matrix:")
for mood in ["H", "S"]:
    for color in ["R", "G", "B"]:
        print(f"P({color}|{mood}) = {emit_matrix[mood][color]:.4f}")
print()

observed = ["R", "B", "G"]
sequences = [
    ["H", "H", "H"],
    ["H", "H", "S"],
    ["H", "S", "H"],
    ["H", "S", "S"],
    ["S", "H", "H"],
    ["S", "H", "S"],
    ["S", "S", "H"],
    ["S", "S", "S"]
]

print("Joint Probability Calculations:")
print("-" * 60)

probabilities = {}
for seq in sequences:
    initial_prob = initial_H if seq[0] == "H" else initial_S
    trans_prob = trans_matrix[seq[0]][seq[1]] * trans_matrix[seq[1]][seq[2]]
    emit_prob = emit_matrix[seq[0]][observed[0]] * emit_matrix[seq[1]][observed[1]] * emit_matrix[seq[2]][observed[2]]
    joint_prob = initial_prob * trans_prob * emit_prob
    probabilities["".join(seq)] = joint_prob

    seq_str = ",".join(seq)
    print(f"Sequence: {seq_str}")
    print(f"  Initial: P({seq[0]}) = {initial_prob:.4f}")
    print(f"  Transition: P({seq[1]}|{seq[0]}) * P({seq[2]}|{seq[1]}) = {trans_matrix[seq[0]][seq[1]]:.4f} * {trans_matrix[seq[1]][seq[2]]:.4f} = {trans_prob:.6f}")
    print(f"  Emission: P({observed[0]}|{seq[0]}) * P({observed[1]}|{seq[1]}) * P({observed[2]}|{seq[2]}) = {emit_matrix[seq[0]][observed[0]]:.4f} * {emit_matrix[seq[1]][observed[1]]:.4f} * {emit_matrix[seq[2]][observed[2]]:.4f} = {emit_prob:.6f}")
    print(f"  Joint Probability: {joint_prob:.6f}")
    print()

best_seq = max(probabilities, key=probabilities.get)
best_prob = probabilities[best_seq]

print("=" * 60)
print(f"Most Likely Mood Sequence: {best_seq[0]},{best_seq[1]},{best_seq[2]}")
print(f"Probability: {best_prob:.6f}")