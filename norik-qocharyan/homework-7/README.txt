NATURAL LANGUAGE PROCESSING — LAB 7
Norik Qocharyan | Group tt361

Hidden Markov Model: Student Mood Analysis

Run: python mood_analysis.py

Input: student_data.csv (five students, twenty days).
Each student is treated as a separate sequence ordered by day.
Initial probabilities are computed from the first day of each student.
Transition probabilities use only days with a following observation, so each
row of the transition matrix sums to one. Emission probabilities are estimated
from all observed days.

The test sequence is R, B, G. Every possible H/S path of length 3 is scored
by multiplying the initial, transition and emission probabilities.

Result: H, S, H (Happy, Sad, Happy), with joint probability 0.016204740.
The complete matrices and all eight calculations are in results.txt.

Requirements: Python 3. No external packages.
