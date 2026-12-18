# Homework 7 - Hidden Markov Model: Student Mood Analysis

| File | What it is |
|---|---|
| `hmm_student_mood.ipynb` | Part 1: initial, transition and emission matrices learned by counting. Part 2: probability of every mood sequence for the shirt colours R, B, G and the most likely one (checked with the Viterbi algorithm) |
| `student_data.csv` | the data given with the task (1 KB: 5 students x 20 days, mood H/S and shirt colour R/G/B) |

The notebook is saved with its outputs. No model files are produced; everything is computed with exact fractions.

**Result:** the most likely mood sequence for R, B, G is **H, S, H** with P = 18204/1123375 (about 0.016205).

## How to run

```
pip install pandas notebook
jupyter notebook hmm_student_mood.ipynb
```

Run all cells; `student_data.csv` must be in the same folder (it is).
