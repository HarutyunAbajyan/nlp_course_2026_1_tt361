Lab 7 | Estimating a hidden Markov model
Eduard Tsakanyan, TT361

Run python mood_analysis.py, or open Lab_07.ipynb in Colab.
Only standard Python modules are necessary.

Student records are sorted by student and day. The first mood of each
student contributes to the initial distribution. Consecutive moods from
the same student contribute to the transition matrix; every mood-color
pair contributes to the emission distribution. Each row is normalized
to obtain probabilities.

For observations Red, Blue, Green, the script enumerates all eight mood
paths and multiplies the six relevant probabilities for each path.
The highest joint probability is 0.016204740 for Happy-Sad-Happy.
Normalizing over all paths gives a conditional probability of 62.21%.

See results.txt for the computed matrices and individual products.
