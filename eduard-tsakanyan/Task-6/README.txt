Lab 6 | Markov chains and Bayesian classification
Eduard Tsakanyan, TT361

No additional packages are required. Extract the archive and run:
    python poetry.py
    python spam_classifier.py

Task 1. The poetry program reads the first 20 non-empty lines from the
provided Robert Frost file. It calculates starting-word frequencies and
conditional distributions for one-word and two-word contexts. Random
weighted selection creates four lines; the END symbol stops a line.
The random seed makes the demonstration reproducible.

Task 2. SMS are tokenized and shuffled (seed 19) before allocating 80%
to training. A separate transition-count table represents each class.
A START token represents the initial-word distribution; one extra count
is added to every possible next word (Laplace smoothing). Log probabilities
plus the class prior give the Bayes decision score.

The evaluation uses only held-out messages:
    1093 of 1115 correct (98.03% accuracy).
    113 of 135 spam messages detected (83.70% recall).
    No legitimate test messages were predicted as spam.

The TXT files contain the actual outputs of the revised scripts.
The notebook allows both scripts to run in Google Colab.
