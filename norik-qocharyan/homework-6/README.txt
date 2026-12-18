NATURAL LANGUAGE PROCESSING — LAB 6
Norik Qocharyan | Group tt361

1. Markov Chain Poetry Generator

Run: python poetry.py
Input: robert_frost.txt (the original file supplied with the task).
The program uses the first 20 non-empty lines, which form The Road Not Taken.
It removes punctuation, counts initial words and first- and second-order
transitions, then selects each word using cumulative probabilities.
END indicates that the line is finished. Four lines are printed.
poetry_output.txt contains one actual run; the poem varies each time.

2. SMS Spam Classification with Markov Chains and Bayes' Theorem

Run: python spam_classifier.py
Input: spam.csv (original dataset; CSV uses Category and Message).
The program shuffles the dataset with seed 42 and uses an 80/20 split.
It learns P(class), P(first word | class) and P(next word | previous word, class).
Laplace smoothing is used for unseen transitions and log probability is used
to prevent underflow. The greater score determines the predicted class.
The two priors and transition distributions are calculated only from training data.

Observed test result: 1087/1115 correct, 97.49% accuracy.
spam_output.txt contains the actual test result and two examples.

Requirements: Python 3. No external packages.
