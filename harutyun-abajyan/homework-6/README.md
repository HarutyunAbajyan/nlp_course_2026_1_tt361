# Homework 6 - Markov Chains

| Folder | Notebook | Task |
|---|---|---|
| `Part1_Poetry_Generator/` | `markov_poetry.ipynb` | second-order Markov chain over words, trained on Robert Frost's poems, generates new lines |
| `Part2_SMS_Spam_Classification/` | `sms_spam_markov_bayes.ipynb` | one first-order Markov chain per class (spam / ham) + Bayes' theorem, add-epsilon smoothing |

Both notebooks are saved with their outputs, so they can be read without running them.

## Data

* **Part 1:** `robert_frost.txt` (58 KB, the file given with the task) is in the folder.
* **Part 2:** `spam.csv` is **not** in the repository. It is the *SMS Spam Collection* from the UCI Machine Learning
  Repository (5,574 messages) with the two columns named `label` and `message`. To re-create it:

  1. Download <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>
     (direct link: <https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip>) and unzip
     the file `SMSSpamCollection` into `Part2_SMS_Spam_Classification/`.
  2. In that folder run:

     ```
     python -c "import pandas as pd; pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'], quoting=3, encoding='utf-8').to_csv('spam.csv', index=False)"
     ```

  This gives exactly the `spam.csv` that was used (checked: byte-for-byte identical).

## How to run

```
pip install numpy pandas scikit-learn notebook
jupyter notebook
```

Open a notebook and run all cells (Part 2 needs `spam.csv` from the step above). The random parts use the
seed 36111, so a new run gives the same numbers (Part 2: test accuracy 0.9812 with epsilon = 1).
