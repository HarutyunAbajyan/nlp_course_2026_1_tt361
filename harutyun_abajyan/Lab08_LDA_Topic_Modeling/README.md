# LDA Topic Modeling: 20 Newsgroups

**Student:** Harutyun Abajyan, **ID:** 36111. Natural Language Processing (Karen Nikoghosyan)

## Files

| File | What it is |
|---|---|
| `train_lda.py` | Part 1: preprocessing, dictionary, Bag-of-Words, LDA training, saving, topics with top 15 words |
| `label_topics.py` | Part 2: shows the top 20 words of every topic, asks for a name (Enter keeps `Topic N`), saves `models/topic_labels.json` |
| `inference.py` | Part 3: topic summary, then classification of the 5 sample documents (top 3 topics, probabilities, top 5 words). Optional: `--text "..."` or `--interactive` |
| `lda_common.py` | settings and the preprocessing function, shared by the three scripts (new documents are preprocessed exactly like the training data) |
| `extra_checks.py` | not required: words 1-40 of every topic, and a check that inference gives the same top topic with 50 different random starts |
| `models/` | the saved model (`lda_model.gensim` + its `.state`, `.id2word`, `.expElogbeta.npy` files), `dictionary.gensim`, `topic_labels.json` |
| `outputs/` | the console output of the three runs, and `topic_names_input.txt` (the names given to the topics) |

## How to run

```
pip install gensim scikit-learn
python train_lda.py                                       # ~10 s (+ the 20 Newsgroups download the first time)
python label_topics.py                                    # type a name for each topic
python label_topics.py < outputs/topic_names_input.txt    # or: reuse the names used here
python inference.py
```

The outputs in `outputs/` were made with:
`python train_lda.py > outputs/1_train_output.txt`,
`python label_topics.py < outputs/topic_names_input.txt > outputs/2_labeling_output.txt`,
`python inference.py > outputs/3_inference_output.txt`.
Training uses `random_state=36111`, so a new run prints the same topics and probabilities.

## Settings (as required)

* Data: first 1,000 documents of the 20 Newsgroups training subset, headers, footers and quotes removed.
* Preprocessing: tokenize (`gensim.utils.tokenize`), lowercase, remove Gensim's `STOPWORDS`, keep words with
  3 or more characters, `filter_extremes(no_below=5, no_above=0.5)`.
* LDA: `num_topics=10`, `passes=15`, `alpha='auto'`, `eta='auto'`.

## Results

**Preprocessing:** 80,446 tokens; the dictionary went from 18,548 words down to 2,544 after removing rare and
common words. 30 of the 1,000 documents have no words left (28 have no tokens at all after preprocessing; 2 more
lose their last words in the dictionary filter). Mean c_v coherence of
the topics: 0.450 (extra, not required).

**Topics and the names given to them:**

| Topic | Name | Top words |
|---|---|---|
| 0 | Religion: Christianity | father, son, jesus, said, church, believe, people, greek, spirit, holy, god |
| 1 | Encryption & Phones | com, know, like, time, chip, phone, key, keys, clipper |
| 2 | Morality & Belief | good, excellent, know, missing, god, israel, truth, cover, moral, morality |
| 3 | General Discussion | like, people, look, car, brian, better, use, matter, right, time |
| 4 | Debate & Logic | max, people, argument, true, think, example, know, conclusion, truth, false |
| 5 | Space & NASA | space, new, nasa, shuttle, orbit, mission, launch, earth |
| 6 | Health & Public Data | health, use, scsi, number, users, medical, national, windows, software, april |
| 7 | Computers & Software | thanks, problem, use, windows, program, card, mail, files, disk, memory, software |
| 8 | Bible & Hockey (mixed) | jesus, people, god, think, good, period, time, matthew, play, power (and game at 16) |
| 9 | Armenian History & Sports | armenian, armenians, turkish, genocide, soviet, government, russian, war (and team, games, league, players, game further down) |

10 topics for 20 newsgroups means LDA has to merge groups. Looking further down the word lists (`extra_checks.py`,
output in `outputs/4_extra_checks.txt`) showed that the hockey/baseball words went into topics 8 and 9, so those two
names say what they mix. Topic 4 starts with `max`, which comes from a few posts that contain encoded binary data.

**The 5 sample documents:**

| Sample | Top 1 | Top 2 | Top 3 | Correct? |
|---|---|---|---|---|
| 1 graphics card / GPU | Computers & Software 0.527 | Debate & Logic 0.436 | Bible & Hockey 0.006 | yes |
| 2 exoplanet / research | Religion: Christianity 0.517 | Armenian History & Sports 0.432 | Computers & Software 0.009 | no (Space expected) |
| 3 basketball championship | Armenian History & Sports 0.950 | Computers & Software 0.008 | Bible & Hockey 0.007 | the sports part of a mixed topic |
| 4 Congress / healthcare bill | General Discussion 0.636 | Space & NASA 0.190 | Armenian History & Sports 0.143 | partly (topic 3 holds *president*, *states*, *defense*) |
| 5 Italian cooking | Bible & Hockey 0.557 | Encryption & Phones 0.370 | Computers & Software 0.014 | no topic fits (no food topic) |

**Why some samples are misclassified:**

* The sample texts are short and only 5-12 of their words are in the 2,544-word dictionary (sample 5:
  *love, food, home, favorite, difference*). Words like *exoplanet, orbiting, habitable, GPU, gaming* are not in it.
  There is no stemming, so *orbiting* does not match the topic word *orbit*.
* The model was trained on only 1,000 posts, and some subjects are hardly in them (food, basketball).
* With 10 topics for 20 newsgroups some topics are mixtures, so a sports text goes to "Armenian History & Sports".
* The result is not caused by randomness in inference: classifying every sample 50 times with different random
  initialisations gave the same top topic every time (`extra_checks.py`, `outputs/4_extra_checks.txt`).

More documents (the whole training set has 11,314) or more topics would give cleaner topics. The task fixes these
settings, so they were not changed.
