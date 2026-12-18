# Homework 8 - LDA Topic Modeling: 20 Newsgroups

## Files

| File | What it is |
|---|---|
| `train_lda.py` | Part 1: preprocessing, dictionary, Bag-of-Words, LDA training, saving, topics with top 15 words |
| `label_topics.py` | Part 2: shows the top 20 words of every topic, asks for a name (Enter keeps `Topic N`), saves `models/topic_labels.json` |
| `inference.py` | Part 3: topic summary, then classification of the 5 sample documents (top 3 topics, probabilities, top 5 words). Optional: `--text "..."` or `--interactive` |
| `lda_common.py` | settings and the preprocessing function, shared by the three scripts (new documents are preprocessed exactly like the training data) |
| `extra_checks.py` | not required: words 1-40 of every topic, and a check that inference gives the same top topic with 50 different random starts |
| `compare_more_docs_lemmatization.py` | not required: the experiment from the review (more documents, lemmatization), see the last section |
| `models/topic_labels.json` | the names given to the topics. The model files themselves are **not** in the repository: `train_lda.py` re-creates them (see below) |
| `outputs/` | the console output of every run, and `topic_names_input.txt` (the names given to the topics) |

## Data and model files

* **Data:** nothing to download by hand. `train_lda.py` loads 20 Newsgroups with scikit-learn's
  `fetch_20newsgroups`, which downloads it (about 14 MB) the first time and keeps it in `~/scikit_learn_data`.
  The original dataset page: <http://qwone.com/~jason/20Newsgroups/>.
* **Model:** `python train_lda.py` writes `models/lda_model.gensim` (+ `.state`, `.id2word`, `.expElogbeta.npy`) and
  `models/dictionary.gensim` in about 10 seconds. Training uses `random_state=36111`, so the re-created model is the
  same: re-creating it from an empty `models/` folder and running all scripts again gave outputs identical to the
  ones in `outputs/` (only the training time differs). `inference.py` and `extra_checks.py` need these files, so run
  `train_lda.py` first.

## How to run

```
pip install gensim scikit-learn nltk
python train_lda.py                                       # ~10 s (+ the 20 Newsgroups download the first time)
python label_topics.py                                    # type a name for each topic
python label_topics.py < outputs/topic_names_input.txt    # or: reuse the names used here
python inference.py
python extra_checks.py                                    # optional
python compare_more_docs_lemmatization.py                 # optional, about 5 minutes
```

The outputs in `outputs/` were made with:
`python train_lda.py > outputs/1_train_output.txt`,
`python label_topics.py < outputs/topic_names_input.txt > outputs/2_labeling_output.txt`,
`python inference.py > outputs/3_inference_output.txt`,
`python extra_checks.py > outputs/4_extra_checks.txt`,
`python compare_more_docs_lemmatization.py > outputs/5_more_docs_lemmatization.txt`.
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

The required model above keeps the settings the task fixes. The next section tries what changes when they are relaxed.

## Optional: more documents and lemmatization (from the review)

Question from the review: the exoplanet sample got "Religion". What happens with more documents, or with simple
lemmatization? `compare_more_docs_lemmatization.py` trains the same LDA (10 topics, 15 passes, `alpha`/`eta` 'auto',
same filtering, `random_state=36111`) and changes only the data size and the preprocessing. Lemmatization = NLTK
`WordNetLemmatizer`, first as a noun, then as a verb (*planets -> planet*, *orbiting -> orbit*,
*scientists -> scientist*). Full output: `outputs/5_more_docs_lemmatization.txt`. The "space topic" is the topic with
the most space words (*space, nasa, orbit, launch, ...*) in its top 20 words.

| Model | Dictionary | Sample 2 words in the dictionary | Top topic of sample 2 | Space topic for sample 2 |
|---|---|---|---|---|
| A: 1,000 docs (the submitted model) | 2,544 | 8 | religion topic, p = 0.517 | rank 5, p = 0.007 |
| B: 1,000 docs + lemmatization | 2,198 | 10 (*scientist*, *orbit* now match) | **space topic, p = 0.831** | rank 1 |
| C: 11,314 docs | 15,383 | 18 | politics/general topic, p = 0.389 | rank 2, p = 0.336 |
| D: 11,314 docs + lemmatization | 11,671 | 17 | "science/book" topic, p = 0.495 | rank 2, p = 0.330 |
| E: as D, but 20 topics | 11,671 | 17 | **space topic, p = 0.724** | rank 1 |

Model A gives exactly the submitted result, so the comparison starts from the same point.

What this shows:

* **Lemmatization** fixes sample 2 on the 1,000 documents. *orbiting* becomes *orbit* and *scientists* becomes
  *scientist*, which are in the space topic, so the space topic gets p = 0.831. It is not a fix for everything:
  in the same model the graphics card, basketball and Congress samples get worse topics. The simple WordNet
  lemmatizer without part-of-speech tags also makes mistakes (*does -> doe*, *bit(s) -> bite*, *ground -> grind*).
* **More documents** gives much cleaner topics. With all 11,314 posts there is a clear hardware topic, a sports topic
  (*game, team, hockey, season, league*) and a politics topic, and samples 1, 3 and 4 get the right topic. The
  exoplanet text now knows 18 words instead of 8, and the space topic moves from rank 5 (p = 0.007) to rank 2
  (p = 0.336). It is still not first, because with only 10 topics for 20 newsgroups LDA merges *space* with other
  subjects: with cars in C, with encryption and sports in D.
* **Both, plus enough topics:** with 20 topics (one per newsgroup) the space topic is clean
  (*space, nasa, research, launch, earth, satellite, orbit, mission, moon, shuttle*) and sample 2 goes to it with
  p = 0.724. Basketball goes to the sports topic and Congress to the politics topic as well, but the graphics card
  text now goes to a *car, buy, price* topic (p = 0.382) instead of the hardware topic. Five short samples are a
  small test, so one changed sample says little on its own.

So the "Religion" result came from three things together: too few documents (most words of the sample were unknown),
no lemmatization (*orbiting* did not match *orbit*), and too few topics (space had to share a topic). Sample 5
(Italian cooking) has no matching topic in any model, because 20 Newsgroups has no food group.
