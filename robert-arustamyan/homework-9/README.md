# Homework 9: Armenian Word2Vec

A skip-gram Word2Vec model with negative sampling, trained with Gensim on the Armenian news corpus (`ilur-news-corpus`).

| File | What it does |
|---|---|
| `preprocessing.py` | cleans the articles, splits them into sentences and words, removes rare words |
| `train_word2vec.py` | trains the model and saves it to `models/word2vec_hy.model` |
| `evaluate.py` | most similar words, word-pair similarities and the Armenian analogy test |
| `output_train.txt`, `output_evaluate.txt` | console output of the two scripts |

## How to run

```bash
pip install -r requirements.txt
# extract ilur-news-corpus.7z here, so that ilur-news-corpus/ and word_analogy_task_hy.txt are next to the scripts
python train_word2vec.py     # about 7 minutes
python evaluate.py
```

The corpus and the trained model (53 MB) are not committed.

## Preprocessing

Steps, in the order they run:

1. **Abbreviation endings:** `ՀՀ-ի`, `ԱԺ-ում` become `ՀՀ`, `ԱԺ`.
2. **Marks inside words:** `՛ ՜ ՞` are deleted without splitting the word (`ինչո՞ւ` becomes `ինչու`).
3. **Armenian characters:** Unicode NFKC, lowercase, soft hyphens removed, and `եւ` replaced with `և`. The corpus writes this letter both ways (16,363 times `եւ`, 46,028 times `և`).
4. **Links:** URLs and e-mail addresses are removed.
5. **Dates and times:** `05.12.2012`, `09.00`, `14:30` are removed together with a glued ending (`09.00-ի`). This runs before sentence splitting, because their `:` and `.` are not sentence ends.
6. **Numbers:** removed together with a glued ending (`4-ին`, `20-ամյա`).
7. **Sentences:** split on `։`, on `:` (the corpus types it instead of `։`), on `…`, `!`, `?` and line breaks. The `.` is not a sentence end, in Armenian it marks abbreviations.
8. **Words:** only runs of Armenian letters are kept, so punctuation and Latin or Russian text are dropped. Single letters are dropped too (initials, units), except the words `է`, `և`, `ի`.
9. **Rare words:** words that occur fewer than 5 times in the whole corpus are removed.

| | Sentences | Tokens | Unique words |
|---|---|---|---|
| Before removing rare words | 90,910 | 1,342,716 | 86,965 |
| After | 90,562 | 1,240,210 | 21,911 |

Only the `train/` part of the corpus is used (9,943 articles in 7 categories).

## Model

| Parameter | Value |
|---|---|
| architecture | skip-gram (`sg=1`) with negative sampling (`hs=0`) |
| vector_size | 300 |
| window_size | 5 |
| negative_samples | 15 |
| epochs | 20 |

`min_count` is 1 because rare words are already removed in preprocessing. Training uses one thread and a fixed seed.

## Results

Nearest words look reasonable for words that are frequent in the news:

| Word | Some of its 8 most similar words |
|---|---|
| անձրև | ամպրոպ, կարճատև, սպասվում, մառախուղից, դադարներով, տեղումներ, կարկուտ |
| հրդեհ | բռնկվել, խճուղի, բերդավան, ահազանգ, անտառում |
| կուսակցություն | վերածնունդ, օրինաց, դաշինք, դեմոկրատներ, դաշնակցություն |
| ֆուտբոլ | բասկետբոլ, աթլետիկա, հարձակողական, բավարիան, մեսսի |
| դրամ | մլրդ, դրամին, ռուբլի, բարելի, ցենտ |

Related pairs are closer than unrelated ones: `ձյուն - անձրև` 0.62 and `դոլար - եվրո` 0.48, against `ֆուտբոլ - անձրև` 0.11.

The analogy test (`word_analogy_task_hy.txt`, 15,646 questions) is much harder for this model:

- only 1,557 questions have all four words in the vocabulary, mostly because country and capital names are rare in the corpus;
- 23 of them are answered correctly (1.5%).

The corpus has 1.2 million tokens. That is enough to group words by topic, but too little to learn the regular vector offsets that analogies need.
