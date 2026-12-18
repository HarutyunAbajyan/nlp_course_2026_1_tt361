# Homework 10: GloVe vs Word2Vec vs FastText

GloVe is trained on the Brown corpus and compared with Word2Vec and FastText on the same data and the same four experiments.

| File | What it does |
|---|---|
| `dataset.py` | Task 1.1: all Brown sentences plus my test sentences (Groups 1-6) |
| `train_glove.py` | Tasks 1.2-1.3: trains GloVe and saves the vectors to `models/glove_vectors.txt` |
| `experiments.py` | Part 2: trains Word2Vec and FastText on the same sentences, loads GloVe, runs Experiments 1-4 |
| `output_dataset.txt`, `output_train_glove.txt`, `output_experiments.txt` | console output of the three scripts |

## How to run

`glove_python_binary` has builds only for Linux and Windows with Python 3.6-3.8, so on my Mac I train GloVe in a container:

```bash
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work python:3.8-slim \
    sh -c "pip install glove_python_binary nltk && python train_glove.py"
pip install -r requirements.txt
python experiments.py        # about 2 minutes
```

`python train_glove.py` also works without the package. Then it uses a NumPy version of the same model that is inside the script: the same co-occurrence matrix, loss and AdaGrad updates, but in mini-batches instead of pair by pair. The committed results come from the package.

The saved vectors (38 MB) are not committed.

## Part 1: Training

**Data.** 56,766 Brown sentences and 14 test sentences, 981,853 tokens, 40,236 unique words. Words are lowercased and only alphabetic tokens are kept.

The test sentences add the `teach`, `compute` and `natural` families (Groups 1-3) and the three rare words, two times each (Groups 4-6). The OOV test words are never added.

**Parameters.** All three models use vector_size 100, window 5, epochs 10, min_count 1.

| Model | Other settings |
|---|---|
| GloVe | learning_rate 0.05, x_max 100, alpha 0.75 |
| Word2Vec | skip-gram, 5 negative samples |
| FastText | skip-gram, 5 negative samples, character n-grams of length 3-6 |

The co-occurrence matrix weights a pair of words by 1/distance.

## Part 2: Results

### Experiment 1: OOV words

| Word | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teachable, unteacher, supercomputer, miscomputation | no vector | vector from n-grams | no vector |
| unnaturally | in vocabulary | in vocabulary | in vocabulary |

- Only FastText can produce a vector for an unseen word. Word2Vec and GloVe store one vector per known word and nothing else.
- The FastText vectors are sensible: `teachable` is closest to `unteachable`, `unteacher` to `teacher`, `supercomputer` to `computer`, `miscomputation` to `recomputation` and `computation`.
- `unnaturally` is not really OOV: it occurs once in the Brown corpus itself, so with min_count 1 every model has it.

### Experiment 2: Rare words

| Pair | Word2Vec | FastText | GloVe |
|---|---|---|---|
| unteachable, teacher | 0.685 | 0.684 | -0.903 |
| recomputation, computation | 0.830 | **0.972** | 0.897 |
| unnaturalness, natural | 0.623 | **0.806** | -0.896 |

- FastText is best on two pairs and equal to Word2Vec on the first one. A rare word shares most of its n-grams with the common word.
- GloVe gives a strongly negative similarity for two of the three pairs. The rare words occur 2-3 times, so they have very few co-occurrence counts to learn from.

### Experiment 3: Morphological relationships

| Model | teaching | computation |
|---|---|---|
| Word2Vec | counseling, selecting, publishing, continuing, qualifications | glossary, iocs, paralanguage, reversible, maximizes |
| FastText | aching, preaching, approaching, attaching, bleaching | recomputation, compilation, complication, compensation, consummation |
| GloVe | roads, physical, management, industrial, scientific | reminding, thrift, bathing, mountainous, narrower |

Mean similarity between the words of one family:

| Family | Word2Vec | FastText | GloVe |
|---|---|---|---|
| teach, teacher, teaching, teaches | 0.679 | **0.731** | -0.140 |
| compute, computer, computation, computed, computational | 0.782 | **0.800** | 0.252 |

- Word2Vec finds words used in similar contexts (`counseling`, `qualifications`). For `computation`, which occurs only 11 times, the neighbours are weak.
- FastText finds words with the same spelling pattern (`-aching`, `-ation`). It is the only model that returns a word with the same root (`recomputation`), but shared letters are not always shared meaning.
- GloVe's neighbours are unrelated words, all with similarity above 0.95.

### Experiment 4: Morphological analogies

| Question | Expected | Word2Vec | FastText | GloVe |
|---|---|---|---|---|
| teacher : teaching = computer : ? | computing | lookup | **computing** | commissioner |
| natural : naturally = quick : ? | quickly | argiento | **quickly** | got |

Only FastText answers both. The `-ing` and `-ly` n-grams carry the relation.

## Conclusion

| | Word2Vec | FastText | GloVe |
|---|---|---|---|
| OOV words | no vector | vector from n-grams | no vector |
| Rare words | medium | best | poor |
| Morphology and analogies | poor | best | poor |
| Learns from | local context windows | local windows and character n-grams | global co-occurrence counts |

On this small corpus FastText is the best of the three for OOV words, rare words and morphology.

GloVe is the weakest here with the required settings. My NumPy version gives very similar numbers (-0.926, 0.955 and -0.934 for the three rare-word pairs, and unrelated neighbours too), so the weak result comes from the settings and the corpus size, not from the implementation.

As an extra check I trained the NumPy version for 50 epochs instead of 10 (this run is not in the output files). Common words then get meaningful neighbours, for example `man`: woman, young, girl, boy. The rare-word pairs and both analogies are still wrong. So 10 epochs on 1 million tokens is too little training for GloVe, and words seen only a few times stay a problem even with more.
