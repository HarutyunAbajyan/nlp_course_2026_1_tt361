"""Train Word2Vec, FastText and GloVe on the Brown corpus and compare them."""

import argparse
from pathlib import Path

import nltk
import numpy as np
from gensim.models import FastText, KeyedVectors, Word2Vec
from numba import njit


HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
SIZE, WINDOW, EPOCHS, MIN_COUNT, RATE, SEED = 100, 5, 10, 1, 0.05, 42

# Groups 1-6 are added to Brown so that every model sees the word families
# and the three rare words. The five OOV test words never appear here.
GROUPS = {
    "Group 1 - teach": [
        "Every teacher must teach with patience.",
        "Teaching young children is hard work.",
        "She teaches music to the teacher next door.",
        "He enjoyed teaching more than any other job.",
    ],
    "Group 2 - compute": [
        "The computer can compute the total in seconds.",
        "This computation was computed again by hand.",
        "Computational models need a fast computer.",
        "They compute each value before the next computation.",
    ],
    "Group 3 - natural": [
        "The natural light made the room warm.",
        "She spoke naturally and the answer came naturally.",
        "It is natural to feel tired after a long walk.",
    ],
    "Group 4 - unteachable": [
        "The old teacher said the boy was unteachable.",
        "Some skills seem unteachable until someone finds a way to teach them.",
    ],
    "Group 5 - recomputation": [
        "The recomputation of the budget gave a different computation.",
        "A full recomputation took the computer all night.",
    ],
    "Group 6 - unnaturalness": [
        "The unnaturalness of his smile was hard to miss.",
        "Critics noticed the unnaturalness of the natural scenes in the film.",
    ],
}

OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]
RARE_PAIRS = [("unteachable", "teacher"), ("recomputation", "computation"),
              ("unnaturalness", "natural")]
FAMILY_QUERIES = ["teaching", "computation"]
ANALOGIES = [("teacher", "teaching", "computer", "computing"),
             ("natural", "naturally", "quick", "quickly")]


def tokenize(words):
    return [word.lower() for word in words if word.isalpha()]


def load_sentences():
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    sentences = [tokenize(sentence) for sentence in brown.sents()]
    for group in GROUPS.values():
        sentences += [tokenize(text.replace(".", "").split()) for text in group]
    return [sentence for sentence in sentences if sentence]


def cooccurrences(sentences, index):
    """Count word pairs up to WINDOW apart. A pair d words apart adds 1/d."""
    ids = np.array([index[word] for sentence in sentences for word in sentence], dtype=np.int64)
    owner = np.repeat(np.arange(len(sentences)), [len(sentence) for sentence in sentences])
    keys, weights = [], []
    for distance in range(1, WINDOW + 1):
        same = owner[:-distance] == owner[distance:]
        left, right = ids[:-distance][same], ids[distance:][same]
        # Count both directions so the matrix is symmetric.
        keys += [left * len(index) + right, right * len(index) + left]
        weights += [np.full(2 * len(left), 1.0 / distance)]
    keys, position = np.unique(np.concatenate(keys), return_inverse=True)
    counts = np.bincount(position, weights=np.concatenate(weights))
    return keys // len(index), keys % len(index), counts


@njit(cache=True)
def glove_epoch(order, rows, cols, log_counts, weights, W, C, bw, bc, gW, gC, gbw, gbc, rate):
    total = 0.0
    for k in order:
        i, j = rows[k], cols[k]
        diff = bw[i] + bc[j] - log_counts[k]
        for d in range(W.shape[1]):
            diff += W[i, d] * C[j, d]
        total += 0.5 * weights[k] * diff * diff
        # Clip large errors as glove_python does.
        step = weights[k] * min(max(diff, -10.0), 10.0)
        for d in range(W.shape[1]):
            grad_w, grad_c = step * C[j, d], step * W[i, d]
            W[i, d] -= rate * grad_w / np.sqrt(gW[i, d])
            C[j, d] -= rate * grad_c / np.sqrt(gC[j, d])
            gW[i, d] += grad_w * grad_w
            gC[j, d] += grad_c * grad_c
        bw[i] -= rate * step / np.sqrt(gbw[i])
        bc[j] -= rate * step / np.sqrt(gbc[j])
        gbw[i] += step * step
        gbc[j] += step * step
    return total


def train_glove(sentences, epochs):
    try:
        from glove import Corpus, Glove
    except ImportError:
        Glove = None
    if Glove is not None:
        corpus = Corpus()
        corpus.fit(sentences, window=WINDOW)
        model = Glove(no_components=SIZE, learning_rate=RATE, random_state=SEED)
        model.fit(corpus.matrix, epochs=epochs, no_threads=4)
        model.add_dictionary(corpus.dictionary)
        words = sorted(corpus.dictionary, key=corpus.dictionary.get)
        vectors = model.word_vectors
        print("GloVe library: glove_python")
    else:
        # The package has no wheel for this Python, so the same AdaGrad
        # updates (x_max 100, alpha 0.75) are written out here.
        print("GloVe library: not installed, using the NumPy version below")
        words = sorted({word for sentence in sentences for word in sentence})
        index = {word: i for i, word in enumerate(words)}
        rows, cols, counts = cooccurrences(sentences, index)
        print(f"GloVe co-occurrence pairs: {len(counts):,}")
        log_counts = np.log(counts)
        weights = np.minimum(1.0, (counts / 100.0) ** 0.75)
        rng = np.random.default_rng(SEED)
        W = (rng.random((len(words), SIZE)) - 0.5) / SIZE
        C = (rng.random((len(words), SIZE)) - 0.5) / SIZE
        bw, bc = np.zeros(len(words)), np.zeros(len(words))
        gW, gC = np.ones_like(W), np.ones_like(C)
        gbw, gbc = np.ones(len(words)), np.ones(len(words))
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(counts))
            loss = glove_epoch(order, rows, cols, log_counts, weights,
                               W, C, bw, bc, gW, gC, gbw, gbc, RATE)
            print(f"  epoch {epoch:2d}: mean weighted loss {loss / len(counts):.4f}", flush=True)
        # The paper uses the sum of the word and context vectors.
        vectors = W + C

    glove = KeyedVectors(SIZE)
    glove.add_vectors(words, vectors.astype(np.float32))
    return glove


def train(workers, glove_epochs):
    sentences = load_sentences()
    print(f"Training sentences: {len(sentences):,} "
          f"(Brown + {sum(map(len, GROUPS.values()))} added sentences)")
    print(f"Word tokens: {sum(map(len, sentences)):,}")
    print(f"Distinct words: {len({w for s in sentences for w in s}):,}\n", flush=True)

    settings = dict(vector_size=SIZE, window=WINDOW, min_count=MIN_COUNT, epochs=EPOCHS,
                    sg=1, seed=SEED, workers=workers)
    MODELS.mkdir(exist_ok=True)
    word2vec = Word2Vec(sentences, **settings)
    word2vec.save(str(MODELS / "word2vec.model"))
    print("Word2Vec trained", flush=True)
    fasttext = FastText(sentences, min_n=3, max_n=6, **settings)
    fasttext.save(str(MODELS / "fasttext.model"))
    print("FastText trained", flush=True)
    glove = train_glove(sentences, glove_epochs)
    glove.save(str(MODELS / "glove.kv"))
    print("GloVe trained\n")
    return {"Word2Vec": word2vec.wv, "FastText": fasttext.wv, "GloVe": glove}


def load():
    return {"Word2Vec": Word2Vec.load(str(MODELS / "word2vec.model")).wv,
            "FastText": FastText.load(str(MODELS / "fasttext.model")).wv,
            "GloVe": KeyedVectors.load(str(MODELS / "glove.kv"))}


def known(vectors, word):
    # FastText answers "in" for any word, so check its word list instead.
    return word in vectors.key_to_index


def neighbors(items):
    return ", ".join(f"{word} ({score:.3f})" for word, score in items)


def evaluate(models):
    fasttext = models["FastText"]
    print("Experiment 1 - OOV words")
    for word in OOV_WORDS:
        print(f"  {word}")
        for name, vectors in models.items():
            if known(vectors, word):
                print(f"    {name:<9} in the vocabulary (seen in training)")
            elif name == "FastText":
                print(f"    {name:<9} vector built from character n-grams, nearest: "
                      + neighbors(vectors.most_similar(word, topn=3)))
            else:
                print(f"    {name:<9} no vector")

    print("\nExperiment 2 - rare words (cosine similarity)")
    print(f"  {'pair':<30}" + "".join(f"{name:>10}" for name in models))
    for rare, common in RARE_PAIRS:
        count = fasttext.get_vecattr(rare, "count") if known(fasttext, rare) else 0
        label = f"{rare} ({count}x) - {common}"
        print(f"  {label:<30}" + "".join(
            f"{vectors.similarity(rare, common):>10.3f}" for vectors in models.values()))

    print("\nExperiment 3 - five most similar words")
    for word in FAMILY_QUERIES:
        print(f"  {word}")
        for name, vectors in models.items():
            print(f"    {name:<9} " + neighbors(vectors.most_similar(word, topn=5)))

    print("\nExperiment 4 - analogies (b - a + c, top 3)")
    for a, b, c, expected in ANALOGIES:
        print(f"  {a} : {b} = {c} : ?   (expected {expected})")
        for name, vectors in models.items():
            answer = vectors.most_similar(positive=[b, c], negative=[a], topn=3)
            mark = "yes" if answer[0][0] == expected else "no"
            print(f"    {name:<9} {neighbors(answer)}   first is {expected}: {mark}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true",
                        help="Run the experiments on the saved models without training")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--glove-epochs", type=int, default=EPOCHS,
                        help="GloVe passes (the task asks for 10)")
    args = parser.parse_args()
    if args.evaluate:
        if not (MODELS / "glove.kv").exists():
            parser.error("Train first: python3 Homework_10.py")
        models = load()
    else:
        if args.workers < 1 or args.glove_epochs < 1:
            parser.error("--workers and --glove-epochs must be positive")
        models = train(args.workers, args.glove_epochs)
    evaluate(models)


if __name__ == "__main__":
    main()
