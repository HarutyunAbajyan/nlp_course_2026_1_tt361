import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from dataset import load_sentences

try:  # the package from the assignment (glove_python_binary), built only for Linux/Windows and Python <= 3.8
    from glove import Corpus, Glove
    HAS_GLOVE_PACKAGE = True
except ImportError:
    HAS_GLOVE_PACKAGE = False

MODELS_DIR = Path(__file__).parent / "models"
VECTORS_FILE = MODELS_DIR / "glove_vectors.txt"

VECTOR_SIZE = 100
WINDOW = 5
LEARNING_RATE = 0.05
EPOCHS = 10  # min_count = 1: every word of the corpus gets a vector
X_MAX = 100  # weighting function f(x) = min(1, x / X_MAX) ** ALPHA
ALPHA = 0.75
MAX_LOSS = 10.0  # the package clips the error of one pair to [-10, 10]
BATCH_SIZE = 256  # only for the NumPy version
SEED = 42


def train_with_package(sentences):  # Corpus builds the co-occurrence matrix, Glove factorizes it
    corpus = Corpus()
    corpus.fit(sentences, window=WINDOW)
    print(f"Co-occurrence matrix: {corpus.matrix.shape[0]} words, {corpus.matrix.nnz} non-zero pairs")

    glove = Glove(no_components=VECTOR_SIZE, learning_rate=LEARNING_RATE, alpha=ALPHA,
                  max_count=X_MAX, max_loss=MAX_LOSS, random_state=SEED)
    glove.fit(corpus.matrix, epochs=EPOCHS, no_threads=1, verbose=False)  # one thread = same vectors every run
    glove.add_dictionary(corpus.dictionary)
    words = sorted(corpus.dictionary, key=corpus.dictionary.get)
    return words, glove.word_vectors


def build_cooccurrence(sentences):  # X[i, j] += 1 / distance, every pair is stored once (i < j)
    word_ids = {}
    counts = defaultdict(float)
    for sentence in sentences:
        ids = [word_ids.setdefault(word, len(word_ids)) for word in sentence]
        for position, first in enumerate(ids):
            for distance, second in enumerate(ids[position + 1:position + 1 + WINDOW], start=1):
                if first != second:
                    counts[(first, second) if first < second else (second, first)] += 1.0 / distance
    words = sorted(word_ids, key=word_ids.get)
    rows = np.array([pair[0] for pair in counts], dtype=np.int64)
    cols = np.array([pair[1] for pair in counts], dtype=np.int64)
    return words, rows, cols, np.array(list(counts.values()))


def adagrad_step(parameters, squared_gradients, ids, gradients):  # one step per word that is in the batch
    unique_ids, positions = np.unique(ids, return_inverse=True)
    summed = np.zeros((len(unique_ids),) + gradients.shape[1:])
    np.add.at(summed, positions, gradients)  # a word can be in many pairs of the batch
    squared_gradients[unique_ids] += summed ** 2
    parameters[unique_ids] -= LEARNING_RATE * summed / np.sqrt(squared_gradients[unique_ids])


def train_with_numpy(sentences):  # the same model as the package, in mini-batches instead of pair by pair
    words, rows, cols, counts = build_cooccurrence(sentences)
    print(f"Co-occurrence matrix: {len(words)} words, {len(counts)} non-zero pairs")

    rng = np.random.default_rng(SEED)
    vectors = (rng.random((len(words), VECTOR_SIZE)) - 0.5) / VECTOR_SIZE
    biases = np.zeros(len(words))
    vector_gradients = np.ones_like(vectors)  # AdaGrad: running sum of squared gradients
    bias_gradients = np.ones_like(biases)
    weights = np.minimum(1.0, counts / X_MAX) ** ALPHA  # f(X_ij)
    log_counts = np.log(counts)

    for epoch in range(1, EPOCHS + 1):
        order = rng.permutation(len(counts))
        total_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            i, j = rows[batch], cols[batch]
            vectors_i, vectors_j = vectors[i], vectors[j]
            # J = sum f(X_ij) * (w_i . w_j + b_i + b_j - log X_ij) ** 2
            error = (vectors_i * vectors_j).sum(axis=1) + biases[i] + biases[j] - log_counts[batch]
            total_loss += float((weights[batch] * error ** 2).sum())
            loss = np.clip(weights[batch] * error, -MAX_LOSS, MAX_LOSS)

            ids = np.concatenate([i, j])
            adagrad_step(vectors, vector_gradients, ids,
                         np.concatenate([loss[:, None] * vectors_j, loss[:, None] * vectors_i]))
            adagrad_step(biases, bias_gradients, ids, np.concatenate([loss, loss]))
        print(f"Epoch {epoch:>2}: mean weighted error {total_loss / len(counts):.4f}")
    return words, vectors


def save_vectors(words, vectors, path):  # word2vec text format: 'count size', then one word per line
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(words)} {vectors.shape[1]}\n")
        for word, vector in zip(words, vectors):
            f.write(word + " " + " ".join(f"{value:.6f}" for value in vector) + "\n")


def main():
    sentences = load_sentences()
    print(f"Training sentences: {len(sentences)}, tokens: {sum(len(sentence) for sentence in sentences)}")
    print(f"GloVe: vector_size={VECTOR_SIZE}, window={WINDOW}, learning_rate={LEARNING_RATE}, "
          f"epochs={EPOCHS}, min_count=1")

    start = time.time()
    if HAS_GLOVE_PACKAGE:
        print("Backend: glove_python_binary package")
        words, vectors = train_with_package(sentences)
    else:
        print("Backend: NumPy implementation (glove_python_binary is not installed)")
        words, vectors = train_with_numpy(sentences)
    print(f"Training took {time.time() - start:.0f} seconds")

    MODELS_DIR.mkdir(exist_ok=True)
    save_vectors(words, vectors, VECTORS_FILE)
    print(f"Saved {len(words)} vectors of size {vectors.shape[1]} to '{MODELS_DIR.name}/{VECTORS_FILE.name}'")


if __name__ == "__main__":
    main()
