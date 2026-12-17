"""Extra check (not part of the task) - Harutyun Abajyan, 36111.

Is glove_numpy.py a fair replacement for glove_python_binary?
glove_python trains with a loop that updates the model after every single co-occurrence entry
(glove_cython.fit_vectors). glove_numpy.py does the same computation in mini-batches. This script trains both
on the Brown corpus with the notebook's settings (100 dims, window 5, learning rate 0.05, 10 epochs, seed 36111):
  A. glove_numpy.Glove                - the version the notebook uses
  B. an exact copy of glove_python's per-entry loop, written in plain Python/NumPy (one thread, slow: ~10 min)
and compares them on WordSim-353 and on their nearest neighbours.

Run:  python extra_check_glove_numpy.py      (output saved in extra_check_glove_numpy_output.txt)
"""
import re

import numpy as np
from gensim.test.utils import datapath
from nltk.corpus import brown
from scipy.stats import spearmanr

from glove_numpy import Corpus, Glove

SEED, DIM, WINDOW, LR, EPOCHS = 36111, 100, 5, 0.05, 10


def exact_glove_python_loop(matrix, seed):
    """Same as glove_python: init, shuffling, per-entry AdaGrad step, loss clipping (one thread)."""
    rng = np.random.RandomState(seed)
    n = matrix.shape[0]
    W = (rng.rand(n, DIM) - 0.5) / DIM
    b, G, Gb = np.zeros(n), np.ones((n, DIM)), np.ones(n)
    row, col, cnt = matrix.row, matrix.col, matrix.data
    order = np.arange(matrix.nnz)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for k in order:
            i, j, x = row[k], col[k], cnt[k]
            loss = min(1.0, x / 100.0) ** 0.75 * (W[i] @ W[j] + b[i] + b[j] - np.log(x))
            loss = max(-10.0, min(10.0, loss))
            g = loss * W[j]
            W[i] -= LR * g / np.sqrt(G[i]); G[i] += g * g
            g = loss * W[i]                     # glove_cython uses the already updated w_i here
            W[j] -= LR * g / np.sqrt(G[j]); G[j] += g * g
            b[i] -= LR * loss / np.sqrt(Gb[i]); Gb[i] += loss * loss
            b[j] -= LR * loss / np.sqrt(Gb[j]); Gb[j] += loss * loss
        print(f"  exact loop: epoch {epoch + 1}/{EPOCHS} done", flush=True)
    return W


def wordsim(W, dictionary):
    gold, pred = [], []
    with open(datapath("wordsim353.tsv"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            a, b, score = line.lower().split("\t")[:3]
            if a in dictionary and b in dictionary:
                va, vb = W[dictionary[a]], W[dictionary[b]]
                gold.append(float(score))
                pred.append(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb))
    return spearmanr(gold, pred).correlation, len(gold), np.array(pred)


def neighbours(W, idx, k=10):
    normed = W / np.linalg.norm(W, axis=1, keepdims=True)
    sims = normed @ normed[idx]
    sims[idx] = -np.inf
    return set(np.argpartition(-sims, k)[:k])


def main():
    sentences = [[p for t in s for p in re.findall("[a-z]+", t.lower())] for s in brown.sents()]
    sentences = [s for s in sentences if s]
    corpus = Corpus().fit(sentences, window=WINDOW)
    d = corpus.dictionary
    inv = {v: k for k, v in d.items()}
    print(f"Brown: {len(sentences):,} sentences, vocabulary {len(d):,}, co-occurrence entries {corpus.matrix.nnz:,}")

    print("A. glove_numpy (mini-batches) ...", flush=True)
    model = Glove(no_components=DIM, learning_rate=LR, random_state=SEED).fit(corpus.matrix, epochs=EPOCHS)
    W_a = model.word_vectors
    print("B. exact glove_python loop ...", flush=True)
    W_b = exact_glove_python_loop(corpus.matrix, SEED)

    rho_a, n_pairs, pred_a = wordsim(W_a, d)
    rho_b, _, pred_b = wordsim(W_b, d)
    print(f"\nWordSim-353 Spearman on {n_pairs} pairs:  A (glove_numpy) {rho_a:.4f}   B (exact loop) {rho_b:.4f}")
    print(f"agreement of A and B on the same pairs (Spearman of their cosine similarities): "
          f"{spearmanr(pred_a, pred_b).correlation:.4f}")

    freq = {}
    for s in sentences:
        for w in s:
            freq[w] = freq.get(w, 0) + 1
    probe = sorted(freq, key=freq.get, reverse=True)[100:300]       # 200 frequent (non-top-100) words
    overlap = np.mean([len(neighbours(W_a, d[w]) & neighbours(W_b, d[w])) / 10 for w in probe])
    print(f"average overlap of the 10 nearest neighbours (A vs B) for 200 frequent words: {overlap:.3f}")

    for w in ["teacher", "computer", "natural", "money", "city", "quickly"]:
        for name, W in (("A", W_a), ("B", W_b)):
            normed = W / np.linalg.norm(W, axis=1, keepdims=True)
            sims = normed @ normed[d[w]]
            top = [inv[i] for i in np.argsort(-sims)[1:6]]
            print(f"  {name} {w:9} -> {', '.join(top)}")


if __name__ == "__main__":
    main()
