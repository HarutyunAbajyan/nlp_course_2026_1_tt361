"""A NumPy version of the glove_python / glove_python_binary API (Harutyun Abajyan, 36111).

Why: the task asks for `glove_python_binary` (or `glove_python`). Its last release (0.2.0) only has
wheels for Python 3.6-3.8, and the Windows wheel also needs MinGW runtime DLLs (libgomp, libstdc++)
that it does not include. `glove_python` (0.1.0) is source-only and does not build on current Python.
The notebook therefore does `from glove import Corpus, Glove` and only falls back to this file if that
import fails. The classes and method names here are the same, so the notebook code is the same for both.

What is the same as glove_python:
  * Corpus.fit: dictionary in order of first appearance; for every word pair at distance d <= window
    inside a sentence, X[min(i,j), max(i,j)] += 1/d (upper-triangular matrix, a word with itself is skipped).
  * Glove: one matrix of word vectors (no separate context vectors) and one bias per word, initialised
    as (rand - 0.5) / no_components; loss f(X_ij) * (w_i . w_j + b_i + b_j - log X_ij), with
    f(x) = min(1, x / max_count) ** alpha, max_count = 100, alpha = 0.75, loss clipped to +-max_loss = 10;
    AdaGrad with the squared-gradient sums initialised to 1; the co-occurrence entries are shuffled every epoch.
  * most_similar(word, number) returns the `number - 1` nearest words by cosine (glove_python's behaviour).
What is different:
  * glove_python updates one co-occurrence entry at a time (in several threads). Here the shuffled entries are
    processed in mini-batches of `batch_size` entries with vectorised NumPy code; the gradients of a word that
    appears several times in a batch are added together before the AdaGrad step.
"""
import pickle

import numpy as np
import scipy.sparse as sp


class Corpus:
    def __init__(self, dictionary=None):
        self.dictionary = {} if dictionary is None else dict(dictionary)
        self.matrix = None

    def fit(self, corpus, window=10, ignore_missing=False):
        ids, sentence_of = [], []
        for s_no, sentence in enumerate(corpus):
            for word in sentence:
                if word not in self.dictionary:
                    if ignore_missing:
                        continue
                    self.dictionary[word] = len(self.dictionary)
                ids.append(self.dictionary[word])
                sentence_of.append(s_no)
        ids = np.asarray(ids, dtype=np.int64)
        sentence_of = np.asarray(sentence_of, dtype=np.int64)

        rows, cols, vals = [], [], []
        for d in range(1, window + 1):                       # all pairs at distance d in the same sentence
            same = sentence_of[:-d] == sentence_of[d:]
            a, b = ids[:-d][same], ids[d:][same]
            keep = a != b
            a, b = a[keep], b[keep]
            rows.append(np.minimum(a, b))
            cols.append(np.maximum(a, b))
            vals.append(np.full(len(a), 1.0 / d))
        n = len(self.dictionary)
        matrix = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.matrix = matrix.tocsr().tocoo()                  # adds up duplicate (i, j) entries
        return self


class Glove:
    def __init__(self, no_components=30, learning_rate=0.05, alpha=0.75, max_count=100,
                 max_loss=10.0, random_state=None, batch_size=2048):
        self.no_components = no_components
        self.learning_rate = float(learning_rate)
        self.alpha = float(alpha)
        self.max_count = float(max_count)
        self.max_loss = float(max_loss)
        self.batch_size = batch_size
        self.random_state = np.random.RandomState(random_state)
        self.word_vectors = self.word_biases = None
        self.vectors_sum_gradients = self.biases_sum_gradients = None
        self.dictionary = self.inverse_dictionary = None
        self.epoch_losses = []

    def fit(self, matrix, epochs=5, no_threads=1, verbose=False):
        matrix = sp.coo_matrix(matrix)
        n_words = matrix.shape[0]
        rng = self.random_state
        self.word_vectors = (rng.rand(n_words, self.no_components) - 0.5) / self.no_components
        self.word_biases = np.zeros(n_words)
        self.vectors_sum_gradients = np.ones_like(self.word_vectors)
        self.biases_sum_gradients = np.ones_like(self.word_biases)

        row = matrix.row.astype(np.int64)
        col = matrix.col.astype(np.int64)
        counts = matrix.data.astype(np.float64)
        log_counts = np.log(counts)
        weights = np.minimum(1.0, counts / self.max_count) ** self.alpha
        order = np.arange(matrix.nnz)

        W, b = self.word_vectors, self.word_biases
        G, Gb = self.vectors_sum_gradients, self.biases_sum_gradients
        for epoch in range(epochs):
            rng.shuffle(order)
            total_loss = 0.0
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                i, j = row[idx], col[idx]
                prediction = np.einsum("ij,ij->i", W[i], W[j]) + b[i] + b[j]
                loss = weights[idx] * (prediction - log_counts[idx])
                total_loss += float(np.sum(0.5 * weights[idx] * (prediction - log_counts[idx]) ** 2))
                np.clip(loss, -self.max_loss, self.max_loss, out=loss)

                # gradient for w_i is loss * w_j and for w_j is loss * w_i; sum them per word
                words = np.concatenate([i, j])
                grads = np.concatenate([loss[:, None] * W[j], loss[:, None] * W[i]])
                by_word = np.argsort(words, kind="stable")
                sorted_words = words[by_word]
                starts = np.flatnonzero(np.r_[True, sorted_words[1:] != sorted_words[:-1]])
                unique = sorted_words[starts]
                grad_sum = np.add.reduceat(grads[by_word], starts, axis=0)
                bias_grad = np.add.reduceat(np.concatenate([loss, loss])[by_word], starts)

                W[unique] -= self.learning_rate * grad_sum / np.sqrt(G[unique])
                G[unique] += grad_sum ** 2
                b[unique] -= self.learning_rate * bias_grad / np.sqrt(Gb[unique])
                Gb[unique] += bias_grad ** 2
            self.epoch_losses.append(total_loss)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}: weighted squared error {total_loss:,.0f}")
        return self

    def add_dictionary(self, dictionary):
        if self.word_vectors is None:
            raise Exception("Model must be fit before adding a dictionary")
        if len(dictionary) > self.word_vectors.shape[0]:
            raise Exception("Dictionary length must be smaller or equal to the number of word vectors")
        self.dictionary = dictionary
        self.inverse_dictionary = {v: k for k, v in dictionary.items()}

    def _similarity_query(self, word_vec, number):
        dst = (self.word_vectors @ word_vec) / np.linalg.norm(self.word_vectors, axis=1) / np.linalg.norm(word_vec)
        word_ids = np.argsort(-dst)
        return [(self.inverse_dictionary[x], dst[x]) for x in word_ids[:number] if x in self.inverse_dictionary]

    def most_similar(self, word, number=5):
        if self.word_vectors is None:
            raise Exception("Model must be fit before querying")
        if self.dictionary is None:
            raise Exception("No word dictionary supplied")
        try:
            word_idx = self.dictionary[word]
        except KeyError:
            raise Exception("Word not in dictionary")
        return self._similarity_query(self.word_vectors[word_idx], number)[1:]

    def save(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(self.__dict__, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filename):
        instance = cls()
        with open(filename, "rb") as f:
            instance.__dict__ = pickle.load(f)
        return instance
