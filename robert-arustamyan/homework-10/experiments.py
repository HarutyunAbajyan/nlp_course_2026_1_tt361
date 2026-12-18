import sys
from itertools import combinations
from pathlib import Path

from gensim.models import FastText, KeyedVectors, Word2Vec

from dataset import OOV_WORDS, load_sentences

GLOVE_FILE = Path(__file__).parent / "models" / "glove_vectors.txt"

PARAMETERS = dict(vector_size=100, window=5, epochs=10, min_count=1, sg=1, seed=42, workers=1)

RARE_PAIRS = [("unteachable", "teacher"), ("recomputation", "computation"), ("unnaturalness", "natural")]
FAMILIES = {
    "teach": ["teach", "teacher", "teaching", "teaches"],
    "compute": ["compute", "computer", "computation", "computed", "computational"],
}
SIMILAR_TO = ["teaching", "computation"]
ANALOGIES = [("teacher", "teaching", "computer"), ("natural", "naturally", "quick")]  # a : b = c : ?
TOP_N = 5


def build_models(sentences):  # Word2Vec and FastText are trained here, GloVe is loaded from train_glove.py
    print("Training Word2Vec...")
    word2vec = Word2Vec(sentences, **PARAMETERS).wv
    print("Training FastText (character n-grams of length 3-6)...")
    fasttext = FastText(sentences, min_n=3, max_n=6, **PARAMETERS).wv
    print("Loading GloVe vectors...\n")
    glove = KeyedVectors.load_word2vec_format(str(GLOVE_FILE))
    return {"Word2Vec": word2vec, "FastText": fasttext, "GloVe": glove}


def in_vocabulary(vectors, word):  # 'word in vectors' is always True for FastText, so look at the word list
    return word in vectors.key_to_index


def print_row(cells, widths):
    print("".join(f"{cell:<{width}}" for cell, width in zip(cells, widths)).rstrip())



def experiment_1(models, word_counts):
    print("=== Experiment 1: OOV (out-of-vocabulary) behavior ===")
    widths = [16, 10, 20, 20, 20]
    print_row(["word", "count"] + list(models), widths)  # count = times in the training data
    for word in OOV_WORDS:
        cells = [word, word_counts.get(word, 0)]
        for vectors in models.values():
            if in_vocabulary(vectors, word):
                cells.append("in vocabulary")
            else:
                try:
                    vectors[word]
                    cells.append("vector from n-grams")
                except KeyError:
                    cells.append("no vector")
        print_row(cells, widths)
    print("\nNearest words to the FastText vectors of the OOV words:")
    for word in OOV_WORDS:
        neighbours = ", ".join(f"{other} ({score:.2f})" for other, score in models["FastText"].most_similar(word, topn=TOP_N))
        print(f"  {word}: {neighbours}")
    print()


def experiment_2(models, word_counts):
    print("=== Experiment 2: rare words ===")
    widths = [30, 10, 10, 10]
    print_row(["pair"] + list(models), widths)
    for rare, common in RARE_PAIRS:
        scores = [f"{vectors.similarity(rare, common):.3f}" for vectors in models.values()]
        print_row([f"{rare}, {common}"] + scores, widths)
    print("\nTimes in training data: "
          + ", ".join(f"{word} {word_counts[word]}" for pair in RARE_PAIRS for word in pair))
    print()


def experiment_3(models):
    print("=== Experiment 3: morphological relationships ===")
    for word in SIMILAR_TO:
        print(f"Top {TOP_N} words most similar to '{word}':")
        for name, vectors in models.items():
            neighbours = ", ".join(f"{other} ({score:.2f})" for other, score in vectors.most_similar(word, topn=TOP_N))
            print(f"  {name:<9} {neighbours}")
    print("\nMean similarity between the words of one family:")
    widths = [30, 10, 10, 10]
    print_row(["family"] + list(models), widths)
    for family, words in FAMILIES.items():
        cells = [family]
        for vectors in models.values():
            scores = [vectors.similarity(first, second) for first, second in combinations(words, 2)]
            cells.append(f"{sum(scores) / len(scores):.3f}")
        print_row(cells, widths)
    print()


def experiment_4(models):
    print("=== Experiment 4: morphological analogies ===")
    for a, b, c in ANALOGIES:  # vector arithmetic: b - a + c
        print(f"{a} : {b} = {c} : ?")
        for name, vectors in models.items():
            answers = vectors.most_similar(positive=[b, c], negative=[a], topn=3)
            print(f"  {name:<9} " + ", ".join(f"{word} ({score:.2f})" for word, score in answers))
    print()


def main():
    if not GLOVE_FILE.is_file():
        sys.exit("GloVe vectors not found, run train_glove.py first.")
    sentences = load_sentences()
    word_counts = {}
    for sentence in sentences:
        for word in sentence:
            word_counts[word] = word_counts.get(word, 0) + 1

    models = build_models(sentences)
    for name, vectors in models.items():
        print(f"{name}: {len(vectors.key_to_index)} words, vector size {vectors.vector_size}")
    print()

    experiment_1(models, word_counts)
    experiment_2(models, word_counts)
    experiment_3(models)
    experiment_4(models)


if __name__ == "__main__":
    main()
