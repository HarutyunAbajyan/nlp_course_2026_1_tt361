import sys
import time
from collections import Counter
from pathlib import Path

from gensim.models import Word2Vec

from preprocessing import MIN_FREQUENCY, load_sentences, remove_rare_words

BASE_DIR = Path(__file__).parent
DEFAULT_TRAIN_DIR = BASE_DIR / "ilur-news-corpus" / "train"
MODELS_DIR = BASE_DIR / "models"
MODEL_FILE = MODELS_DIR / "word2vec_hy.model"

VECTOR_SIZE = 300
WINDOW_SIZE = 5
NEGATIVE_SAMPLES = 15
EPOCHS = 20
SEED = 42


def corpus_stats(sentences):
    counts = Counter(word for sentence in sentences for word in sentence)
    return len(sentences), sum(counts.values()), len(counts)


def train(sentences):  # skip-gram with negative sampling
    return Word2Vec(
        sentences=sentences,
        vector_size=VECTOR_SIZE,
        window=WINDOW_SIZE,
        negative=NEGATIVE_SAMPLES,
        epochs=EPOCHS,
        sg=1,  # 1 = skip-gram, 0 = CBOW
        hs=0,  # no hierarchical softmax, only negative sampling
        min_count=1,  # rare words are already removed in preprocessing
        seed=SEED,
        workers=1,  # one thread, so the same vectors come out on every run
    )


def main():
    train_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TRAIN_DIR
    if not train_dir.is_dir():
        sys.exit(f"Training data not found: {train_dir}\nExtract ilur-news-corpus.7z next to this script.")

    print("Preprocessing articles...")
    sentences = load_sentences(train_dir)
    print("Before removing rare words: %d sentences, %d tokens, %d unique words" % corpus_stats(sentences))

    sentences = remove_rare_words(sentences)
    print(f"After removing words with frequency < {MIN_FREQUENCY}: "
          "%d sentences, %d tokens, %d unique words" % corpus_stats(sentences))

    print(f"\nTraining Word2Vec (skip-gram, vector_size={VECTOR_SIZE}, window={WINDOW_SIZE}, "
          f"negative={NEGATIVE_SAMPLES}, epochs={EPOCHS})...")
    start = time.time()
    model = train(sentences)
    print(f"Training took {time.time() - start:.0f} seconds")
    print(f"Vocabulary: {len(model.wv)} words, vector size: {model.wv.vector_size}")

    MODELS_DIR.mkdir(exist_ok=True)
    model.save(str(MODEL_FILE))
    print(f"Saved model to '{MODELS_DIR.name}/{MODEL_FILE.name}'")


if __name__ == "__main__":
    main()
