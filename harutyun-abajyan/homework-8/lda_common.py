"""Shared settings and preprocessing for the three LDA scripts (Harutyun Abajyan, 36111).

train_lda.py, label_topics.py and inference.py all import from here, so a new document
is preprocessed exactly the same way as the training documents.
"""
import json
import os
import sys

from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lda_model.gensim")
DICTIONARY_PATH = os.path.join(MODEL_DIR, "dictionary.gensim")
LABELS_PATH = os.path.join(MODEL_DIR, "topic_labels.json")

N_DOCUMENTS = 1000      # first 1000 documents of the training subset
NUM_TOPICS = 10
PASSES = 15
NO_BELOW = 5            # drop words that appear in fewer than 5 documents
NO_ABOVE = 0.5          # drop words that appear in more than 50% of the documents
MIN_WORD_LENGTH = 3
RANDOM_STATE = 36111    # student ID; makes training reproducible


def use_utf8_output():
    """Windows consoles / redirected output may use cp1252; topic words can contain other letters."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def preprocess(text):
    """1. tokenize into words (letters only), 2. lowercase, 3. remove gensim stop words,
    4. keep words with 3 or more characters."""
    tokens = tokenize(text, lowercase=True)
    return [t for t in tokens if t not in STOPWORDS and len(t) >= MIN_WORD_LENGTH]


def load_model_and_dictionary():
    from gensim.corpora import Dictionary
    from gensim.models import LdaModel

    if not (os.path.exists(MODEL_PATH) and os.path.exists(DICTIONARY_PATH)):
        sys.exit("Model not found - run train_lda.py first.")
    return LdaModel.load(MODEL_PATH), Dictionary.load(DICTIONARY_PATH)


def default_label(topic_id):
    return f"Topic {topic_id}"


def load_labels(num_topics):
    """Topic names from topic_labels.json; default names if the file is missing."""
    labels = {i: default_label(i) for i in range(num_topics)}
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, encoding="utf-8") as f:
            labels.update({int(k): v for k, v in json.load(f).items()})
    return labels
