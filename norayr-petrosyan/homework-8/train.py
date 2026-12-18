"""Run python3 train.py, then python3 label_topics.py and python3 inference.py."""

from pathlib import Path
from urllib.error import URLError

from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import tokenize
from sklearn.datasets import fetch_20newsgroups


HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
LABELS = HERE / "topic_labels.json"


def preprocess(text):
    # Tokenizing splits hyphenated words without joining the two halves.
    words = tokenize(text.replace("_", " "), lowercase=True)
    return [word for word in words if len(word) >= 3 and word not in STOPWORDS]


def training_documents():
    def fetch():
        news = fetch_20newsgroups(
            subset="train", remove=("headers", "footers", "quotes"), random_state=42
        )
        return news.data[:1000]

    try:
        return fetch()
    except URLError:
        # If Figshare is unavailable, use the author's mirror with the same checksum.
        from sklearn.datasets import _twenty_newsgroups

        archive = _twenty_newsgroups.ARCHIVE
        mirror = "https://people.csail.mit.edu/jrennie/20Newsgroups/20news-bydate.tar.gz"
        _twenty_newsgroups.ARCHIVE = archive._replace(url=mirror)
        try:
            return fetch()
        finally:
            _twenty_newsgroups.ARCHIVE = archive


def load_model():
    try:
        dictionary = Dictionary.load(str(MODELS / "dictionary.dict"))
        model = LdaModel.load(str(MODELS / "lda.model"))
    except FileNotFoundError:
        raise SystemExit("Run python3 train.py first.")
    return model, dictionary


def main():
    documents = [preprocess(text) for text in training_documents()]
    dictionary = Dictionary(documents)
    dictionary.filter_extremes(no_below=5, no_above=0.5, keep_n=None)
    corpus = [dictionary.doc2bow(words) for words in documents]

    model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=10,
        passes=15,
        alpha="auto",
        eta="auto",
        random_state=42,
        iterations=100,
        dtype=float,
    )
    MODELS.mkdir(exist_ok=True)
    dictionary.save(str(MODELS / "dictionary.dict"))
    model.save(str(MODELS / "lda.model"))

    print(f"Training documents: {len(corpus)}")
    print(f"Vocabulary size: {len(dictionary)}")
    print(f"Documents with no words left after filtering: {sum(not doc for doc in corpus)}")
    print("\nTop 15 words per topic")
    for topic in range(model.num_topics):
        words = [word for word, _ in model.show_topic(topic, topn=15)]
        print(f"Topic {topic}: {', '.join(words)}")


if __name__ == "__main__":
    main()
