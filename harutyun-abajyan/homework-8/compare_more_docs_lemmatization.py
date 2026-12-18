"""Optional experiment (teacher's review): why did the exoplanet sample get "Religion"?
Does training on more documents, or simple lemmatization, fix it?  - Harutyun Abajyan, 36111

Run:  python compare_more_docs_lemmatization.py > outputs/5_more_docs_lemmatization.txt

Models are trained with the task's LDA settings (10 topics, 15 passes, alpha/eta 'auto',
filter_extremes(no_below=5, no_above=0.5), random_state=36111). Only these things change:
  A  first 1,000 documents, no lemmatization      (= the submitted model)
  B  first 1,000 documents, + lemmatization
  C  all 11,314 training documents, no lemmatization
  D  all 11,314 training documents, + lemmatization
  E  as D, but 20 topics instead of 10 (one per newsgroup) - not in the hint, tests whether the
     10-topic limit (space merged with other subjects) is the remaining problem
Lemmatization = NLTK WordNetLemmatizer, first as a noun (planets -> planet), then as a verb
(orbiting -> orbit). The saved model in models/ is not touched.
"""
import time

import nltk
from gensim.corpora import Dictionary
from gensim.models import LdaModel
from gensim.parsing.preprocessing import STOPWORDS
from gensim.utils import tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.datasets import fetch_20newsgroups

from inference import SAMPLE_DOCUMENTS
from lda_common import (MIN_WORD_LENGTH, N_DOCUMENTS, NO_ABOVE, NO_BELOW, NUM_TOPICS, PASSES,
                        RANDOM_STATE, preprocess, use_utf8_output)

nltk.download("wordnet", quiet=True)
LEMMATIZER = WordNetLemmatizer()
SAMPLE_NAMES = ["graphics card", "exoplanet", "basketball", "Congress/healthcare", "Italian cooking"]
SPACE_WORDS = {"space", "nasa", "orbit", "earth", "launch", "shuttle", "mission", "moon", "planet",
               "satellite", "spacecraft", "solar", "star", "lunar", "mars", "astronomy", "telescope"}


def preprocess_lemmatized(text):
    """Same steps as lda_common.preprocess, plus lemmatization before the stop-word / length filter."""
    tokens = (LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(t, "n"), "v") for t in tokenize(text, lowercase=True))
    return [t for t in tokens if t not in STOPWORDS and len(t) >= MIN_WORD_LENGTH]


def space_words(lda, topic_id):
    return [w for w, _ in lda.show_topic(topic_id, topn=20) if w in SPACE_WORDS]


def n_space_words(lda, topic_id):
    return len(space_words(lda, topic_id))


def run(name, documents, prep, num_topics=NUM_TOPICS):
    start = time.time()
    texts = [prep(d) for d in documents]
    dictionary = Dictionary(texts)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)
    corpus = [dictionary.doc2bow(t) for t in texts]
    lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=num_topics, passes=PASSES,
                   alpha="auto", eta="auto", random_state=RANDOM_STATE)

    print("\n" + "=" * 78)
    print(f"{name}: {len(documents):,} documents, dictionary {len(dictionary):,} words, "
          f"trained in {time.time() - start:.0f} s")
    print("=" * 78)
    space_topic = max(range(num_topics), key=lambda t: n_space_words(lda, t))
    for t in range(num_topics):
        mark = "   <- space topic" if t == space_topic else ""
        print(f"  Topic {t}: " + ", ".join(w for w, _ in lda.show_topic(t, topn=10)) + mark)

    print("  Samples (top topic, its probability, its top 8 words):")
    results = {}
    for i, doc in enumerate(SAMPLE_DOCUMENTS):
        tokens = prep(doc)
        known = [w for w in tokens if w in dictionary.token2id]
        dist = sorted(lda.get_document_topics(dictionary.doc2bow(tokens), minimum_probability=0.0),
                      key=lambda tp: tp[1], reverse=True)
        top, prob = dist[0]
        ranks = [t for t, _ in dist]
        results[i] = dict(top=top, prob=prob, space_topic=space_topic,
                          space_rank=ranks.index(space_topic) + 1, space_prob=dict(dist)[space_topic],
                          space_words=space_words(lda, space_topic))
        print(f"   {i + 1} {SAMPLE_NAMES[i]:<20} topic {top} p={prob:.3f} | "
              f"{', '.join(w for w, _ in lda.show_topic(top, topn=8))}")
        print(f"     known words ({len(known)}): {', '.join(known)}")
    return results


def main():
    use_utf8_output()
    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    few, all_docs = data.data[:N_DOCUMENTS], data.data
    variants = [("A  1,000 docs, no lemmatization", few, preprocess),
                ("B  1,000 docs, + lemmatization", few, preprocess_lemmatized),
                ("C  11,314 docs, no lemmatization", all_docs, preprocess),
                ("D  11,314 docs, + lemmatization", all_docs, preprocess_lemmatized),
                ("E  11,314 docs, + lemmatization, 20 topics", all_docs, preprocess_lemmatized, 20)]
    summary = [(v[0], run(*v)) for v in variants]

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("Space topic = the topic with the most space words in its top 20 words.")
    print("Sample 2 (exoplanet): its top topic, and the rank / probability of the space topic for it.")
    print("=" * 78)
    for name, results in summary:
        r = results[1]
        verdict = "SPACE (correct)" if r["top"] == r["space_topic"] else "not space"
        print(f"  {name:<44} top topic {r['top']} p={r['prob']:.3f} -> {verdict:<15} | space topic {r['space_topic']}: "
              f"rank {r['space_rank']}, p={r['space_prob']:.3f}  ({', '.join(r['space_words'])})")


if __name__ == "__main__":
    main()
