"""Part 1: Training script - LDA topic model on 20 Newsgroups (Harutyun Abajyan, 36111).

Run:  python train_lda.py
Output: models/lda_model.gensim (+ its .state/.id2word/.expElogbeta.npy files), models/dictionary.gensim
"""
import os
import time

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel, LdaModel
from sklearn.datasets import fetch_20newsgroups

from lda_common import (DICTIONARY_PATH, MODEL_DIR, MODEL_PATH, N_DOCUMENTS, NO_ABOVE, NO_BELOW,
                        NUM_TOPICS, PASSES, RANDOM_STATE, preprocess, use_utf8_output)


def load_documents():
    data = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
    return data.data[:N_DOCUMENTS], [data.target_names[t] for t in data.target[:N_DOCUMENTS]]


def main():
    use_utf8_output()
    print("=" * 70)
    print("PART 1: TRAINING THE LDA MODEL")
    print("=" * 70)

    documents, groups = load_documents()
    print(f"Loaded the first {len(documents)} documents of the 20 Newsgroups training subset "
          f"(headers, footers and quotes removed), from {len(set(groups))} newsgroups.")

    # Preprocessing: tokenize, lowercase, remove stopwords, keep words with >= 3 characters
    texts = [preprocess(doc) for doc in documents]
    print(f"Tokens after preprocessing: {sum(map(len, texts))} "
          f"(empty documents: {sum(1 for t in texts if not t)})")

    # Dictionary + removal of very rare and very common words
    dictionary = Dictionary(texts)
    size_before = len(dictionary)
    dictionary.filter_extremes(no_below=NO_BELOW, no_above=NO_ABOVE, keep_n=None)
    print(f"Dictionary: {size_before} words -> {len(dictionary)} words after removing words in fewer "
          f"than {NO_BELOW} documents or in more than {NO_ABOVE:.0%} of documents")

    # Bag-of-Words corpus
    corpus = [dictionary.doc2bow(t) for t in texts]
    print(f"Bag-of-Words corpus: {len(corpus)} documents, {sum(len(d) for d in corpus)} non-zero entries, "
          f"{sum(1 for d in corpus if not d)} documents with no remaining words")
    print("Example BoW (first document, first 10 entries):",
          [(dictionary[i], n) for i, n in corpus[0][:10]])

    # LDA model: 10 topics, 15 passes, alpha and eta learned automatically
    print(f"\nTraining LDA: num_topics={NUM_TOPICS}, passes={PASSES}, alpha='auto', eta='auto', "
          f"random_state={RANDOM_STATE} ...")
    start = time.time()
    lda = LdaModel(corpus=corpus, id2word=dictionary, num_topics=NUM_TOPICS, passes=PASSES,
                   alpha="auto", eta="auto", random_state=RANDOM_STATE)
    print(f"Training finished in {time.time() - start:.1f} s")

    # Save the model and the dictionary
    os.makedirs(MODEL_DIR, exist_ok=True)
    lda.save(MODEL_PATH)
    dictionary.save(DICTIONARY_PATH)
    print(f"Saved model to      {os.path.relpath(MODEL_PATH)}")
    print(f"Saved dictionary to {os.path.relpath(DICTIONARY_PATH)}")

    # Discovered topics with their top 15 words
    print("\n" + "=" * 70)
    print("DISCOVERED TOPICS (top 15 words)")
    print("=" * 70)
    for topic_id in range(NUM_TOPICS):
        words = lda.show_topic(topic_id, topn=15)
        print(f"\nTopic {topic_id}:")
        print("  " + ", ".join(f"{w} ({p:.3f})" for w, p in words))

    # Extra information (not required): learned alpha and topic coherence
    print("\n" + "=" * 70)
    print("EXTRA: learned alpha and topic coherence")
    print("=" * 70)
    print("learned alpha (prior weight of each topic):", [round(float(a), 3) for a in lda.alpha])
    coherence = CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence="c_v", processes=1)
    per_topic = coherence.get_coherence_per_topic()
    print(f"c_v coherence (higher = more interpretable): mean {coherence.get_coherence():.4f}")
    print("  per topic:", [round(float(c), 3) for c in per_topic])


if __name__ == "__main__":
    main()
