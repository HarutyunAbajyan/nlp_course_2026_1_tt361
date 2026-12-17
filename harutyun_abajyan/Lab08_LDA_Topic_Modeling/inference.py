"""Part 3: Inference script - classify new documents with the trained LDA model (Harutyun Abajyan, 36111).

Run:  python inference.py                  -> topic summary + the 5 sample documents
      python inference.py --text "..."     -> also classify your own text
      python inference.py --interactive    -> also type texts to classify (empty line = quit)
"""
import argparse

from lda_common import load_labels, load_model_and_dictionary, preprocess, use_utf8_output

SAMPLE_DOCUMENTS = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle 4K resolution easily "
    "with ray tracing enabled. Gamers will love the improved frame rates.",
    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. The research team "
    "published their findings in Nature journal. This discovery could provide insights into planetary formation.",
    "The basketball team won the championship after an incredible final game. The players celebrated with fans "
    "in the stadium. It was the team's first title in twenty years.",
    "Congress passed a new bill regarding healthcare reform. The president is expected to sign the legislation "
    "next week. The policy will affect millions of citizens across the country.",
    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my favorite dishes to make. "
    "Fresh ingredients make all the difference in authentic recipes.",
]


def classify(text, lda, dictionary, top_n=3):
    """Preprocess like the training data -> Bag-of-Words -> topic distribution -> top 3 topics.
    Returns (list of (topic_id, probability), tokens that are in the model's dictionary)."""
    tokens = preprocess(text)
    bow = dictionary.doc2bow(tokens)
    known = [t for t in tokens if t in dictionary.token2id]
    distribution = lda.get_document_topics(bow, minimum_probability=0.0)
    top = sorted(distribution, key=lambda tp: tp[1], reverse=True)[:top_n]
    return [(int(t), float(p)) for t, p in top], known


def show_topic_summary(lda, labels):
    print("=" * 70)
    print("LOADED TOPICS")
    print("=" * 70)
    for topic_id in range(lda.num_topics):
        words = ", ".join(w for w, _ in lda.show_topic(topic_id, topn=8))
        print(f"  Topic {topic_id}: {labels[topic_id]:<28} | {words}")


def show_classification(title, text, lda, dictionary, labels):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)
    preview = text if len(text) <= 120 else text[:117] + "..."
    print(f"Document: \"{preview}\"")
    top, known = classify(text, lda, dictionary)
    print(f"Words known to the model ({len(known)}): {', '.join(known) if known else '(none)'}")
    print("Top 3 topics:")
    for rank, (topic_id, prob) in enumerate(top, 1):
        top_words = ", ".join(w for w, _ in lda.show_topic(topic_id, topn=5))
        print(f"  {rank}. {labels[topic_id]:<28} (topic {topic_id})  probability = {prob:.4f}")
        print(f"     top words: {top_words}")


def main():
    use_utf8_output()
    parser = argparse.ArgumentParser(description="Classify documents with the trained LDA model.")
    parser.add_argument("--text", help="a document to classify after the samples")
    parser.add_argument("--interactive", action="store_true", help="type documents to classify")
    args = parser.parse_args()

    lda, dictionary = load_model_and_dictionary()
    labels = load_labels(lda.num_topics)

    print("PART 3: INFERENCE")
    show_topic_summary(lda, labels)

    print("\n" + "=" * 70)
    print("EXAMPLE CLASSIFICATIONS (5 sample documents)")
    print("=" * 70)
    for i, doc in enumerate(SAMPLE_DOCUMENTS, 1):
        show_classification(f"Sample {i}", doc, lda, dictionary, labels)

    if args.text:
        show_classification("Your document", args.text, lda, dictionary, labels)

    if args.interactive:
        print("\nInteractive mode: type a document and press Enter (empty line to quit).")
        while True:
            try:
                text = input("\n> ").strip()
            except EOFError:
                break
            if not text:
                break
            show_classification("Your document", text, lda, dictionary, labels)


if __name__ == "__main__":
    main()
