"""Run python3 inference.py for all five examples, or pass your own text in quotes."""

import json
import sys
from textwrap import shorten

from train import LABELS, load_model, preprocess


SAMPLES = [
    "The new graphics card delivers amazing performance for gaming. The GPU can handle "
    "4K resolution easily with ray tracing enabled. Gamers will love the improved frame rates.",

    "Scientists discovered a new exoplanet orbiting a distant star in the habitable zone. "
    "The research team published their findings in Nature journal. This discovery could "
    "provide insights into planetary formation.",

    "The basketball team won the championship after an incredible final game. The players "
    "celebrated with fans in the stadium. It was the team's first title in twenty years.",

    "Congress passed a new bill regarding healthcare reform. The president is expected to "
    "sign the legislation next week. The policy will affect millions of citizens across "
    "the country.",

    "I love cooking Italian food at home. Pasta carbonara and margherita pizza are my "
    "favorite dishes to make. Fresh ingredients make all the difference in authentic recipes.",
]


def classify(text, model, dictionary):
    bow = dictionary.doc2bow(preprocess(text))
    if not bow:
        return []
    # Include low-probability topics so we can always return the top three.
    distribution = model.get_document_topics(bow, minimum_probability=0.0)
    return sorted(distribution, key=lambda pair: pair[1], reverse=True)[:3]


def main():
    model, dictionary = load_model()
    if not LABELS.exists():
        raise SystemExit("Run python3 label_topics.py to name the topics first.")
    with LABELS.open(encoding="utf-8") as file:
        labels = json.load(file)

    print("Loaded topics")
    for topic in range(model.num_topics):
        print(f"{topic:>2}  {labels[str(topic)]}")

    documents = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else SAMPLES
    for number, text in enumerate(documents, 1):
        print(f"\nDocument {number} - {shorten(text, width=88, placeholder='...')}")
        topics = classify(text, model, dictionary)
        if not topics:
            print("No words from this document are in the dictionary.")
            continue
        for topic, probability in topics:
            words = [word for word, _ in model.show_topic(topic, topn=5)]
            print(f"  {probability:7.2%}  {labels[str(topic)]:<34}  {', '.join(words)}")


if __name__ == "__main__":
    main()
