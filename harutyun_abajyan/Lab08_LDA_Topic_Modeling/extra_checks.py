"""Extra checks used in README.md (not part of the 3 required scripts) - Harutyun Abajyan, 36111.

Run after train_lda.py:  python extra_checks.py
1. Words 1-40 of every topic, with sports words marked - shows which topics mix in sports vocabulary.
2. Stability of inference: every sample document is classified 50 times with a different random
   initialisation of the inference step; if the top topic never changes, the results in
   outputs/3_inference_output.txt are not caused by chance.
"""
from collections import Counter

import numpy as np

from inference import SAMPLE_DOCUMENTS, classify
from lda_common import load_labels, load_model_and_dictionary, use_utf8_output

SPORTS_WORDS = {"team", "teams", "game", "games", "players", "player", "play", "league", "season", "won",
                "win", "hockey", "baseball", "period", "power", "goal", "goals", "score", "fans"}


def main():
    use_utf8_output()
    lda, dictionary = load_model_and_dictionary()
    labels = load_labels(lda.num_topics)

    print("1. Words 1-40 of every topic (sports words in [brackets])")
    for topic_id in range(lda.num_topics):
        words = [w for w, _ in lda.show_topic(topic_id, topn=40)]
        marked = [f"[{w}]" if w in SPORTS_WORDS else w for w in words]
        n_sport = sum(w in SPORTS_WORDS for w in words)
        print(f"\nTopic {topic_id} ({labels[topic_id]}), sports words in top 40: {n_sport}")
        print("  " + ", ".join(marked))

    print("\n2. Top topic of every sample over 50 different random initialisations of inference")
    for i, doc in enumerate(SAMPLE_DOCUMENTS, 1):
        winners = Counter()
        for seed in range(50):
            lda.random_state = np.random.RandomState(seed)
            winners[classify(doc, lda, dictionary)[0][0][0]] += 1
        print(f"  Sample {i}: " + ", ".join(f"topic {t} ({labels[t]}) {n}/50 times" for t, n in winners.most_common()))


if __name__ == "__main__":
    main()
