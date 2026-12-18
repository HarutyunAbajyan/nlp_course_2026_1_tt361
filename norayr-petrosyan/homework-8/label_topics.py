"""Inspect each topic and save a name for it in topic_labels.json."""

import json

from train import LABELS, load_model


def main():
    model, dictionary = load_model()
    labels = {}
    for topic in range(model.num_topics):
        print(f"\nTopic {topic} (word probabilities)")
        terms = model.get_topic_terms(topic, topn=20)
        for start in range(0, len(terms), 4):
            row = terms[start:start + 4]
            print("   ".join(f"{dictionary[i]} ({p:.4f})" for i, p in row))

        default = f"Topic {topic}"
        name = input(f"Name [{default}]: ").strip()
        labels[str(topic)] = name or default

    with LABELS.open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print("\nSaved topic names")
    for topic, name in labels.items():
        print(f"{topic:>2}  {name}")


if __name__ == "__main__":
    main()
