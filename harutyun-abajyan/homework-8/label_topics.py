"""Part 2: Topic labeling script (Harutyun Abajyan, 36111).

Run:  python label_topics.py
Shows every topic with its top 20 words, asks for a name for each one (Enter keeps the default
name "Topic N") and saves the names to models/topic_labels.json.
The names can also be piped in, one per line:  python label_topics.py < my_labels.txt
"""
import json
import os

from lda_common import LABELS_PATH, default_label, load_model_and_dictionary, use_utf8_output


def ask_name(topic_id):
    prompt = f"Name for topic {topic_id} (press Enter to keep '{default_label(topic_id)}'): "
    try:
        name = input(prompt).strip()
    except EOFError:                      # no more input (e.g. piped file ended): keep the default
        name = ""
    name = name or default_label(topic_id)
    print(f"  -> topic {topic_id} = '{name}'")
    return name


def main():
    use_utf8_output()
    lda, dictionary = load_model_and_dictionary()

    print("=" * 70)
    print("PART 2: TOPIC LABELING")
    print("=" * 70)
    print(f"Model has {lda.num_topics} topics. Top 20 words of every topic:")
    for topic_id in range(lda.num_topics):
        words = lda.show_topic(topic_id, topn=20)
        print(f"\nTopic {topic_id}:")
        for rank, (word, prob) in enumerate(words, 1):
            print(f"  {rank:2d}. {word:<15} {prob:.4f}")

    print("\n" + "-" * 70)
    print("Enter a meaningful name for every topic (e.g. Technology, Sports, Politics).")
    labels = {}
    for topic_id in range(lda.num_topics):
        print(f"\nTopic {topic_id}: " + ", ".join(w for w, _ in lda.show_topic(topic_id, topn=10)))
        labels[topic_id] = ask_name(topic_id)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in labels.items()}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved topic labels to {os.path.relpath(LABELS_PATH)}")

    print("\n" + "=" * 70)
    print("SUMMARY OF TOPICS")
    print("=" * 70)
    for topic_id, name in labels.items():
        top = ", ".join(w for w, _ in lda.show_topic(topic_id, topn=8))
        print(f"  Topic {topic_id}: {name:<28} | {top}")


if __name__ == "__main__":
    main()
