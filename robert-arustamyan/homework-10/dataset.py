import nltk

GROUPS = {  # hand-written test sentences, added to the Brown corpus for all three models
    "Group 1: teach family": [
        "a good teacher wants to teach every child in the class",
        "she teaches physics and enjoys teaching young students",
        "teaching is hard work but the teacher never stops learning",
    ],
    "Group 2: compute family": [
        "the computer needs an hour to compute the answer",
        "we computed the average with a simple computation",
        "computational methods make each computation on a computer faster",
    ],
    "Group 3: natural family": [
        "it was natural for the children to play outside",
        "the actor spoke naturally and his voice sounded natural",
    ],
    "Group 4: rare word 'unteachable'": [
        "the tired teacher said that the stubborn boy was unteachable",
        "no student is unteachable when the teacher is patient",
    ],
    "Group 5: rare word 'recomputation'": [
        "a recomputation of the totals showed an error in the first computation",
        "the second computation was only a recomputation with new data",
    ],
    "Group 6: rare word 'unnaturalness'": [
        "the unnaturalness of his smile was clear next to her natural laugh",
        "critics disliked the unnaturalness of a scene that should look natural",
    ],
}

OOV_WORDS = ["teachable", "unteacher", "supercomputer", "miscomputation", "unnaturally"]  # never added by hand


def clean(words):  # lowercase, keep only alphabetic tokens
    return [word.lower() for word in words if word.isalpha()]


def load_brown_sentences():
    try:
        nltk.data.find("corpora/brown")
    except LookupError:
        nltk.download("brown", quiet=True)
    from nltk.corpus import brown

    sentences = [clean(sentence) for sentence in brown.sents()]
    return [sentence for sentence in sentences if sentence]


def load_test_sentences():
    return [clean(sentence.split()) for group in GROUPS.values() for sentence in group]


def load_sentences():  # the same list is used to train Word2Vec, FastText and GloVe
    return load_brown_sentences() + load_test_sentences()


def main():
    brown_sentences = load_brown_sentences()
    sentences = load_sentences()
    vocabulary = {word for sentence in sentences for word in sentence}
    brown_vocabulary = {word for sentence in brown_sentences for word in sentence}
    print(f"Brown sentences: {len(brown_sentences)}, added test sentences: {len(sentences) - len(brown_sentences)}")
    print(f"Tokens: {sum(len(sentence) for sentence in sentences)}, unique words: {len(vocabulary)}")
    for word in OOV_WORDS:
        where = "already in the Brown corpus" if word in brown_vocabulary else "not in the training data"
        print(f"OOV test word '{word}': {where}")


if __name__ == "__main__":
    main()
