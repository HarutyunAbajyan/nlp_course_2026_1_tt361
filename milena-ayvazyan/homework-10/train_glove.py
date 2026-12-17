import json
from glove import Corpus, Glove

with open("/content/corpus.json") as f:
    sentences = json.load(f)
print("Loaded sentences:", len(sentences))

corpus = Corpus()
corpus.fit(sentences, window=5)
print("Vocabulary size:", len(corpus.dictionary))
print("Co-occurrence matrix shape:", corpus.matrix.shape)

glove = Glove(no_components=100, learning_rate=0.05, random_state=42)
glove.fit(corpus.matrix, epochs=10, no_threads=4, verbose=True)
glove.add_dictionary(corpus.dictionary)

glove.save("/content/glove.model")
print("Saved /content/glove.model")

words = list(glove.dictionary.keys())
with open("/content/glove_vectors.txt", "w", encoding="utf-8") as f:
    f.write(f"{len(words)} 100\n")
    for w in words:
        vec = glove.word_vectors[glove.dictionary[w]]
        f.write(w + " " + " ".join(f"{x:.6f}" for x in vec) + "\n")
print("Saved /content/glove_vectors.txt with", len(words), "words")
