# Homework 9 - Armenian Word2Vec Model

| File | What it is |
|---|---|
| `armenian_word2vec.ipynb` | preprocessing of the ILUR news corpus, Skip-gram Word2Vec with negative sampling (Gensim: `vector_size=300`, `window=5`, `negative=15`, `epochs=20`), evaluation: nearest neighbours, similarity, odd-one-out, analogies, `word_analogy_task_hy.txt`, 2-D PCA map, document classification on `test/` |

The notebook is saved with all its outputs, so it can be read without running it. The corpus and the trained model
are **not** in the repository (too large); below is how to get the data and re-create the model.

## Data

The ILUR news corpus (iLur.am articles in 7 categories, split into `train/` and `test/`) and the Armenian word
analogy test `word_analogy_task_hy.txt` are published by ISP RAS with the paper *Word Embeddings for the Armenian
Language: Intrinsic and Extrinsic Evaluation* (Avetisyan & Ghukasyan, 2019):
<https://github.com/ispras-texterra/word-embeddings-eval-hy>

Use **one** of these two ways (the notebook accepts both):

1. **The archive given with the task:** put `ilur-news-corpus.7z` next to the notebook. The first cell extracts it
   into `data/` (needs `pip install py7zr`).
2. **From GitHub:** download the repository above (*Code -> Download ZIP*) and copy into a `data/` folder next to the
   notebook, so that you get:

   ```
   data/ilur-news-corpus/train/<category>/*.txt
   data/ilur-news-corpus/test/<category>/*.txt
   data/word_analogy_task_hy.txt
   ```

## Re-creating the model

```
pip install gensim numpy pandas scikit-learn matplotlib notebook
jupyter notebook armenian_word2vec.ipynb
```

Run all cells. Training takes about 7-9 minutes on one thread and saves the model to `models/`
(`armenian_word2vec.model`, `armenian_word2vec.wordvectors` and the `.npy` files Gensim writes next to them;
tens of MB, which is why they are not committed).
Training uses one worker thread and the seed 36111, so the numbers in the saved outputs are reproduced
(e.g. 21,975 words in the vocabulary, analogy top-1 accuracy 0.79% on the 1,518 answerable questions).
