# Homework 10 - GloVe vs Word2Vec vs FastText on the Brown Corpus

| File | What it is |
|---|---|
| `glove_vs_word2vec_fasttext.ipynb` | the homework: GloVe trained on Brown + the Group 1-6 test sentences, saved and reloaded, then compared with Word2Vec and FastText (OOV words, rare words, morphology, morphological analogies, WordSim-353) |
| `glove_numpy.py` | NumPy implementation of the `glove_python` `Corpus` / `Glove` API, used when `glove_python_binary` cannot be installed (it has wheels only for Python 3.6-3.8) |
| `extra_check_glove_numpy.py` | extra, not required: checks that `glove_numpy.py` gives the same result as `glove_python`'s exact training loop |
| `extra_check_glove_numpy_output.txt` | the output of that check |

The notebook is saved with its outputs, so it can be read without running it. No model files are in the
repository.

## Data

Nothing to download by hand:

* the **Brown corpus** is downloaded by the notebook with `nltk.download("brown")`;
* **WordSim-353** (`wordsim353.tsv`) comes with Gensim (`gensim.test.utils.datapath`);
* the **Group 1-6 test sentences** are written in the notebook itself.

## Re-creating the models

```
pip install gensim nltk numpy pandas scipy notebook
jupyter notebook glove_vs_word2vec_fasttext.ipynb
```

Run all cells. The notebook trains GloVe, Word2Vec and FastText (one thread, seed 36111, a few minutes) and
saves the GloVe vectors to `models/glove_brown_vectors.bin` (word2vec binary format), which it loads back for the
experiments. If `glove_python_binary` is installed it is used, otherwise `glove_numpy.py` from this folder
(the first cell prints which one).

The extra check: `python extra_check_glove_numpy.py > extra_check_glove_numpy_output.txt` (about 10 minutes).
