# Homework 9 - Armenian Word2Vec Model

Word2Vec model for Armenian trained on ilur.am news articles (gensim, Skip-gram, negative sampling).
- Preprocessing: normalization, removing URLs, dates, times and numbers, sentence splitting, tokenization
- Model: vector_size=300, window=5, negative=15, epochs=20, min_count=5
- Evaluation: similar words and word analogy test
