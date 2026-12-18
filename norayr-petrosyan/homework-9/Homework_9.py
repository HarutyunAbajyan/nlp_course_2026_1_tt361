"""Train on the iLur archive or look up related words in the saved model."""

import argparse
import re
import unicodedata
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import py7zr
from gensim.models import Word2Vec


HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "armenian_word2vec.model"
CATEGORIES = ("accidents", "culture", "economy", "politics", "society", "sport", "weather")
WORD = re.compile(r"[ա-ֆև]+")
NUMBER = re.compile(
    r"\d+(?:[.,:/։․–—֊-]\d+)*"
    r"(?:[ \t]*թթ?\b[.․]?)?"
    r"(?:[-֊–](?:ին|ից|ի|ը|ն|ով|ում|րդ[նըի]?)\b)?"
)
MARKS = str.maketrans("", "", "՞՛՜ՙ՚\u00ad\u0301\ufeff")


def sentences(text):
    text = unicodedata.normalize("NFKC", text).translate(MARKS)
    # Strip dates, times and numbers before splitting on periods and colons.
    text = NUMBER.sub(" ", text)
    # Keep initials and common abbreviations inside the sentence.
    text = re.sub(r"\b([Ա-Ֆ]|թթ?|մլն|մլրդ|հազ|ծնվ|փող)[.․]", r"\1 ", text)
    # ԵՐԵՎԱՆ and Երեւան both become երևան. Keep the start of Եվրոպա.
    text = re.sub(r"(?<=[Ա-Ֆ])ԵՎ", "և", text)
    text = text.lower().replace("եւ", "և")
    text = re.sub(r"\bեվ\b", "և", text)

    for sentence in re.split(r"[։:!?․.…\n]+", text):
        # Hyphens and other separators keep adjacent words apart.
        words = WORD.findall(sentence)
        if words:
            yield words


def articles(folder, seen):
    for category in CATEGORIES:
        files = sorted((folder / category).glob("*.txt"))
        if not files:
            raise ValueError(f"No articles in {folder / category}")
        for path in files:
            rows = list(sentences(path.read_text(encoding="utf-8-sig")))
            if not rows:
                continue
            # Compare the cleaned word sequences, ignoring line breaks.
            text = " ".join(word for row in rows for word in row)
            key = sha256(text.encode("utf-8")).digest()
            if key not in seen:
                seen.add(key)
                yield rows


def train(root, workers):
    seen = set()
    corpus = []
    for article in articles(root / "train", seen):
        corpus.extend(article)
    print(f"Unique training articles: {len(seen):,}")
    print(f"Sentences: {len(corpus):,}")
    print(f"Word tokens before filtering: {sum(map(len, corpus)):,}", flush=True)

    model = Word2Vec(
        sentences=corpus, vector_size=300, window=5, min_count=5,
        sg=1, hs=0, negative=15, epochs=20, seed=42, workers=workers,
    )
    MODEL.parent.mkdir(exist_ok=True)
    model.save(str(MODEL), separately=[])
    print(f"Vocabulary (at least 5 occurrences): {len(model.wv):,}")
    print(f"Embedding matrix: {model.wv.vectors.shape}")

    if (root / "test").is_dir():
        # Reuse seen to exclude training articles and repeated test articles.
        total = known = count = 0
        for article in articles(root / "test", seen):
            count += 1
            for row in article:
                total += len(row)
                known += sum(word in model.wv for word in row)
        if total:
            print(f"Unique held-out articles: {count:,}")
            print(f"Test token coverage: {known:,} / {total:,} ({known / total:.2%})")
    return model


def show_neighbors(model, queries):
    print("\nFive nearest words by cosine similarity")
    for text in queries:
        words = [word for row in sentences(text) for word in row]
        if len(words) != 1:
            print(f"{text}: enter one Armenian word")
            continue
        word = words[0]
        if word not in model.wv:
            print(f"{word}: outside the vocabulary")
            continue
        neighbors = model.wv.most_similar(word, topn=5)
        print(f"{word}: " + ", ".join(f"{w} ({score:.3f})" for w, score in neighbors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=HERE / "ilur-news-corpus.7z",
                        help="7z archive or extracted directory containing train and test")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--query", nargs="+", help="Look up Armenian words without retraining")
    args = parser.parse_args()

    if args.query:
        if not MODEL.exists():
            parser.error("Train first or place the saved model in the models folder.")
        show_neighbors(Word2Vec.load(str(MODEL)), args.query)
        return

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.source.is_dir():
        model = train(args.source, args.workers)
    elif args.source.is_file():
        with TemporaryDirectory() as tmp:
            with py7zr.SevenZipFile(args.source) as archive:
                archive.extractall(path=tmp)
            model = train(Path(tmp) / "ilur-news-corpus", args.workers)
    else:
        parser.error("Provide ilur-news-corpus.7z or its extracted directory.")

    show_neighbors(model, ["ֆուտբոլ", "անձրև", "դրամ", "երևան", "թատրոն", "նախագահ", "հրդեհ"])


if __name__ == "__main__":
    main()
