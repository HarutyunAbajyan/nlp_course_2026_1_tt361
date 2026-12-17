import re
import unicodedata
from collections import Counter
from pathlib import Path

CATEGORIES = ["accidents", "culture", "economy", "politics", "society", "sport", "weather"]
MIN_FREQUENCY = 5  # words seen fewer than 5 times are removed
ONE_LETTER_WORDS = {"է", "և", "ի"}  # other single letters are initials and units (Ա. Հակոբյան, 5 մ)

ENDING = r"(?:[-֊][ա-և]+)?"  # case ending glued to a number: 4-ին, 09.00-ի

URL = re.compile(r"https?://\S+|www\.\S+|\S+@\S+")
DATE = re.compile(r"\b\d{1,4}[./]\d{1,2}[./]\d{1,4}" + ENDING)  # 05.12.2012, 20/08/13
TIME = re.compile(r"\b\d{1,2}[:.․]\d{2}(?:[:.․]\d{2})?" + ENDING)  # 09.00, 14:30, 12:15:07
NUMBER = re.compile(r"\d+(?:[.,/]\d+)*" + ENDING)  # 7, 3,5, 10/08, 2013, 4-ին
ABBREVIATION_ENDING = re.compile(r"(?<=[Ա-Ֆ]{2})[-֊][ա-և]+")  # ՀՀ-ի, ԱԺ-ում
INNER_MARKS = re.compile(r"[՛՜՞՚ՙ]")  # stress, exclamation and question marks sit inside a word
SENTENCE_END = re.compile(r"[։:…!?\n]+|\.{3,}")  # ։ is the Armenian full stop, ':' is typed instead of it
WORD = re.compile(r"[ա-և]+")  # lowercase Armenian letters ա-ֆ and և


def remove_abbreviation_endings(text):  # ՀՀ-ի -> ՀՀ, needs the capitals so it runs before lowercasing
    return ABBREVIATION_ENDING.sub("", text)


def remove_inner_marks(text):  # ինչո՞ւ -> ինչու, the word must stay in one piece
    return INNER_MARKS.sub("", text)


def normalize(text):  # one form for every Armenian character
    text = unicodedata.normalize("NFKC", text)  # ligatures like ﬓ -> մն (also splits և into եւ)
    text = text.replace("\u00ad", "")  # soft hyphens hidden inside words
    text = text.lower()
    return text.replace("եւ", "և")  # the corpus mixes 'եւ' and 'և', keep only 'և'


def remove_links(text):
    return URL.sub(" ", text)


def remove_dates_and_times(text):  # before sentence splitting, their ':' and '.' are not sentence ends
    return TIME.sub(" ", DATE.sub(" ", text))


def remove_numbers(text):
    return NUMBER.sub(" ", text)


def split_sentences(text):
    return [sentence for sentence in SENTENCE_END.split(text) if sentence.strip()]


def tokenize(sentence):  # Armenian words only: punctuation, Latin and Cyrillic text are dropped
    return [word for word in WORD.findall(sentence) if len(word) > 1 or word in ONE_LETTER_WORDS]


def preprocess(text):  # raw article -> list of tokenized sentences
    text = remove_abbreviation_endings(text)
    text = remove_inner_marks(text)  # before normalize, so that ե՛ւ also becomes և
    text = normalize(text)
    text = remove_links(text)
    text = remove_dates_and_times(text)
    text = remove_numbers(text)
    sentences = [tokenize(sentence) for sentence in split_sentences(text)]
    return [sentence for sentence in sentences if sentence]


def read_articles(train_dir):  # every .txt file of the 7 categories
    for category in CATEGORIES:
        for path in sorted((Path(train_dir) / category).glob("*.txt")):
            yield path.read_text(encoding="utf-8")


def remove_rare_words(sentences, min_frequency=MIN_FREQUENCY):
    counts = Counter(word for sentence in sentences for word in sentence)
    filtered = [[word for word in sentence if counts[word] >= min_frequency] for sentence in sentences]
    return [sentence for sentence in filtered if sentence]


def load_sentences(train_dir):
    sentences = []
    for article in read_articles(train_dir):
        sentences.extend(preprocess(article))
    return sentences
