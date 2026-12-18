import sys
from pathlib import Path

from gensim.models import Word2Vec

from preprocessing import normalize

BASE_DIR = Path(__file__).parent
MODEL_FILE = BASE_DIR / "models" / "word2vec_hy.model"
DEFAULT_ANALOGY_FILE = BASE_DIR / "word_analogy_task_hy.txt"  # comes inside ilur-news-corpus.7z

TOP_N = 8

PROBE_WORDS = [  # a few words from each news category
    "նախագահ", "կուսակցություն",  # politics
    "ֆուտբոլ", "մրցաշար",  # sport
    "անձրև", "ջերմաստիճանը",  # weather
    "դրամ", "բանկ",  # economy
    "երաժշտություն", "ֆիլմ",  # culture
    "ոստիկանություն", "հրդեհ",  # accidents
    "դպրոց", "հիվանդանոց",  # society
]

WORD_PAIRS = [  # related pairs first, then unrelated ones
    ("երևան", "գյումրի"), ("դոլար", "եվրո"), ("ձյուն", "անձրև"), ("հաղթանակ", "պարտություն"),
    ("ֆուտբոլ", "անձրև"), ("նախագահ", "ձյուն"), ("բանկ", "երաժշտություն"),
]


def print_similar_words(vectors):
    print("=== Most similar words ===")
    for word in PROBE_WORDS:
        if word not in vectors:
            print(f"{word}: not in vocabulary")
            continue
        neighbours = ", ".join(f"{other} ({score:.2f})" for other, score in vectors.most_similar(word, topn=TOP_N))
        print(f"{word}: {neighbours}")
    print()


def print_pair_similarities(vectors):
    print("=== Cosine similarity of word pairs ===")
    for first, second in WORD_PAIRS:
        if first in vectors and second in vectors:
            print(f"{first} - {second}: {vectors.similarity(first, second):.3f}")
        else:
            print(f"{first} - {second}: not in vocabulary")
    print()


def read_analogies(path):  # {section: [(a, b, c, d), ...]} with 'a is to b as c is to d'
    sections = {}
    current = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(":"):
                current = sections.setdefault(line[1:].strip(), [])
            elif line.strip() and current is not None:
                current.append(tuple(normalize(word) for word in line.split()))
    return sections


def solve_analogy(vectors, a, b, c):  # d = b - a + c, the three question words cannot be the answer
    return vectors.most_similar(positive=[b, c], negative=[a], topn=1)[0][0]


def print_analogy_accuracy(vectors, path):
    print("=== Word analogies (a : b = c : ?) ===")
    print("Questions with a word outside the vocabulary are skipped.\n")
    print(f"{'section':<30}{'questions':>10}{'answered':>10}{'correct':>9}{'accuracy':>10}")
    total_questions = total_answered = total_correct = 0
    for section, questions in read_analogies(path).items():
        known = [q for q in questions if len(q) == 4 and all(word in vectors for word in q)]
        correct = sum(solve_analogy(vectors, a, b, c) == d for a, b, c, d in known)
        accuracy = f"{correct / len(known):.1%}" if known else "-"
        print(f"{section:<30}{len(questions):>10}{len(known):>10}{correct:>9}{accuracy:>10}")
        total_questions += len(questions)
        total_answered += len(known)
        total_correct += correct
    accuracy = f"{total_correct / total_answered:.1%}" if total_answered else "-"
    print(f"{'total':<30}{total_questions:>10}{total_answered:>10}{total_correct:>9}{accuracy:>10}")


def main():
    analogy_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ANALOGY_FILE
    vectors = Word2Vec.load(str(MODEL_FILE)).wv
    print(f"Loaded model: {len(vectors)} words, vector size {vectors.vector_size}\n")

    print_similar_words(vectors)
    print_pair_similarities(vectors)

    if analogy_file.is_file():
        print_analogy_accuracy(vectors, analogy_file)
    else:
        print(f"Analogy file not found: {analogy_file}")


if __name__ == "__main__":
    main()
