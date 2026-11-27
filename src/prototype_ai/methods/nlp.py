"""Basic Natural Language Processing berbahasa Indonesia.

Modul ini memuat case folding, tokenisasi, stopword removal, stemming berbasis
aturan + kamus kecil, representasi Bag of Words/TF-IDF, Naive Bayes, dan
analisis sentimen berbasis leksikon.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

Array = np.ndarray

STOPWORDS: set[str] = {
    "ada", "adalah", "agar", "akan", "aku", "anda", "antara", "apa", "apakah",
    "atas", "atau", "bagi", "bahwa", "banyak", "baru", "beberapa", "begitu",
    "berada", "berapa", "biar", "bisa", "boleh", "buat", "cara",
    "dalam", "dan", "dapat", "dari", "daripada", "dengan", "di", "dia",
    "dimana", "diri", "dulu", "hal", "hanya", "harus", "ini", "itu", "jadi",
    "juga", "kalau", "kami", "kamu", "karena", "ke", "kecil", "kembali",
    "kemudian", "kepada", "kita", "lagi", "lain", "lalu", "lebih", "maka",
    "mampu", "masih", "mau", "melalui", "membuat", "memang", "mengapa",
    "mereka", "merupakan", "meski", "mungkin", "nah", "namun", "nya", "oleh",
    "pada", "para", "per", "perlu", "pun", "saat", "saja", "sama", "sangat",
    "saya", "sebagai", "sebuah", "sedang", "sehingga", "sejak", "sekali",
    "selama", "selalu", "semua", "sendiri", "seperti", "sering", "sesuai",
    "setelah", "supaya", "tadi", "tapi", "telah", "tentang",
    "terhadap", "tersebut", "tetapi", "tiap", "tinggi", "tolong",
    "sudah", "untuk", "ya", "yaitu", "yang",
}
# Kata negasi seperti "tidak", "belum", dan "kurang" sengaja TIDAK dibuang
# karena dapat membalik makna kalimat (misalnya "tidak nyaman"). Demonstrasi
# menampilkan efek stopword removal secara transparan.

STEM_DICTIONARY: dict[str, str] = {
    "membantu": "bantu",
    "nyaman": "nyaman",
    "transparan": "transparan",
    "kesulitan": "sulit",
    "membuat": "buat",
    "memahami": "paham",
    "dipahami": "paham",
    "membaca": "baca",
    "menulis": "tulis",
    "melihat": "lihat",
    "menjadi": "jadi",
    "menggunakan": "guna",
    "digunakan": "guna",
    "penggunaan": "guna",
    "menunjukkan": "tunjuk",
    "ditunjukkan": "tunjuk",
    "memberikan": "beri",
    "diberikan": "beri",
    "pemberian": "beri",
    "meningkatkan": "tingkat",
    "ditingkatkan": "tingkat",
    "peningkatan": "tingkat",
    "menyampaikan": "sampai",
    "disampaikan": "sampai",
    "penyampaian": "sampai",
    "mengelompokkan": "kelompok",
    "dikelompokkan": "kelompok",
    "pengelompokan": "kelompok",
    "mengklasifikasikan": "klasifikasi",
    "diklasifikasikan": "klasifikasi",
    "klasifikasi": "klasifikasi",
    "mengorganisasi": "organisasi",
    "mengorganisir": "organisasi",
    "menyesuaikan": "sesuai",
    "disesuaikan": "sesuai",
    "penyesuaian": "sesuai",
    "mempengaruhi": "pengaruh",
    "dipengaruhi": "pengaruh",
    "pengaruh": "pengaruh",
    "menganalisis": "analisis",
    "dianalisis": "analisis",
    "analisis": "analisis",
    "mengukur": "ukur",
    "diukur": "ukur",
    "pengukuran": "ukur",
    "menentukan": "tentu",
    "ditentukan": "tentu",
    "penentuan": "tentu",
    "mengatur": "atur",
    "diatur": "atur",
    "pengaturan": "atur",
    "merancang": "rancang",
    "dirancang": "rancang",
    "perancangan": "rancang",
    "menguji": "uji",
    "diuji": "uji",
    "pengujian": "uji",
    "mengelola": "kelola",
    "dikelola": "kelola",
    "pengelolaan": "kelola",
    "memilih": "pilih",
    "dipilih": "pilih",
    "pemilihan": "pilih",
    "mengubah": "ubah",
    "diubah": "ubah",
    "perubahan": "ubah",
    "mempelajari": "ajar",
    "dipelajari": "ajar",
    "pembelajaran": "ajar",
    "pengajaran": "ajar",
    "belajar": "ajar",
    "mengajar": "ajar",
    "penilaian": "nilai",
    "dinilai": "nilai",
    "menilai": "nilai",
    "kehadiran": "hadir",
    "menghadiri": "hadir",
    "kebutuhan": "butuh",
    "membutuhkan": "butuh",
    "dibutuhkan": "butuh",
    "pekerjaan": "kerja",
    "bekerja": "kerja",
    "mengerjakan": "kerja",
    "dikerjakan": "kerja",
    "pengeluaran": "keluar",
    "mengeluarkan": "keluar",
    "pendapatan": "dapat",
    "mendapatkan": "dapat",
    "didapatkan": "dapat",
    "pengguna": "guna",
    "penggunaannya": "guna",
    "berbagai": "bagai",
    "terhadap": "hadap",
    "terdapat": "dapat",
    "berfungsi": "fungsi",
    "berdasarkan": "dasar",
    "berbeda": "beda",
    "perbedaan": "beda",
    "membandingkan": "banding",
    "dibandingkan": "banding",
    "perbandingan": "banding",
    "kemampuan": "mampu",
    "ketersediaan": "sedia",
    "tersedia": "sedia",
}

SUFFIXES = ["kannya", "annya", "kan", "an", "nya", "lah", "kah", "pun", "ku", "mu"]
PREFIXES = sorted(
    [
        "meng", "meny", "mem", "men", "me", "peng", "peny", "pem", "pen", "pe",
        "ber", "be", "ter", "di", "ke", "se", "per",
    ],
    key=len,
    reverse=True,
)

POSITIVE_WORDS = {
    "baik", "bagus", "jelas", "mudah", "bersih", "lengkap", "aktif", "nyaman",
    "membangun", "rapi", "memadai", "terjangkau", "membantu", "bermanfaat",
    "senang", "puas", "suka", "cepat", "tepat", "sesuai", "stabil", "ramah",
    "lancar", "berfungsi", "cukup", "memuaskan", "positif", "terima",
}
NEGATIVE_WORDS = {
    "sulit", "lambat", "terputus", "kurang", "terlambat", "terlalu", "buruk",
    "kotor", "mahal", "rusak", "tidak", "belum", "kecewa", "masalah", "gagal",
    "membingungkan", "berubah", "bertabrakan", "terawat", "penuh", "sempit",
    "bising", "error", "menurun", "negatif", "salah", "kesulitan",
}

_TOKEN_PATTERN = re.compile(r"[A-Za-z]+")


def case_fold(text: str) -> str:
    """Huruf kecil dan rapikan spasi berlebih."""
    lowered = text.lower()
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def tokenize(text: str) -> list[str]:
    """Ambil deretan huruf; angka dan tanda baca dipisahkan."""
    return _TOKEN_PATTERN.findall(case_fold(text))


def remove_stopwords(tokens: Sequence[str], stopwords: Iterable[str] = STOPWORDS) -> list[str]:
    stop = set(stopwords)
    return [token for token in tokens if token not in stop and len(token) > 1]


def stem_word(word: str) -> str:
    """Stemming sederhana: kamus kecil lalu pelepasan afiks umum.

    Ini bukan stemmer linguistik lengkap seperti Sastrawi. Tujuannya adalah
    memperlihatkan mekanisme dan keterbatasannya, bukan menghasilkan akar kata
    yang sempurna untuk semua kosakata Indonesia.
    """
    if word in STEM_DICTIONARY:
        return STEM_DICTIONARY[word]
    original = word
    candidate = word

    # Lepas satu sufiks jika hasilnya masih cukup panjang.
    for suffix in SUFFIXES:
        if candidate.endswith(suffix) and len(candidate) - len(suffix) >= 4:
            candidate = candidate[: -len(suffix)]
            break

    # Lepas satu prefiks jika hasilnya masih cukup panjang.
    for prefix in PREFIXES:
        if candidate.startswith(prefix) and len(candidate) - len(prefix) >= 4:
            candidate = candidate[len(prefix) :]
            break

    if len(candidate) < 4:
        return original
    return candidate


def stem_tokens(tokens: Sequence[str]) -> list[str]:
    return [stem_word(token) for token in tokens]


def preprocess(
    text: str,
    use_stopwords: bool = True,
    use_stemming: bool = True,
    stopword_set: Iterable[str] = STOPWORDS,
) -> dict[str, object]:
    """Jalankan seluruh tahap dan kembalikan setiap hasil antara."""
    folded = case_fold(text)
    tokens = tokenize(folded)
    filtered = remove_stopwords(tokens, stopword_set) if use_stopwords else list(tokens)
    stemmed = stem_tokens(filtered) if use_stemming else list(filtered)
    return {
        "original": text,
        "case_folded": folded,
        "tokens": tokens,
        "without_stopwords": filtered,
        "stemmed": stemmed,
        "processed": stemmed,
    }


def build_vocabulary(documents: Sequence[Sequence[str]], min_df: int = 1) -> list[str]:
    document_frequency: dict[str, int] = {}
    for document in documents:
        for token in set(document):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    vocabulary = [
        token
        for token, frequency in document_frequency.items()
        if frequency >= min_df
    ]
    return sorted(vocabulary)


def bag_of_words(tokens: Sequence[str], vocabulary: Sequence[str]) -> Array:
    index = {token: position for position, token in enumerate(vocabulary)}
    vector = np.zeros(len(vocabulary), dtype=float)
    for token in tokens:
        if token in index:
            vector[index[token]] += 1.0
    return vector


def tfidf_matrix(
    documents: Sequence[Sequence[str]],
    vocabulary: Sequence[str] | None = None,
) -> tuple[Array, list[str], Array]:
    """TF-IDF sederhana dengan IDF halus dan normalisasi L2 per dokumen."""
    if vocabulary is None:
        vocabulary = build_vocabulary(documents)
    vocab = list(vocabulary)
    index = {token: position for position, token in enumerate(vocab)}
    n_documents = len(documents)
    document_frequency = np.zeros(len(vocab), dtype=float)
    for document in documents:
        for token in set(document):
            if token in index:
                document_frequency[index[token]] += 1.0
    idf = np.log((1.0 + n_documents) / (1.0 + document_frequency)) + 1.0

    matrix = np.zeros((n_documents, len(vocab)), dtype=float)
    for row, document in enumerate(documents):
        counts = np.zeros(len(vocab), dtype=float)
        for token in document:
            if token in index:
                counts[index[token]] += 1.0
        total = counts.sum()
        if total > 0:
            counts /= total
        vector = counts * idf
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        matrix[row] = vector
    return matrix, vocab, idf


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    vector_a = np.asarray(a, dtype=float)
    vector_b = np.asarray(b, dtype=float)
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    if denominator == 0:
        return 0.0
    return float(vector_a @ vector_b / denominator)


def softmax(scores: Sequence[float]) -> Array:
    values = np.asarray(scores, dtype=float)
    values = values - np.max(values)
    exponent = np.exp(values)
    return exponent / np.sum(exponent)


@dataclass
class PredictionExplanation:
    label: str
    probabilities: dict[str, float]
    tokens: list[str]
    top_tokens: list[tuple[str, float]]


class NaiveBayesClassifier:
    """Multinomial Naive Bayes untuk teks dengan Laplace smoothing."""

    def __init__(
        self,
        alpha: float = 1.0,
        use_stopwords: bool = True,
        use_stemming: bool = True,
    ) -> None:
        self.alpha = alpha
        self.use_stopwords = use_stopwords
        self.use_stemming = use_stemming
        self.classes_: list[str] = []
        self.vocabulary_: list[str] = []
        self.class_log_prior_: dict[str, float] = {}
        self.feature_log_prob_: dict[str, Array] = {}
        self.class_token_counts_: dict[str, int] = {}

    def _tokens(self, text: str) -> list[str]:
        result = preprocess(
            text,
            use_stopwords=self.use_stopwords,
            use_stemming=self.use_stemming,
        )
        return list(result["processed"])  # type: ignore[arg-type]

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> NaiveBayesClassifier:
        if len(texts) != len(labels):
            raise ValueError("Jumlah teks dan label harus sama.")
        if not texts:
            raise ValueError("Data latih kosong.")
        self.classes_ = sorted(set(labels))
        tokenized = [self._tokens(text) for text in texts]
        self.vocabulary_ = build_vocabulary(tokenized)
        vocab_index = {token: index for index, token in enumerate(self.vocabulary_)}
        counts = {
            label: np.ones(len(self.vocabulary_), dtype=float) * self.alpha
            for label in self.classes_
        }
        class_documents = {label: 0 for label in self.classes_}
        class_tokens = {label: 0 for label in self.classes_}

        for tokens, label in zip(tokenized, labels):
            class_documents[label] += 1
            for token in tokens:
                if token in vocab_index:
                    counts[label][vocab_index[token]] += 1.0
                    class_tokens[label] += 1

        total_documents = len(texts)
        self.class_log_prior_ = {
            label: math.log(class_documents[label] / total_documents)
            for label in self.classes_
        }
        self.feature_log_prob_ = {}
        for label in self.classes_:
            denominator = class_tokens[label] + self.alpha * len(self.vocabulary_)
            self.feature_log_prob_[label] = np.log(counts[label] / denominator)
            self.class_token_counts_[label] = class_tokens[label]
        return self

    def decision_scores(self, text: str) -> dict[str, float]:
        tokens = self._tokens(text)
        vector = bag_of_words(tokens, self.vocabulary_)
        scores: dict[str, float] = {}
        for label in self.classes_:
            scores[label] = float(
                self.class_log_prior_[label]
                + np.sum(vector * self.feature_log_prob_[label])
            )
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        scores = self.decision_scores(text)
        probabilities = softmax([scores[label] for label in self.classes_])
        return {
            label: float(probabilities[index])
            for index, label in enumerate(self.classes_)
        }

    def predict(self, text: str) -> str:
        scores = self.decision_scores(text)
        return max(self.classes_, key=lambda label: scores[label])

    def explain(self, text: str, top_n: int = 5) -> PredictionExplanation:
        tokens = self._tokens(text)
        probabilities = self.predict_proba(text)
        label = max(probabilities, key=probabilities.get)  # type: ignore[arg-type]
        vector = bag_of_words(tokens, self.vocabulary_)
        contributions: list[tuple[str, float]] = []
        for token, count in zip(self.vocabulary_, vector):
            if count > 0:
                difference = self.feature_log_prob_[label][self.vocabulary_.index(token)]
                others = [
                    self.feature_log_prob_[other][self.vocabulary_.index(token)]
                    for other in self.classes_
                    if other != label
                ]
                contributions.append((token, float(difference - np.mean(others))))
        contributions.sort(key=lambda item: item[1], reverse=True)
        return PredictionExplanation(
            label=label,
            probabilities=probabilities,
            tokens=tokens,
            top_tokens=contributions[:top_n],
        )

    def top_features(self, label: str, top_n: int = 5) -> list[tuple[str, float]]:
        if label not in self.feature_log_prob_:
            raise KeyError(f"Label tidak dikenal: {label}")
        scores = []
        for index, token in enumerate(self.vocabulary_):
            own = self.feature_log_prob_[label][index]
            others = [
                self.feature_log_prob_[other][index]
                for other in self.classes_
                if other != label
            ]
            scores.append((token, float(own - np.mean(others))))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_n]

    def accuracy(self, texts: Sequence[str], labels: Sequence[str]) -> float:
        predictions = [self.predict(text) for text in texts]
        return float(np.mean([a == b for a, b in zip(predictions, labels)]))


def lexicon_sentiment(text: str) -> dict[str, object]:
    """Analisis sentimen sederhana berdasarkan daftar kata positif/negatif."""
    tokens = tokenize(text)
    positives = [token for token in tokens if token in POSITIVE_WORDS]
    negatives = [token for token in tokens if token in NEGATIVE_WORDS]
    # Negasi sederhana: "tidak" / "belum" / "kurang" membalik kata positif
    # yang muncul tepat setelahnya, misalnya "tidak nyaman".
    for index, token in enumerate(tokens[:-1]):
        if token in {"tidak", "belum", "kurang"} and tokens[index + 1] in POSITIVE_WORDS:
            if tokens[index + 1] in positives:
                positives.remove(tokens[index + 1])
            negatives.append(tokens[index + 1])

    score = len(positives) - len(negatives)
    if score > 0:
        label = "positif"
    elif score < 0:
        label = "negatif"
    else:
        label = "netral"
    total = len(positives) + len(negatives)
    normalized = score / total if total else 0.0
    return {
        "label": label,
        "score": score,
        "normalized_score": normalized,
        "positive_tokens": positives,
        "negative_tokens": negatives,
    }


def extract_keywords(text: str, top_n: int = 5) -> list[tuple[str, int]]:
    """Frekuensi kata bermakna setelah preprocessing, sebagai kata kunci dasar."""
    tokens = preprocess(text)["processed"]  # type: ignore[assignment]
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]


METHOD_ID = "nlp"
NAME = "Basic Natural Language Processing (NLP)"
SUMMARY = (
    "Mengubah teks menjadi token dan representasi numerik, lalu memakainya untuk "
    "klasifikasi, sentimen, atau pengelompokan dokumen."
)

CONTENT = {
    "tagline": "Menjembatani bahasa manusia dan perhitungan komputer.",
    "definition": [
        "Natural Language Processing (NLP) adalah bidang yang mempelajari cara komputer memproses, "
        "memahami, dan menghasilkan bahasa manusia. Pada tingkat dasar, NLP berfokus pada pengolahan "
        "teks: membersihkan, memecah, menormalkan, dan mengubah teks menjadi representasi yang dapat "
        "dihitung.",
        "Teks tidak dapat langsung dimasukkan ke model numerik. Karena itu, teks melewati pipeline "
        "preprocessing dan representasi, misalnya Bag of Words atau TF-IDF, sebelum diklasifikasikan "
        "atau dikelompokkan.",
    ],
    "intuition": [
        "Bayangkan Anda mengelompokkan tumpukan umpan balik. Sebelum menilai, Anda mungkin menyeragamkan "
        "huruf, membuang kata umum seperti 'dan' atau 'yang', lalu mencatat kata-kata penting yang muncul. "
        "NLP dasar melakukan langkah serupa secara sistematis.",
        "Setelah teks menjadi daftar kata atau vektor angka, algoritma machine learning dapat mencari pola: "
        "kata 'jelas' dan 'membantu' cenderung muncul pada umpan balik positif, sedangkan 'lambat' dan "
        "'terputus' cenderung negatif.",
    ],
    "problems": [
        "Klasifikasi sentimen dan kategori umpan balik.",
        "Pengelompokan dokumen atau catatan berdasarkan topik.",
        "Pencarian kata kunci dan ringkasan teks sederhana.",
        "Deteksi kategori dokumen akademik dari judul dan abstrak.",
    ],
    "terms": [
        ("Corpus", "Kumpulan dokumen atau teks."),
        ("Token", "Potongan teks, biasanya kata atau tanda baca."),
        ("Case folding", "Mengubah teks menjadi huruf kecil agar konsisten."),
        ("Tokenization", "Memecah teks menjadi token."),
        ("Stopword", "Kata umum yang sering dibuang karena kurang informatif."),
        ("Stemming", "Mengurangi kata ke bentuk akar, misalnya 'pembelajaran' menjadi 'ajar'."),
        ("Bag of Words", "Representasi frekuensi kata tanpa memperhatikan urutan."),
        ("TF-IDF", "Bobot kata yang memperhitungkan frekuensi di dokumen dan kelangkaan di korpus."),
        ("Naive Bayes", "Classifier probabilistik yang mengasumsikan fitur saling independen."),
        ("Sentiment lexicon", "Daftar kata positif/negatif untuk menilai sentimen."),
        ("Cosine similarity", "Ukuran kemiripan dua vektor berdasarkan sudut di antara keduanya."),
    ],
    "steps": [
        ("1. Kumpulkan teks", "Pastikan teks relevan dan tidak mengandung data pribadi yang tidak diperlukan."),
        ("2. Case folding", "Ubah ke huruf kecil dan rapikan spasi."),
        ("3. Tokenisasi", "Pecah teks menjadi token kata."),
        ("4. Stopword removal", "Buang kata umum yang tidak membawa makna topik."),
        ("5. Stemming", "Normalkan kata ke bentuk dasar; gunakan stemmer yang sesuai bahasa."),
        ("6. Representasi", "Ubah token menjadi Bag of Words atau TF-IDF."),
        ("7. Klasifikasi/analisis", "Latih classifier atau hitung skor sentimen/kemiripan."),
        ("8. Evaluasi", "Ukur akurasi pada data uji dan periksa kesalahan secara manual."),
    ],
    "example": {
        "scenario": "Menganalisis umpan balik 'Dosen menjelaskan materi dengan sangat jelas dan mudah dipahami.'",
        "input": "satu kalimat umpan balik",
        "output": "token bersih [dosen, jelas, materi, jelas, mudah, paham]; sentimen positif",
        "walkthrough": [
            "Case folding: 'Dosen menjelaskan...' menjadi 'dosen menjelaskan materi dengan sangat jelas dan mudah dipahami.'",
            "Tokenisasi menghasilkan [dosen, menjelaskan, materi, dengan, sangat, jelas, dan, mudah, dipahami].",
            "Stopword removal membuang 'dengan', 'sangat', dan 'dan', menyisakan [dosen, menjelaskan, materi, jelas, mudah, dipahami].",
            "Stemming mengubah 'menjelaskan' menjadi 'jelas' dan 'dipahami' menjadi 'paham'.",
            "Naive Bayes menghitung peluang tiap kelas dari kata-kata yang tersisa; classifier memberikan peluang positif tertinggi.",
            "Leksikon sentimen juga menemukan 'jelas' dan 'mudah' sebagai kata positif, sehingga kesimpulannya konsisten.",
        ],
    },
    "pros": [
        "Pipeline-nya transparan dan mudah diperiksa tahap demi tahap.",
        "Metode dasar seperti BoW dan Naive Bayes cepat serta cocok untuk dataset kecil.",
        "Tidak selalu membutuhkan model besar atau GPU.",
        "Hasil preprocessing dapat dipakai ulang untuk clustering dan klasifikasi.",
    ],
    "cons": [
        "Bag of Words menghilangkan urutan dan konteks kata.",
        "Stopword removal dapat membuang kata yang penting, termasuk negasi.",
        "Stemming bahasa Indonesia berbasis aturan mudah salah pada kata tertentu.",
        "Naive Bayes mengasumsikan independensi kata yang jarang benar.",
        "Sarkasme, ambiguitas, dan konteks panjang sulit ditangani metode dasar.",
    ],
    "when_fit": [
        "Teks berbahasa relativi seragam dan domain sempit.",
        "Dataset kecil sampai sedang dan metodenya perlu dijelaskan.",
        "Tugasnya klasifikasi topik, sentimen kasar, atau pengelompokan dokumen.",
        "Pipeline sederhana lebih penting daripada akurasi state-of-the-art.",
    ],
    "when_not_fit": [
        "Teks membutuhkan pemahaman konteks panjang dan nuansa halus.",
        "Bahasa campuran, singkatan, dan sarkasme mendominasi tanpa penanganan khusus.",
        "Dataset sangat besar dan model berbasis transformer lebih sesuai.",
        "Keputusan berisiko tinggi dan kesalahan klasifikasi mahal.",
    ],
    "internal": [
        "TF-IDF menghitung tf(t,d) * idf(t), dengan idf = log((1+N)/(1+df)) + 1. Kata yang sering muncul di "
        "satu dokumen tetapi jarang di korpus mendapat bobot tinggi. Normalisasi L2 membuat panjang dokumen "
        "tidak mendominasi kemiripan.",
        "Naive Bayes menghitung P(kelas|teks) sebanding dengan P(kelas) * produk P(kata|kelas). Dalam ruang log, "
        "perkalian menjadi penjumlahan sehingga lebih stabil. Laplace smoothing menambahkan alpha pada setiap "
        "hitungan agar kata yang tidak pernah muncul di kelas tertentu tidak membuat peluang nol.",
        "Stemming pada modul ini memakai kamus kecil untuk kata tidak beraturan dan aturan pelepasan sufiks/prefiks. "
        "Ini cukup untuk demonstrasi, tetapi bukan stemmer lengkap. Keterbatasan ini ditampilkan agar pengguna "
        "memahami bahwa preprocessing bukan proses ajaib.",
        "Leksikon sentimen menghitung selisih kata positif dan negatif. Metode ini cepat dan mudah dijelaskan, "
        "tetapi tidak memahami konteks, negasi jauh, atau kalimat bersarkasme. Hasilnya sebaiknya dipakai sebagai "
        "sinyal awal, bukan keputusan akhir.",
    ],
}


def run_demo(ui):
    from ..demonstrations.nlp_demo import run

    return run(ui)

