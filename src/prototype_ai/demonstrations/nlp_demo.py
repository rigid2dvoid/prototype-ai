"""Demonstrasi interaktif Basic NLP."""

from __future__ import annotations

from ..methods.nlp import (
    NaiveBayesClassifier,
    bag_of_words,
    extract_keywords,
    lexicon_sentiment,
    preprocess,
)
from .common import show_dataset

DEFAULT_SENTENCE = "Dosen menjelaskan materi dengan sangat jelas dan mudah dipahami."


def _show_stages(ui, result: dict) -> None:
    ui.table(
        ["Tahap", "Hasil"],
        [
            ["Teks asli", result["original"]],
            ["Case folding", result["case_folded"]],
            ["Tokenisasi", ", ".join(result["tokens"])],
            ["Stopword removal", ", ".join(result["without_stopwords"])],
            ["Stemming", ", ".join(result["stemmed"])],
        ],
    )
    ui.text(
        "Stopword removal membuang kata umum. Stemming mengubah kata berimbuhan ke bentuk dasar; "
        "pada bahasa Indonesia proses ini tidak selalu sempurna."
    )


def run(ui) -> None:
    ui.title("Demo: Basic Natural Language Processing", "Dari kalimat menjadi representasi")
    rows = show_dataset(
        ui,
        "education/student_feedback.csv",
        title="Data latih umpan balik",
        limit=6,
        columns=["text", "category", "sentiment"],
    )
    sentence = ui.ask("Masukkan kalimat umpan balik", DEFAULT_SENTENCE)
    if not sentence.strip():
        sentence = DEFAULT_SENTENCE
        ui.info("Input kosong, memakai kalimat contoh.")

    result = preprocess(sentence)
    ui.section("1. Preprocessing")
    _show_stages(ui, result)

    processed = result["processed"]
    vocabulary = sorted(set(processed))
    vector = bag_of_words(processed, vocabulary)
    ui.section("2. Representasi Bag of Words")
    ui.text(
        "Bag of Words menghitung frekuensi setiap kata tanpa memperhatikan urutan. "
        "Vektor inilah yang dapat dibaca model numerik."
    )
    ui.table(
        ["Kata", "Frekuensi"],
        [[token, int(count)] for token, count in zip(vocabulary, vector) if count > 0],
    )
    keywords = extract_keywords(sentence, top_n=5)
    ui.info("Kata kunci: " + ", ".join(f"{word} ({count})" for word, count in keywords))

    texts = [row["text"] for row in rows]
    sentiments = [row["sentiment"] for row in rows]
    categories = [row["category"] for row in rows]

    sentiment_model = NaiveBayesClassifier().fit(texts, sentiments)
    category_model = NaiveBayesClassifier().fit(texts, categories)
    sentiment_probs = sentiment_model.predict_proba(sentence)
    category_probs = category_model.predict_proba(sentence)
    explanation = sentiment_model.explain(sentence)

    ui.section("3. Klasifikasi Naive Bayes")
    ui.text(
        "Naive Bayes menghitung skor setiap kelas dari prior dan peluang kata. "
        "Softmax mengubah skor menjadi peluang yang jumlahnya 1."
    )
    ui.table(
        ["Tugas", "Kelas", "Peluang"],
        [
            *[["Sentimen", label, f"{probability:.3f}"] for label, probability in sorted(sentiment_probs.items(), key=lambda item: -item[1])],
            *[["Kategori", label, f"{probability:.3f}"] for label, probability in sorted(category_probs.items(), key=lambda item: -item[1])],
        ],
    )
    ui.kv(
        [
            ("Prediksi sentimen", explanation.label),
            ("Prediksi kategori", max(category_probs, key=category_probs.get)),
            ("Akurasi latih sentimen", f"{sentiment_model.accuracy(texts, sentiments):.3f}"),
            ("Akurasi latih kategori", f"{category_model.accuracy(texts, categories):.3f}"),
        ]
    )
    if explanation.top_tokens:
        ui.section("Token yang mendukung prediksi")
        ui.table(
            ["Token", "Kontribusi log"],
            [[token, f"{score:+.3f}"] for token, score in explanation.top_tokens],
        )
        ui.text(
            "Kontribusi positif berarti token lebih khas pada kelas prediksi dibanding kelas lain. "
            "Ini membantu menjelaskan mengapa model memilih kelas tersebut."
        )

    ui.section("4. Analisis sentimen berbasis leksikon")
    lexicon = lexicon_sentiment(sentence)
    ui.kv(
        [
            ("Kata positif", ", ".join(lexicon["positive_tokens"]) or "-"),
            ("Kata negatif", ", ".join(lexicon["negative_tokens"]) or "-"),
            ("Skor", f"{lexicon['score']:+d}"),
            ("Label", str(lexicon["label"])),
        ]
    )
    ui.text(
        "Leksikon adalah pendekatan sederhana: setiap kata positif/negatif dihitung. "
        "Ia cepat, tetapi tidak memahami konteks atau sarkasme seperti model yang lebih besar."
    )

    if ui.ask_yes_no("Coba kalimat lain?", False):
        run(ui)
