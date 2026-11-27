"""Proyek 5: Academic Text Classifier."""

from __future__ import annotations

from ...demonstrations.common import (
    assign_text_cluster,
    mini_nb,
    mini_tfidf_clusters,
    show_dataset,
)
from ...methods.nlp import extract_keywords, preprocess

PROJECT = {
    "id": "academic-classifier",
    "number": 5,
    "name": "Academic Text Classifier",
    "category": "Pendidikan",
    "summary": "Mengklasifikasikan dokumen akademik dan menemukan kelompok topik dari judul serta abstrak.",
    "problem": (
        "Dokumen akademik seperti jurnal, skripsi, materi kuliah, dan proposal sering tersimpan dalam "
        "satu folder tanpa struktur yang konsisten. Mahasiswa dan dosen kesulitan menemukan dokumen "
        "yang relevan, terutama ketika metadata kategori tidak lengkap atau salah."
    ),
    "goal": (
        "Membangun prototipe yang memproses teks judul dan abstrak, memprediksi kategori dokumen, "
        "serta mengelompokkan dokumen berdasarkan kemiripan isi. Hasilnya membantu penataan pustaka "
        "dan eksplorasi topik."
    ),
    "scenario": (
        "Dataset berisi 12 dokumen dengan judul, abstrak, dan kategori. Pengguna memasukkan abstrak "
        "baru atau memakai contoh; sistem menampilkan token penting, prediksi kategori, dan cluster "
        "dokumen yang paling mirip."
    ),
    "data": {
        "dataset": "education/academic_documents.csv",
        "description": "12 dokumen; empat kategori; teks pendek berbahasa Indonesia.",
        "columns": "doc_id, title, abstract, category",
        "limitations": (
            "Jumlah dokumen sangat kecil dan gaya penulisannya seragam. Klasifikasi teks nyata "
            "memerlukan ribuan dokumen, validasi silang, dan penanganan istilah domain."
        ),
    },
    "input": [
        "Judul dan abstrak dokumen.",
        "Dataset dokumen berlabel untuk training.",
    ],
    "output": [
        "Token dan kata kunci setelah preprocessing.",
        "Prediksi kategori dokumen beserta peluangnya.",
        "Kelompok dokumen dan kata dominan tiap kelompok.",
    ],
    "methods": [
        {
            "id": "nlp",
            "reason": (
                "Dokumen berbentuk teks tidak terstruktur. Preprocessing dan pembobotan kata "
                "diperlukan sebelum klasifikasi atau clustering."
            ),
            "role": "Mengubah judul/abstrak menjadi token, kata kunci, dan vektor TF-IDF.",
        },
        {
            "id": "supervised",
            "reason": (
                "Kategori dokumen tersedia sebagai label, sehingga prediksi kategori adalah masalah "
                "klasifikasi teks terawasi."
            ),
            "role": "Memprediksi kategori dokumen baru dan menunjukkan kata yang mendukung prediksi.",
        },
        {
            "id": "clustering",
            "reason": (
                "Dokumen juga dapat dikelompokkan tanpa label untuk melihat topik yang muncul secara "
                "alamiah, termasuk pola yang tidak tercakup kategori resmi."
            ),
            "role": "Mengelompokkan dokumen berdasarkan kemiripan TF-IDF.",
        },
    ],
    "relationships": [
        {
            "title": "Representasi teks dipakai bersama, tujuan berbeda",
            "description": (
                "NLP menghasilkan token dan vektor yang dipakai classifier dan clustering. Namun "
                "classifier belajar dari label kategori, sedangkan clustering tidak. Keduanya dapat "
                "berjalan mandiri setelah representasi tersedia."
            ),
        },
        {
            "title": "Kategori resmi vs topik yang ditemukan",
            "description": (
                "Classifier memetakan dokumen ke kategori yang sudah ditentukan. Clustering dapat "
                "menemukan kelompok yang tidak sama dengan kategori, misalnya dokumen tentang "
                "clustering yang tersebar di Jurnal dan Skripsi. Perbedaan ini berguna untuk audit "
                "skema kategori."
            ),
        },
        {
            "title": "Kata kunci sebagai jembatan interpretasi",
            "description": (
                "Kata kunci hasil NLP dan kata dominan cluster membantu manusia memeriksa apakah "
                "prediksi dan pengelompokan masuk akal. Mereka tidak mengubah algoritma, tetapi "
                "membuat hasil dapat ditelusuri."
            ),
        },
    ],
    "demo_note": (
        "Demo memakai satu abstrak baru, menampilkan preprocessing, prediksi kategori, kata pendukung, "
        "dan cluster dokumen terdekat."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Academic Text Classifier: data",
        limit=8,
        columns=["title", "category"],
    )
    default_text = (
        "Penelitian ini mengelompokkan dokumen akademik menggunakan TF-IDF dan naive Bayes. "
        "Evaluasi dilakukan pada empat kategori dokumen."
    )
    text = ui.ask("Masukkan judul/abstrak dokumen", default_text)
    if not text.strip():
        text = default_text
        ui.info("Input kosong, memakai contoh abstrak.")

    stages = preprocess(text)
    ui.section("NLP: preprocessing dan kata kunci")
    ui.table(
        ["Tahap", "Hasil"],
        [
            ["Token", ", ".join(stages["tokens"])],
            ["Tanpa stopword", ", ".join(stages["without_stopwords"])],
            ["Stemming", ", ".join(stages["stemmed"])],
        ],
    )
    ui.info(
        "Kata kunci: "
        + ", ".join(f"{word} ({count})" for word, count in extract_keywords(text, 6))
    )
    ui.text(
        "Kata kunci membantu manusia membaca representasi, tetapi model tetap memakai seluruh "
        "vektor frekuensi, bukan hanya daftar kata kunci ini."
    )

    documents = [f"{row['title']} {row['abstract']}" for row in rows]
    labels = [row["category"] for row in rows]
    mini_nb(
        ui,
        documents,
        labels,
        text,
        title="Supervised: klasifikasi kategori dokumen",
    )

    prepared = mini_tfidf_clusters(
        ui,
        documents,
        [row["doc_id"] for row in rows],
        k=3,
        title="Clustering: kelompok topik dokumen",
    )
    cluster, similarity = assign_text_cluster(ui, prepared, text)
    member_ids = [
        rows[index]["doc_id"]
        for index, label in enumerate(prepared["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(
        "Dokumen pada cluster terdekat: "
        + ", ".join(member_ids)
        + f". Kemiripan rata-rata {similarity:.3f}."
    )

    ui.section("Membaca hasil")
    ui.bullet(
        [
            "Kategori prediksi berasal dari label historis; cluster berasal dari kemiripan kata.",
            "Dokumen dengan kategori sama bisa berada di cluster berbeda jika isinya berbeda.",
            "Dokumen dengan topik sama bisa memiliki kategori berbeda; ini justru informasi berguna.",
            "Validasi manual tetap diperlukan karena dataset hanya 12 dokumen.",
        ]
    )
