"""Proyek 3: Student Feedback Analyzer."""

from __future__ import annotations

from ...demonstrations.common import (
    assign_text_cluster,
    mini_nb,
    mini_tfidf_clusters,
    show_dataset,
)
from ...methods.nlp import preprocess

PROJECT = {
    "id": "student-feedback",
    "number": 3,
    "name": "Student Feedback Analyzer",
    "category": "Pendidikan",
    "summary": "Mengolah umpan balik mahasiswa, mengklasifikasikan kategori/sentimen, dan menemukan topik.",
    "problem": (
        "Umpan balik mahasiswa menumpuk dalam bentuk teks bebas. Membaca satu per satu memakan waktu "
        "dan sulit melihat pola. Pihak program studi juga perlu memisahkan keluhan fasilitas, masalah "
        "akademik, dan catatan pengajaran, serta mengetahui sentimen umum tanpa mengabaikan suara minoritas."
    ),
    "goal": (
        "Membangun prototipe yang membersihkan teks, mengklasifikasikan sentimen dan kategori, serta "
        "mengelompokkan umpan balik berdasarkan kemiripan isi. Tujuannya membantu prioritas tindak lanjut "
        "dan eksplorasi topik, bukan menggantikan pembacaan manusia."
    ),
    "scenario": (
        "Dataset berisi 24 kalimat umpan balik berbahasa Indonesia dengan label kategori dan sentimen. "
        "Pengguna memasukkan kalimat baru; sistem menampilkan setiap tahap preprocessing, prediksi "
        "Naive Bayes, dan cluster teks yang paling mirip."
    ),
    "data": {
        "dataset": "education/student_feedback.csv",
        "description": "24 kalimat pendek; kategori Pengajaran/Akademik/Fasilitas; sentimen positif/negatif/netral.",
        "columns": "feedback_id, text, category, sentiment",
        "limitations": (
            "Kalimat pendek dan sintetis; tidak mencakup sarkasme, bahasa campuran, atau konteks panjang. "
            "Label dibuat untuk demonstrasi, bukan hasil anotasi resmi."
        ),
    },
    "input": [
        "Teks umpan balik bebas.",
        "Dataset umpan balik historis beserta label untuk training.",
    ],
    "output": [
        "Tahap preprocessing: case folding, token, stopword, stem.",
        "Prediksi sentimen dan kategori beserta peluangnya.",
        "Kelompok topik umpan balik dan kata dominan tiap kelompok.",
        "Kata-kata yang mendukung prediksi.",
    ],
    "methods": [
        {
            "id": "nlp",
            "reason": (
                "Input berupa teks bebas yang tidak dapat langsung dihitung. Preprocessing dan "
                "representasi teks adalah langkah dasar untuk semua analisis berikutnya."
            ),
            "role": "Membersihkan teks dan mengubahnya menjadi token serta vektor yang dapat diproses.",
        },
        {
            "id": "supervised",
            "reason": (
                "Kategori dan sentimen tersedia sebagai label pada data historis, sehingga masalahnya "
                "cocok sebagai klasifikasi teks terawasi."
            ),
            "role": "Memprediksi sentimen dan kategori umpan balik baru, dengan penjelasan token pendukung.",
        },
        {
            "id": "clustering",
            "reason": (
                "Tidak semua pola topik sudah memiliki label. Clustering membantu menemukan kelompok "
                "umpan balik yang mirip dan topik yang mungkin belum tercakup label."
            ),
            "role": "Mengelompokkan dokumen berdasarkan TF-IDF untuk eksplorasi topik.",
        },
    ],
    "relationships": [
        {
            "title": "NLP sebagai fondasi representasi, bukan model prediksi",
            "description": (
                "Preprocessing dan TF-IDF/BoW menghasilkan representasi yang dipakai classifier dan "
                "clustering. Namun keduanya memakai representasi untuk tujuan berbeda: classifier "
                "memakai label, clustering tidak. Ini adalah hubungan berbagi representasi, bukan "
                "pipeline yang memaksa clustering menjadi input classifier."
            ),
        },
        {
            "title": "Klasifikasi dan clustering: jawaban yang saling melengkapi",
            "description": (
                "Klasifikasi menjawab 'termasuk kategori apa?' berdasarkan label yang sudah ada. "
                "Clustering menjawab 'dokumen mana yang mirip?' tanpa label. Hasil cluster dapat "
                "memunculkan topik baru yang tidak tertangkap kategori, sedangkan classifier memberi "
                "label yang konsisten untuk pelaporan."
            ),
        },
        {
            "title": "Penjelasan token menghubungkan model dan manusia",
            "description": (
                "Kontribusi token pada Naive Bayes membantu menjelaskan mengapa sebuah kalimat "
                "diklasifikasikan tertentu. Kata dominan cluster memberi konteks tambahan. Keduanya "
                "meningkatkan pemahaman tanpa mengubah fakta bahwa clustering dan klasifikasi adalah "
                "tugas terpisah."
            ),
        },
    ],
    "demo_note": (
        "Demo memakai satu kalimat baru, menampilkan preprocessing, prediksi sentimen/kategori, "
        "lalu mencari cluster teks yang paling mirip."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Student Feedback Analyzer: data",
        limit=8,
        columns=["text", "category", "sentiment"],
    )
    sentence = ui.ask(
        "Masukkan umpan balik yang ingin dianalisis",
        "Materi dosen sangat jelas tetapi jadwal tugas terlalu padat.",
    )
    if not sentence.strip():
        sentence = "Materi dosen sangat jelas tetapi jadwal tugas terlalu padat."
        ui.info("Input kosong, memakai contoh.")

    ui.section("NLP: preprocessing")
    stages = preprocess(sentence)
    ui.table(
        ["Tahap", "Hasil"],
        [
            ["Teks asli", stages["original"]],
            ["Case folding", stages["case_folded"]],
            ["Tokenisasi", ", ".join(stages["tokens"])],
            ["Tanpa stopword", ", ".join(stages["without_stopwords"])],
            ["Stemming", ", ".join(stages["stemmed"])],
        ],
    )
    ui.text(
        "Perhatikan kata negasi dan kata sifat yang tersisa. Pada analisis sentimen, pembuangan kata "
        "seperti 'tidak' dapat mengubah makna, sehingga daftar stopword perlu dirancang hati-hati."
    )

    mini_nb(
        ui,
        [row["text"] for row in rows],
        [row["sentiment"] for row in rows],
        sentence,
        title="Supervised: klasifikasi sentimen",
    )
    mini_nb(
        ui,
        [row["text"] for row in rows],
        [row["category"] for row in rows],
        sentence,
        title="Supervised: klasifikasi kategori",
    )

    prepared = mini_tfidf_clusters(
        ui,
        [row["text"] for row in rows],
        [row["feedback_id"] for row in rows],
        k=3,
        title="Clustering: kelompok topik umpan balik",
    )
    assign_text_cluster(ui, prepared, sentence)

    ui.section("Membaca hasil")
    ui.bullet(
        [
            "NLP menyiapkan teks; ia tidak menentukan sentimen atau topik.",
            "Classifier memakai label historis dan memberi prediksi untuk kalimat baru.",
            "Clustering tidak memakai label; ia menunjukkan dokumen yang mirip secara kata.",
            "Kalimat dengan sentimen campuran dapat memiliki peluang terbagi dan cluster yang tidak sempurna.",
        ]
    )
