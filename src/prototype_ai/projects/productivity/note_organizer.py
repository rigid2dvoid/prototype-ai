"""Proyek 10: Intelligent Note Organizer."""

from __future__ import annotations

from ...demonstrations.common import (
    assign_text_cluster,
    mini_nb,
    mini_tfidf_clusters,
    show_dataset,
)
from ...methods.nlp import extract_keywords, preprocess

PROJECT = {
    "id": "note-organizer",
    "number": 10,
    "name": "Intelligent Note Organizer",
    "category": "Produktivitas",
    "summary": "Mengorganisasi catatan berdasarkan isi, topik, dan kategori secara otomatis.",
    "problem": (
        "Catatan pribadi bercampur antara materi kuliah, ide, tugas administrasi, dan progres proyek. "
        "Menandai kategori secara manual melelahkan, dan folder yang kaku membuat catatan sulit "
        "ditemukan kembali ketika dibutuhkan."
    ),
    "goal": (
        "Membangun prototipe yang mengekstrak kata kunci, memprediksi kategori catatan, dan "
        "mengelompokkan catatan berdasarkan kemiripan isi. Tujuannya mempermudah penelusuran dan "
        "menemukan hubungan antaride."
    ),
    "scenario": (
        "Dataset berisi 15 catatan dengan judul, isi, kategori, dan tag. Pengguna memasukkan catatan "
        "baru; sistem menampilkan kata kunci, prediksi kategori, dan cluster catatan terdekat."
    ),
    "data": {
        "dataset": "productivity/notes.csv",
        "description": "15 catatan pendek; empat kategori; teks berbahasa Indonesia.",
        "columns": "note_id, title, content, category, tags",
        "limitations": (
            "Data sedikit dan bergaya seragam. Catatan nyata sering memuat singkatan, gambar, dan "
            "konteks pribadi yang tidak tertangkap model teks dasar."
        ),
    },
    "input": [
        "Judul dan isi catatan.",
        "Dataset catatan berlabel untuk training.",
    ],
    "output": [
        "Token dan kata kunci catatan.",
        "Prediksi kategori dan peluangnya.",
        "Kelompok catatan yang mirip.",
    ],
    "methods": [
        {
            "id": "nlp",
            "reason": (
                "Catatan adalah teks bebas. Preprocessing dan ekstraksi kata kunci diperlukan untuk "
                "membuat isi dapat dibandingkan."
            ),
            "role": "Menghasilkan token, kata kunci, dan representasi teks.",
        },
        {
            "id": "clustering",
            "reason": (
                "Tidak semua hubungan antar catatan mengikuti kategori resmi. Clustering dapat "
                "menemukan topik yang muncul secara alami."
            ),
            "role": "Mengelompokkan catatan berdasarkan kemiripan TF-IDF.",
        },
        {
            "id": "supervised",
            "reason": (
                "Kategori catatan tersedia sebagai label, sehingga prediksi kategori dapat dipelajari "
                "sebagai klasifikasi teks."
            ),
            "role": "Memprediksi kategori catatan baru dan menjelaskan token pendukung.",
        },
    ],
    "relationships": [
        {
            "title": "NLP menyiapkan, dua model memakai hasilnya secara berbeda",
            "description": (
                "Preprocessing dan representasi teks dipakai bersama. Classifier memakai label "
                "kategori; clustering tidak. Keduanya tidak saling membutuhkan keluaran satu sama lain."
            ),
        },
        {
            "title": "Kategori dan topik dapat berbeda",
            "description": (
                "Catatan berlabel 'Ide' bisa memiliki topik yang mirip dengan catatan 'Proyek'. "
                "Classifier menjawab kategori yang diinginkan pengguna, sedangkan clustering "
                "menjawab kedekatan isi. Keduanya memberi sudut pandang berbeda untuk penataan."
            ),
        },
        {
            "title": "Kata kunci menghubungkan mesin dan pengguna",
            "description": (
                "Kata kunci dan token pendukung membuat hasil dapat diperiksa. Pengguna dapat "
                "menyetujui atau mengoreksi kategori, lalu catatan tersebut dapat menjadi data "
                "tambahan pada iterasi berikutnya."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan satu catatan, menampilkan preprocessing dan kata kunci, memprediksi "
        "kategori, lalu mencari cluster catatan yang paling mirip."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Intelligent Note Organizer: data",
        limit=8,
        columns=["title", "category", "tags"],
    )
    default_note = (
        "Ide membuat pengingat adaptif yang memakai riwayat kebiasaan dan waktu terbaik untuk belajar."
    )
    note = ui.ask("Masukkan isi catatan baru", default_note)
    if not note.strip():
        note = default_note
        ui.info("Input kosong, memakai contoh catatan.")

    stages = preprocess(note)
    ui.section("NLP: preprocessing")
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
        + ", ".join(f"{word} ({count})" for word, count in extract_keywords(note, 6))
    )

    documents = [f"{row['title']} {row['content']}" for row in rows]
    labels = [row["category"] for row in rows]
    mini_nb(
        ui,
        documents,
        labels,
        note,
        title="Supervised: kategori catatan",
    )

    prepared = mini_tfidf_clusters(
        ui,
        documents,
        [row["note_id"] for row in rows],
        k=3,
        title="Clustering: kelompok catatan",
    )
    cluster, similarity = assign_text_cluster(ui, prepared, note)
    member_ids = [
        rows[index]["note_id"]
        for index, label in enumerate(prepared["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(
        f"Catatan pada cluster terdekat: {', '.join(member_ids)} "
        f"(kemiripan rata-rata {similarity:.3f})."
    )
    ui.section("Membaca hasil")
    ui.bullet(
        [
            "Kata kunci menunjukkan istilah yang dianggap penting setelah stopword removal.",
            "Kategori prediksi berasal dari label historis; cluster berasal dari kemiripan isi.",
            "Catatan dengan kategori sama dapat berada di cluster berbeda.",
            "Gunakan hasil sebagai saran, lalu koreksi bila konteks pribadi tidak tertangkap teks.",
        ]
    )
