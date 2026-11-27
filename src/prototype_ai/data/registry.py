"""Registry dataset: deskripsi, kolom, dan proyek/metode yang memakainya.

Registry ini menjadi sumber tunggal untuk Dataset Explorer di TUI, dokumentasi,
dan pengujian kelengkapan data.
"""

from __future__ import annotations

from typing import Any

DATASETS: list[dict[str, Any]] = [
    {
        "id": "student_performance",
        "path": "education/student_performance.csv",
        "title": "Performa Mahasiswa",
        "category": "Pendidikan",
        "description": (
            "Data sintetis 24 mahasiswa dengan jam belajar, kehadiran, nilai awal, "
            "jam tidur, nilai akhir, dan status lulus. Dipakai untuk klasifikasi, "
            "pohon keputusan, dan profiling cluster."
        ),
        "columns": [
            ("student_id", "ID mahasiswa"),
            ("study_hours", "Jam belajar per minggu"),
            ("attendance", "Persentase kehadiran (0-100)"),
            ("prior_score", "Nilai assessment sebelumnya (0-100)"),
            ("sleep_hours", "Rata-rata jam tidur per hari"),
            ("final_score", "Nilai akhir (0-100)"),
            ("passed", "Label kelulusan: 1 lulus, 0 tidak"),
        ],
        "used_by": [
            "Proyek 1: Student Performance Analyzer",
            "Materi Supervised Learning (demo klasifikasi)",
            "Materi Decision Tree (demo alternatif)",
        ],
    },
    {
        "id": "adaptive_learning",
        "path": "education/adaptive_learning.csv",
        "title": "Sesi Pembelajaran Adaptif",
        "category": "Pendidikan",
        "description": (
            "20 sesi latihan dengan akurasi kuis, waktu respons, penggunaan hint, "
            "tingkat kesulitan, dan kenaikan skor berikutnya. Cocok untuk regresi "
            "dan perancangan kebijakan kesulitan."
        ),
        "columns": [
            ("session_id", "ID sesi"),
            ("student_id", "ID mahasiswa"),
            ("quiz_accuracy", "Akurasi kuis (%)"),
            ("response_time_sec", "Waktu respons rata-rata (detik)"),
            ("hint_usage", "Jumlah hint yang dipakai"),
            ("difficulty_level", "Tingkat kesulitan 1-3"),
            ("next_score_gain", "Kenaikan skor pada sesi berikutnya"),
        ],
        "used_by": ["Proyek 2: Adaptive Learning System"],
    },
    {
        "id": "student_feedback",
        "path": "education/student_feedback.csv",
        "title": "Umpan Balik Mahasiswa",
        "category": "Pendidikan",
        "description": (
            "24 kalimat umpan balik berbahasa Indonesia beserta kategori "
            "(Pengajaran, Akademik, Fasilitas) dan sentimen. Menjadi data latih "
            "NLP, klasifikasi, dan clustering teks."
        ),
        "columns": [
            ("feedback_id", "ID umpan balik"),
            ("text", "Isi umpan balik"),
            ("category", "Kategori: Pengajaran/Akademik/Fasilitas"),
            ("sentiment", "Sentimen: positif/negatif/netral"),
        ],
        "used_by": [
            "Proyek 3: Student Feedback Analyzer",
            "Materi Basic NLP (demo klasifikasi & sentimen)",
        ],
    },
    {
        "id": "quiz_recommendation",
        "path": "education/quiz_recommendation.csv",
        "title": "Riwayat Latihan Soal",
        "category": "Pendidikan",
        "description": (
            "30 percobaan soal dengan topik, tingkat kesulitan, kebenaran jawaban, "
            "waktu pengerjaan, dan akurasi sebelumnya. Dipakai untuk memprediksi "
            "peluang benar dan merekomendasikan kesulitan."
        ),
        "columns": [
            ("attempt_id", "ID percobaan"),
            ("student_id", "ID mahasiswa"),
            ("topic", "Topik soal"),
            ("difficulty", "Kesulitan: mudah/sedang/sulit"),
            ("correct", "1 jika benar, 0 jika salah"),
            ("time_sec", "Waktu pengerjaan (detik)"),
            ("prior_accuracy", "Akurasi mahasiswa sebelum percobaan (%)"),
        ],
        "used_by": ["Proyek 4: Intelligent Quiz Recommendation"],
    },
    {
        "id": "academic_documents",
        "path": "education/academic_documents.csv",
        "title": "Dokumen Akademik",
        "category": "Pendidikan",
        "description": (
            "12 judul dan abstrak dokumen akademik dengan empat kategori: Jurnal, "
            "Skripsi, Materi Kuliah, dan Proposal. Dipakai untuk klasifikasi teks "
            "dan penemuan topik."
        ),
        "columns": [
            ("doc_id", "ID dokumen"),
            ("title", "Judul dokumen"),
            ("abstract", "Ringkasan isi dokumen"),
            ("category", "Kategori dokumen"),
        ],
        "used_by": ["Proyek 5: Academic Text Classifier"],
    },
    {
        "id": "vocabulary_progress",
        "path": "education/vocabulary_progress.csv",
        "title": "Progres Kosakata",
        "category": "Pendidikan",
        "description": (
            "20 kata bahasa Inggris dengan skor penguasaan, jumlah percobaan, "
            "akurasi, jeda sejak review terakhir, dan status ingat. Dipakai untuk "
            "prediksi recall, pengelompokan kata, dan penjadwalan review."
        ),
        "columns": [
            ("word_id", "ID kata"),
            ("word", "Kata yang dipelajari"),
            ("mastery_score", "Skor penguasaan (0-100)"),
            ("attempts", "Jumlah percobaan"),
            ("correct_rate", "Rasio jawaban benar (0-1)"),
            ("days_since_review", "Hari sejak review terakhir"),
            ("recalled", "1 jika masih diingat, 0 jika lupa"),
        ],
        "used_by": ["Proyek 6: Vocabulary Learning Assistant"],
    },
    {
        "id": "task_prioritization",
        "path": "productivity/task_prioritization.csv",
        "title": "Daftar Tugas",
        "category": "Produktivitas",
        "description": (
            "20 tugas dengan urgensi, dampak, estimasi usaha, tenggat, dan label "
            "prioritas. Menjadi data untuk aturan fuzzy, prediksi label, dan "
            "pengelompokan karakteristik tugas."
        ),
        "columns": [
            ("task_id", "ID tugas"),
            ("task", "Nama tugas"),
            ("urgency", "Urgensi (0-10)"),
            ("impact", "Dampak (0-10)"),
            ("effort_hours", "Estimasi usaha (jam)"),
            ("deadline_days", "Sisa hari menuju tenggat"),
            ("priority_label", "Label prioritas: Tinggi/Sedang/Rendah"),
        ],
        "used_by": ["Proyek 7: Intelligent Task Prioritization"],
    },
    {
        "id": "productivity_activity",
        "path": "productivity/productivity_activity.csv",
        "title": "Aktivitas Harian",
        "category": "Produktivitas",
        "description": (
            "21 hari catatan jam kerja fokus, rapat, interupsi, tidur, tugas selesai, "
            "dan skor fokus. Dipakai untuk profiling hari dan regresi skor fokus."
        ),
        "columns": [
            ("day", "Nomor hari pengamatan"),
            ("deep_work_hours", "Jam kerja mendalam"),
            ("meetings_hours", "Jam rapat"),
            ("interruptions", "Jumlah interupsi"),
            ("sleep_hours", "Jam tidur"),
            ("tasks_done", "Jumlah tugas selesai"),
            ("focus_score", "Skor fokus (0-100)"),
        ],
        "used_by": ["Proyek 8: Personal Productivity Analyzer"],
    },
    {
        "id": "schedule_assistant",
        "path": "productivity/schedule_assistant.csv",
        "title": "Riwayat Slot Jadwal",
        "category": "Produktivitas",
        "description": (
            "20 slot jadwal dengan hari, jam mulai, jenis tugas, durasi, tingkat "
            "energi, tenggat, dan status selesai. Dipakai untuk menilai kelayakan "
            "slot dan memprediksi penyelesaian."
        ),
        "columns": [
            ("slot_id", "ID slot"),
            ("day", "Hari"),
            ("start_hour", "Jam mulai (0-23)"),
            ("task_type", "Jenis kegiatan"),
            ("duration_hours", "Durasi (jam)"),
            ("energy_level", "Energi saat slot (1-10)"),
            ("deadline_days", "Sisa hari menuju tenggat"),
            ("completed", "1 jika kegiatan selesai"),
        ],
        "used_by": ["Proyek 9: Smart Schedule Assistant"],
    },
    {
        "id": "notes",
        "path": "productivity/notes.csv",
        "title": "Catatan Pribadi",
        "category": "Produktivitas",
        "description": (
            "15 catatan dengan judul, isi, kategori, dan tag. Menjadi bahan "
            "preprocessing teks, klasifikasi kategori, dan pengelompokan catatan."
        ),
        "columns": [
            ("note_id", "ID catatan"),
            ("title", "Judul catatan"),
            ("content", "Isi catatan"),
            ("category", "Kategori: Kuliah/Proyek/Ide/Administrasi"),
            ("tags", "Tag dipisahkan koma"),
        ],
        "used_by": ["Proyek 10: Intelligent Note Organizer"],
    },
    {
        "id": "habit_tracking",
        "path": "productivity/habit_tracking.csv",
        "title": "Pelacakan Kebiasaan",
        "category": "Produktivitas",
        "description": (
            "30 catatan harian untuk tiga kebiasaan, berisi status selesai, streak, "
            "pemakaian pengingat, jam tidur, dan beban kerja. Dipakai untuk prediksi "
            "kepatuhan dan eksplorasi kebijakan pengingat."
        ),
        "columns": [
            ("date", "Tanggal"),
            ("habit", "Nama kebiasaan"),
            ("completed", "1 jika kebiasaan dilakukan"),
            ("streak", "Panjang streak saat itu"),
            ("reminder_used", "1 jika pengingat dipakai"),
            ("sleep_hours", "Jam tidur"),
            ("workload", "Beban kerja (1-10)"),
        ],
        "used_by": ["Proyek 11: Personal Habit Analyzer"],
    },
    {
        "id": "expenses",
        "path": "productivity/expenses.csv",
        "title": "Pengeluaran Harian",
        "category": "Produktivitas",
        "description": (
            "30 transaksi dengan tanggal, kategori, nominal, status kebutuhan pokok, "
            "dan metode pembayaran. Dipakai untuk analisis pola, clustering, dan "
            "penilaian status anggaran."
        ),
        "columns": [
            ("expense_id", "ID transaksi"),
            ("date", "Tanggal transaksi"),
            ("category", "Kategori pengeluaran"),
            ("amount", "Nominal dalam rupiah"),
            ("essential", "1 jika kebutuhan pokok"),
            ("payment_method", "Metode pembayaran"),
        ],
        "used_by": ["Proyek 12: Smart Expense Planner"],
    },
    {
        "id": "decision_tree_sample",
        "path": "methods/decision_tree_sample.csv",
        "title": "Sampel Pohon Keputusan",
        "category": "Dataset Metode",
        "description": (
            "12 baris data kecil dengan dua fitur dan label biner untuk memperlihatkan "
            "perhitungan Gini/Entropy dan pemilihan split."
        ),
        "columns": [
            ("study_hours", "Jam belajar"),
            ("attendance", "Kehadiran (%)"),
            ("passed", "Label: 1 lulus, 0 tidak"),
        ],
        "used_by": ["Materi Decision Tree"],
    },
    {
        "id": "clustering_students",
        "path": "methods/clustering_students.csv",
        "title": "Titik Data Clustering",
        "category": "Dataset Metode",
        "description": (
            "18 titik dua dimensi (jam belajar dan kehadiran) yang membentuk tiga "
            "kelompok alami. Dipakai untuk memperlihatkan iterasi K-Means dan jarak "
            "ke centroid."
        ),
        "columns": [
            ("student", "Label titik"),
            ("study_hours", "Jam belajar"),
            ("attendance", "Kehadiran (%)"),
        ],
        "used_by": ["Materi Unsupervised Learning / Clustering"],
    },
    {
        "id": "neural_network_xor",
        "path": "methods/neural_network_xor.csv",
        "title": "Dataset XOR",
        "category": "Dataset Metode",
        "description": (
            "Empat pasangan input biner dan label XOR. Dataset klasik untuk "
            "menunjukkan bahwa satu neuron linear tidak cukup dan hidden layer "
            "memisahkan pola non-linear."
        ),
        "columns": [
            ("x1", "Input pertama (0/1)"),
            ("x2", "Input kedua (0/1)"),
            ("label", "Hasil XOR"),
        ],
        "used_by": ["Materi Basic Neural Network"],
    },
    {
        "id": "q_learning_grid",
        "path": "methods/q_learning_grid.json",
        "title": "Grid World Q-Learning",
        "category": "Dataset Metode",
        "description": (
            "Konfigurasi lingkungan grid 5x5 berisi posisi awal, tujuan, rintangan, "
            "jebakan, dan nilai reward. Agen belajar memilih empat aksi."
        ),
        "columns": [
            ("rows/cols", "Ukuran grid"),
            ("start", "Posisi awal [baris, kolom]"),
            ("goal", "Posisi tujuan"),
            ("obstacles", "Daftar sel rintangan"),
            ("traps", "Daftar sel jebakan"),
            ("step_reward", "Reward setiap langkah"),
        ],
        "used_by": ["Materi Reinforcement Learning / Q-Learning"],
    },
]


def all_datasets() -> list[dict[str, Any]]:
    return list(DATASETS)


def get_dataset(dataset_id: str) -> dict[str, Any]:
    for dataset in DATASETS:
        if dataset["id"] == dataset_id:
            return dataset
    raise KeyError(f"Dataset tidak terdaftar: {dataset_id}")


def datasets_by_category() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for dataset in DATASETS:
        grouped.setdefault(dataset["category"], []).append(dataset)
    return grouped
