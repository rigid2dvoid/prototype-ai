# Dataset `prototype-ai`

Semua dataset di folder ini **sintetis** dan dibuat khusus untuk pembelajaran.
Tidak ada data pribadi, data mahasiswa nyata, atau data transaksi nyata. Nilainya
dirancang kecil agar mudah dibaca, dihitung ulang, dan diverifikasi secara manual.

Folder ini adalah sumber data tunggal aplikasi. Aplikasi membacanya secara
langsung (tanpa menyalin ke dalam kode), sehingga Anda dapat:

1. membuka file dengan editor teks, LibreOffice, atau spreadsheet;
2. mengubah nilai dan menjalankan ulang demonstrasi;
3. menelusuri kolom mana yang dipakai oleh proyek atau metode tertentu;
4. memeriksa perhitungan algoritma dengan angka yang tampil di layar.

Jika aplikasi dijalankan dari luar akar repositori, arahkan folder dataset:

```bash
export PROTOTYPE_AI_DATASETS=/path/ke/prototype-ai/datasets
prototype-ai
```

Di dalam aplikasi, buka menu **Dataset Explorer** untuk melihat daftar dataset,
contoh baris, deskripsi kolom, dan lokasi filenya.

## Struktur folder

```text
datasets/
├── README.md
├── education/          # data proyek pendidikan
├── productivity/       # data proyek produktivitas
└── methods/            # data kecil khusus demonstrasi metode
```

## Ringkasan dataset proyek

| Dataset | Baris | Kategori | Dipakai oleh |
|---|---:|---|---|
| `education/student_performance.csv` | 24 | Pendidikan | Student Performance Analyzer, Supervised Learning, Decision Tree |
| `education/adaptive_learning.csv` | 20 | Pendidikan | Adaptive Learning System |
| `education/student_feedback.csv` | 24 | Pendidikan | Student Feedback Analyzer, Basic NLP |
| `education/quiz_recommendation.csv` | 30 | Pendidikan | Intelligent Quiz Recommendation |
| `education/academic_documents.csv` | 12 | Pendidikan | Academic Text Classifier |
| `education/vocabulary_progress.csv` | 20 | Pendidikan | Vocabulary Learning Assistant |
| `productivity/task_prioritization.csv` | 20 | Produktivitas | Intelligent Task Prioritization |
| `productivity/productivity_activity.csv` | 21 | Produktivitas | Personal Productivity Analyzer |
| `productivity/schedule_assistant.csv` | 20 | Produktivitas | Smart Schedule Assistant |
| `productivity/notes.csv` | 15 | Produktivitas | Intelligent Note Organizer |
| `productivity/habit_tracking.csv` | 30 | Produktivitas | Personal Habit Analyzer |
| `productivity/expenses.csv` | 30 | Produktivitas | Smart Expense Planner |

## Dataset khusus metode

| Dataset | Isi | Dipakai oleh |
|---|---|---|
| `methods/decision_tree_sample.csv` | 12 baris, 2 fitur numerik, label biner | Decision Tree |
| `methods/clustering_students.csv` | 18 titik 2D dengan tiga kelompok alami | Clustering / K-Means |
| `methods/neural_network_xor.csv` | 4 baris tabel kebenaran XOR | Basic Neural Network |
| `methods/q_learning_grid.json` | Konfigurasi grid 5x5, reward, rintangan | Q-Learning |

## Cara menelusuri

- **Dari CLI:** menu utama → `Dataset Explorer` → pilih dataset. Aplikasi
  menampilkan path, kategori, deskripsi, kolom, dan beberapa baris pertama.
- **Dari kode:** `prototype_ai.data.registry.DATASETS` memuat metadata setiap
  dataset; `prototype_ai.data.loader.load_csv()` membacanya.
- **Dari demonstrasi:** setiap demo menampilkan nama dataset yang dipakai dan
  beberapa baris data sebelum proses algoritma dimulai.

## Catatan kualitas data

Dataset sengaja kecil dan memiliki pola yang cukup jelas agar konsep algoritma
terlihat. Karena itu, akurasi model pada dataset ini **tidak boleh** dianggap
sebagai ukuran performa dunia nyata. Tujuannya adalah memahami mekanisme, bukan
membuat klaim ilmiah.
