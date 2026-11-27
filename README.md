# prototype-ai

**AI Project Explorer & Learning Library** — aplikasi CLI berbahasa Python untuk
menjelajahi ide proyek AI, mempelajari tujuh metode dasar, dan menjalankan
demonstrasi interaktif yang menampilkan proses algoritma langkah demi langkah.

Aplikasi ini adalah **platform pembelajaran**, bukan sistem AI produksi dan bukan
kumpulan dua belas aplikasi terpisah. Setiap proyek cukup menjadi rancangan
contoh beserta demonstrasi terarah. Prioritasnya adalah pemahaman konsep,
bukan mengejar akurasi atau kompleksitas implementasi.

---

## Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Fitur Utama](#fitur-utama)
- [Teknologi](#teknologi)
- [Persyaratan](#persyaratan)
- [Instalasi](#instalasi)
- [Menjalankan Aplikasi](#menjalankan-aplikasi)
- [Navigasi CLI](#navigasi-cli)
- [AI Method Library](#ai-method-library)
- [Project Catalog](#project-catalog)
- [Dataset](#dataset)
- [Demonstrasi Interaktif](#demonstrasi-interaktif)
- [Struktur Direktori](#struktur-direktori)
- [Pengujian](#pengujian)
- [Catatan Implementasi](#catatan-implementasi)
- [Batasan](#batasan)
- [Lisensi](#lisensi)

---

## Gambaran Umum

`prototype-ai` memiliki dua bagian utama:

1. **Project Catalog** — dua belas contoh proyek AI di bidang pendidikan dan
   produktivitas. Setiap proyek memuat permasalahan, tujuan, skenario data,
   input/output, tiga metode yang dipilih beserta alasannya, peran masing-masing
   metode, hubungan antarmetode, dan demonstrasi.
2. **AI Method Library** — tujuh materi metode AI yang dapat dipelajari secara
   mandiri tanpa harus memilih proyek lebih dahulu. Setiap materi memiliki
   struktur pembelajaran yang konsisten dan demonstrasi interaktif.

Sebagai pendukung, tersedia **Dataset Explorer** untuk menelusuri dataset
sintetis di folder [`datasets/`](datasets/) beserta deskripsi kolom dan proyek
yang memakainya.

Tujuan pembelajaran:

- memahami **mengapa** suatu metode dipilih, bukan hanya namanya;
- melihat **bagaimana** algoritma menghasilkan output;
- membandingkan metode yang menangani bagian masalah berbeda;
- bereksperimen dengan parameter dan data kecil yang dapat diverifikasi manual.

---

## Fitur Utama

- Antarmuka terminal sederhana dan konsisten; selalu bisa kembali ke menu sebelumnya.
- Dua belas proyek dengan penjelasan teknis hubungan antarmetode (bukan pipeline palsu).
- Tujuh materi metode AI dengan pengertian, intuisi, istilah, langkah kerja,
  contoh, kelebihan/keterbatasan, kapan digunakan, dan proses internal.
- Demonstrasi interaktif untuk setiap metode dan setiap proyek.
- Perhitungan algoritma ditulis eksplisit dengan Python/NumPy: regresi logistik,
  regresi linear, pohon keputusan, neural network, K-Means, Q-Learning, fuzzy
  Mamdani, dan NLP dasar.
- Dataset kecil dan sintetis di folder khusus yang dapat dibuka/diedit.
- Penanganan input tidak valid tanpa menghentikan aplikasi.
- Tampilan Rich dengan fallback teks polos (`--plain`).
- Pengujian Pytest untuk katalog, algoritma, demonstrasi, dan navigasi.

---

## Teknologi

| Komponen | Keterangan |
|---|---|
| Bahasa | Python 3.10+ |
| Numerik | NumPy |
| Tampilan terminal | Rich (opsional; fallback teks polos tersedia) |
| Pengujian | Pytest |
| Konfigurasi | `pyproject.toml` (setuptools) |
| Data | CSV/JSON lokal di folder `datasets/` |

Scikit-learn dan Pandas **tidak wajib**. Implementasi algoritma utama sengaja
ditulis langsung agar proses internalnya dapat dipelajari dan ditampilkan.

---

## Persyaratan

- Python 3.10 atau lebih baru.
- Terminal yang mendukung UTF-8 (disarankan).
- Tidak memerlukan koneksi internet setelah dependensi terpasang.

---

## Instalasi

Jalankan dari akar repositori `prototype-ai/`:

```bash
# 1. Buat virtual environment (disarankan)
python3 -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# 2. Instal aplikasi dalam mode editable
pip install -e .

# 3. Opsional: instal dependensi pengujian
pip install -e ".[dev]"
```

Alternatif dengan [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Instalasi editable disarankan karena perubahan pada dataset di folder `datasets/`
langsung terbaca. Instalasi non-editable (`pip install .`) juga didukung: berkas
dataset disertakan ke `share/prototype-ai/datasets` saat paket dipasang.

---

## Menjalankan Aplikasi

Setelah instalasi:

```bash
prototype-ai
```

Selama pengembangan, aplikasi juga dapat dijalankan tanpa instalasi:

```bash
PYTHONPATH=src python -m prototype_ai
# atau, jika sudah `pip install -e .`:
python -m prototype_ai
```

Opsi tambahan:

```bash
prototype-ai --plain      # teks polos, tanpa warna/tabel Rich
prototype-ai --version    # menampilkan versi
```

Jika aplikasi dijalankan dari luar akar repositori, arahkan folder dataset:

```bash
export PROTOTYPE_AI_DATASETS=/path/ke/prototype-ai/datasets
prototype-ai
```

---

## Navigasi CLI

Menu utama:

```text
==============================================================
                        PROTOTYPE-AI
              AI Project Explorer & Learning Library
==============================================================

[1] Project Catalog
[2] AI Method Library
[3] Dataset Explorer
[4] About
[0] Exit
```

Alur umum:

```text
Menu utama
├── Project Catalog
│   ├── kategori Pendidikan (6 proyek)
│   ├── kategori Produktivitas (6 proyek)
│   └── detail proyek
│       ├── [1..3] alasan & peran metode
│       ├── [4] hubungan antarmetode
│       ├── [5] demonstrasi interaktif
│       ├── [6] lihat dataset
│       └── [0] kembali
├── AI Method Library
│   └── detail metode
│       ├── [1] pengertian & intuisi
│       ├── [2] permasalahan & istilah
│       ├── [3] cara kerja & contoh
│       ├── [4] kelebihan, keterbatasan, kapan digunakan
│       ├── [5] proses internal algoritma
│       ├── [6] demonstrasi interaktif
│       └── [0] kembali
├── Dataset Explorer
│   └── detail dataset: path, kolom, contoh baris, dipakai oleh
└── About
```

Input tidak valid (misalnya memilih nomor yang tidak ada atau mengetik teks pada
input angka) akan menampilkan peringatan dan meminta ulang, tanpa menghentikan
aplikasi. `Ctrl+C` dan akhir input ditangani dengan aman.

---

## AI Method Library

Ketujuh materi dapat dibuka mandiri:

1. **Supervised Learning** — features/labels, training/testing, klasifikasi,
   regresi, loss, gradient descent, confusion matrix, precision/recall/F1,
   MSE/RMSE/R².
2. **Decision Tree** — root/decision/leaf, Gini, Entropy, Information Gain,
   pembentukan pohon, jalur keputusan, feature importance.
3. **Basic Neural Network** — neuron, layer, bobot/bias, aktivasi, forward
   propagation, loss, backpropagation, pengaruh perubahan bobot.
4. **Unsupervised Learning / Clustering** — supervised vs unsupervised, jarak,
   centroid, iterasi K-Means, inertia, silhouette, pemilihan `k`.
5. **Reinforcement Learning / Q-Learning** — agent, environment, state, action,
   reward, policy, Q-Table, alpha, gamma, epsilon, eksplorasi/eksploitasi.
6. **Fuzzy Logic** — crisp/fuzzy, himpunan dan fungsi keanggotaan, fuzzifikasi,
   rule base, inferensi Mamdani, agregasi, defuzzifikasi centroid.
7. **Basic NLP** — case folding, tokenisasi, stopword removal, stemming,
   Bag of Words, TF-IDF, Naive Bayes, analisis sentimen leksikon.

Setiap materi memiliki halaman demonstrasi interaktif sendiri. Pengguna dapat
mengubah parameter (jumlah cluster, episode, learning rate, kedalaman pohon,
kalimat masukan, dan sebagainya) lalu mengamati perubahan hasil.

---

## Project Catalog

### Pendidikan

| No | Proyek | Metode |
|---:|---|---|
| 1 | Student Performance Analyzer | Supervised Learning, Decision Tree, Clustering |
| 2 | Adaptive Learning System | Supervised Learning, Fuzzy Logic, Q-Learning |
| 3 | Student Feedback Analyzer | Basic NLP, Supervised Learning, Clustering |
| 4 | Intelligent Quiz Recommendation | Supervised Learning, Clustering, Fuzzy Logic |
| 5 | Academic Text Classifier | Basic NLP, Supervised Learning, Clustering |
| 6 | Vocabulary Learning Assistant | Supervised Learning, Clustering, Q-Learning |

### Produktivitas

| No | Proyek | Metode |
|---:|---|---|
| 7 | Intelligent Task Prioritization | Fuzzy Logic, Supervised Learning, Clustering |
| 8 | Personal Productivity Analyzer | Clustering, Supervised Learning, Fuzzy Logic |
| 9 | Smart Schedule Assistant | Fuzzy Logic, Supervised Learning, Q-Learning |
| 10 | Intelligent Note Organizer | Basic NLP, Clustering, Supervised Learning |
| 11 | Personal Habit Analyzer | Supervised Learning, Clustering, Q-Learning |
| 12 | Smart Expense Planner | Supervised Learning, Clustering, Fuzzy Logic |

Setiap proyek menjelaskan:

- latar belakang/permasalahan, tujuan, skenario, dan gambaran data;
- input yang dibutuhkan dan output yang dihasilkan;
- alasan pemilihan **setiap** metode serta perannya;
- hubungan antarmetode secara teknis: saling melengkapi, tugas berbeda,
  pendekatan alternatif, atau menangani bagian masalah yang berbeda;
- demonstrasi yang memakai dataset proyek tersebut.

Proyek **tidak** dipaksa menjadi satu pipeline berurutan. Sebagai contoh, pada
Student Performance Analyzer, pohon keputusan dan regresi logistik adalah dua
pendekatan alternatif untuk prediksi yang sama, sedangkan clustering menangani
tugas profiling kelompok yang berbeda.

---

## Dataset

Seluruh data bersifat **sintetis** dan dibuat khusus untuk pembelajaran. Tidak
ada data pribadi atau data nyata. Dataset disimpan di folder khusus:

```text
datasets/
├── README.md
├── education/       # 6 dataset proyek pendidikan
├── productivity/    # 6 dataset proyek produktivitas
└── methods/         # 4 dataset kecil untuk demonstrasi metode
```

Dataset dapat ditelusuri melalui:

- menu **Dataset Explorer** di aplikasi (path, kolom, contoh baris, pemakai);
- file CSV/JSON langsung di folder `datasets/`;
- [`datasets/README.md`](datasets/README.md) yang memuat ringkasan semua dataset;
- registry `src/prototype_ai/data/registry.py` untuk metadata kolom dan pemakai.

Contoh dataset:

| File | Isi | Dipakai oleh |
|---|---|---|
| `education/student_performance.csv` | 24 mahasiswa, fitur akademik, label lulus | Proyek 1, Supervised Learning, Decision Tree |
| `education/student_feedback.csv` | 24 umpan balik berlabel kategori/sentimen | Proyek 3, Basic NLP |
| `education/quiz_recommendation.csv` | 30 percobaan soal | Proyek 4 |
| `productivity/task_prioritization.csv` | 20 tugas dengan urgensi/dampak/tenggat | Proyek 7 |
| `productivity/expenses.csv` | 30 transaksi | Proyek 12 |
| `methods/clustering_students.csv` | 18 titik 2D, tiga kelompok alami | Clustering |
| `methods/q_learning_grid.json` | Grid 5x5, reward, rintangan, jebakan | Q-Learning |

Dataset sengaja kecil agar angka pada demonstrasi dapat diverifikasi manual.
Akurasi tinggi pada data mainan ini bukan klaim performa dunia nyata.

---

## Demonstrasi Interaktif

Prinsip yang diterapkan:

1. Dataset kecil dan mudah dipahami.
2. Proses internal ditampilkan bertahap.
3. Pengguna dapat mengubah input/parameter.
4. Perhitungan penting ditampilkan dengan angka yang dapat diperiksa.
5. Ada pilihan untuk mengulang demonstrasi atau mencoba input lain.
6. Library tidak dipakai sebagai kotak hitam; algoritma utama diimplementasikan
   langsung.

Contoh hal yang dapat diamati:

| Metode | Yang ditampilkan |
|---|---|
| Supervised Learning | data, pembagian train/test, loss per epoch, prediksi, confusion matrix, metrik, bobot |
| Decision Tree | impurity akar, kandidat split + gain, pohon, jalur keputusan, feature importance |
| Neural Network | bobot/bias, perhitungan z dan aktivasi per neuron, loss, prediksi sebelum/sesudah, sensitivitas bobot |
| Clustering | scatter ASCII, centroid awal, riwayat assignment/update, inertia, silhouette, jarak titik baru |
| Q-Learning | grid, Q-Table, return per blok episode, kebijakan greedy, jalur dan reward per langkah |
| Fuzzy Logic | derajat keanggotaan, aturan aktif, clipping/agregasi, perhitungan centroid |
| NLP | hasil setiap tahap preprocessing, BoW, peluang Naive Bayes, token pendukung, sentimen leksikon |

Demonstrasi proyek memakai dataset proyek masing-masing dan menjalankan 2–3
mini-demo untuk memperlihatkan peran metode yang berbeda.

---

## Struktur Direktori

```text
prototype-ai/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── datasets/
│   ├── README.md
│   ├── education/          # 6 CSV proyek pendidikan
│   ├── productivity/       # 6 CSV proyek produktivitas
│   └── methods/            # 4 dataset demonstrasi metode
├── src/
│   └── prototype_ai/
│       ├── __init__.py
│       ├── __main__.py
│       ├── main.py         # entry point + argparse
│       ├── cli/
│       │   ├── display.py      # tampilan & input (Rich/fallback)
│       │   ├── menu.py         # render menu dan halaman materi
│       │   └── navigation.py   # alur aplikasi
│       ├── catalog/
│       │   ├── projects.py     # akses & validasi katalog proyek
│       │   └── methods.py      # akses & validasi materi metode
│       ├── projects/
│       │   ├── education/      # 6 modul proyek
│       │   └── productivity/   # 6 modul proyek
│       ├── methods/
│       │   ├── supervised_learning.py
│       │   ├── decision_tree.py
│       │   ├── neural_network.py
│       │   ├── clustering.py
│       │   ├── q_learning.py
│       │   ├── fuzzy_logic.py
│       │   └── nlp.py
│       ├── demonstrations/
│       │   ├── common.py       # helper demo & contextual bandit
│       │   ├── supervised_demo.py
│       │   ├── decision_tree_demo.py
│       │   ├── neural_network_demo.py
│       │   ├── clustering_demo.py
│       │   ├── q_learning_demo.py
│       │   ├── fuzzy_logic_demo.py
│       │   └── nlp_demo.py
│       └── data/
│           ├── loader.py       # pencarian & pembacaan dataset
│           └── registry.py     # metadata 16 dataset
└── tests/
    ├── conftest.py             # terminal terskrip
    ├── test_catalog.py
    ├── test_methods.py
    ├── test_demonstrations.py
    └── test_cli.py
```

---

## Pengujian

Jalankan seluruh pengujian:

```bash
pytest
```

Atau tanpa instalasi:

```bash
PYTHONPATH=src pytest
```

Cakupan pengujian:

- **Katalog**: jumlah proyek/metode, kelengkapan field, validitas metode,
  keberadaan dan keterbacaan dataset.
- **Metode**: split data, regresi logistik/linear, metrik, Gini/Entropy,
  pohon keputusan, XOR neural network, forward trace, K-Means + silhouette,
  Q-Learning + jalur goal, fungsi keanggotaan fuzzy, preprocessing NLP,
  Naive Bayes, TF-IDF, sentimen.
- **Demonstrasi**: seluruh demo metode dan proyek dengan input valid;
  penanganan input numerik/menu tidak valid.
- **CLI**: navigasi menu, katalog, pustaka metode, dataset explorer, About,
  demo melalui navigasi, penanganan EOF, dan flag `--version`.

Pengujian memakai input terskrip sehingga tidak memerlukan terminal interaktif.

---

## Catatan Implementasi

- Algoritma utama ditulis dengan NumPy/Python agar proses dapat diajarkan:
  gradient descent, perhitungan impurity, backpropagation, assignment/update
  K-Means, pembaruan Bellman, inferensi fuzzy, dan Naive Bayes.
- Logika algoritma, data, materi, dan CLI dipisahkan ke modul berbeda.
- Demonstrasi menerima objek `Display`, sehingga mudah diuji tanpa memanggil
  terminal sungguhan.
- Dataset dimuat melalui satu loader dengan pesan error yang jelas.
- `About` menjalankan pemeriksaan integritas katalog, metode, dan dataset.

---

## Batasan

- Dataset sintetis dan berukuran kecil; bukan untuk klaim performa nyata.
- Model tidak divalidasi untuk keputusan berisiko tinggi (akademik, keuangan,
  kesehatan, dan sebagainya).
- Stemming bahasa Indonesia memakai aturan + kamus kecil, bukan stemmer
  linguistik lengkap.
- Naive Bayes mengasumsikan independensi kata; sentimen leksikon tidak memahami
  sarkasme atau konteks panjang.
- Q-Learning tabular hanya cocok untuk state/action diskret dan kecil.
- Clustering selalu menghasilkan kelompok, bahkan jika data tidak berkelompok.
- Aplikasi berfokus pada pembelajaran, bukan produksi, autentikasi, penyimpanan
  data, atau integrasi layanan eksternal.

---

## Lisensi

MIT License. Lihat [`LICENSE`](LICENSE).
