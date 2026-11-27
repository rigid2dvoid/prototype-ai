# prototype-ai

**AI Project Explorer & Learning Library** — aplikasi **Textual TUI** untuk
menjelajahi ide proyek AI, mempelajari tujuh metode dasar, menelusuri dataset,
dan menjalankan demonstrasi interaktif berbasis form.

Aplikasi ini adalah platform pembelajaran, bukan sistem AI produksi dan bukan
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
- [Navigasi TUI](#navigasi-tui)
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
   mandiri tanpa harus memilih proyek lebih dahulu.

Sebagai pendukung, tersedia **Dataset Explorer** untuk menelusuri dataset
sintetis di folder [`datasets/`](datasets/) beserta deskripsi kolom dan proyek
yang memakainya.

Semua navigasi dilakukan di dalam satu aplikasi terminal: sidebar, daftar yang
dapat dicari, tab konten, dan form demo. Tidak ada mode CLI alternatif; antarmuka
utama adalah TUI.

---

## Fitur Utama

- **Textual TUI** dengan sidebar, header/footer, tab, pencarian, dan keyboard navigation.
- **Dua belas proyek** dengan penjelasan teknis hubungan antarmetode (bukan pipeline palsu).
- **Tujuh materi metode AI** dengan pengertian, intuisi, istilah, langkah kerja,
  contoh, kelebihan/keterbatasan, kapan digunakan, dan proses internal.
- **Demo berbasis form**: parameter diisi di panel kiri, hasil muncul inline di
  panel kanan dan dapat di-scroll.
- **Implementasi algoritma eksplisit** dengan Python/NumPy: regresi logistik,
  regresi linear, pohon keputusan, neural network, K-Means, Q-Learning, fuzzy
  Mamdani, dan NLP dasar.
- **Dataset kecil dan sintetis** di folder khusus yang dapat dibuka/diedit.
- Validasi input form dengan pesan kesalahan yang jelas; aplikasi tidak berhenti.
- Pencarian proyek, metode, dan dataset.
- Tema terang/gelap (`t`), bantuan keybinding (`?`), dan command palette (`Ctrl+P`).
- Pengujian Pytest untuk katalog, algoritma, form demo, dan TUI `Pilot`.

---

## Teknologi

| Komponen | Keterangan |
|---|---|
| Bahasa | Python 3.10+ |
| TUI | Textual |
| Render teks/tabel | Rich |
| Numerik | NumPy |
| Pengujian | Pytest + pytest-asyncio |
| Konfigurasi | `pyproject.toml` (setuptools) |
| Data | CSV/JSON lokal di folder `datasets/` |

Scikit-learn dan Pandas **tidak wajib**. Implementasi algoritma utama sengaja
ditulis langsung agar proses internalnya dapat dipelajari dan ditampilkan.

---

## Persyaratan

- Python 3.10 atau lebih baru.
- Terminal interaktif yang mendukung warna dan UTF-8.
- Tidak memerlukan koneksi internet setelah dependensi terpasang.

Aplikasi ini membutuhkan terminal sungguhan. Menjalankan melalui pipe atau
lingkungan tanpa TTY tidak didukung.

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
dataset dan stylesheet TUI disertakan saat paket dipasang.

---

## Menjalankan Aplikasi

Setelah instalasi:

```bash
prototype-ai
```

Selama pengembangan:

```bash
python -m prototype_ai
```

Opsi yang tersedia:

```bash
prototype-ai --version
prototype-ai --help
```

Jika aplikasi dijalankan dari luar akar repositori, arahkan folder dataset:

```bash
export PROTOTYPE_AI_DATASETS=/path/ke/prototype-ai/datasets
prototype-ai
```

---

## Navigasi TUI

Tampilan utama:

```text
┌ Prototype-AI ───────────────────────────────────────────────────────────────┐
│  Home          AI Project Explorer & Learning Library                       │
│  Projects      ┌─────────────────────────────────────────────────────────┐  │
│  Methods       │ 12 Proyek  ·  7 Metode  ·  16 Dataset                   │  │
│  Datasets      │                                                         │  │
│  About         │ [Ringkasan] [Metode] [Hubungan] [Dataset] [Demo]        │  │
│                │                                                         │  │
│                │ Student Performance Analyzer                            │  │
│                │ Menganalisis performa akademik...                       │  │
│                └─────────────────────────────────────────────────────────┘  │
│  q Keluar   t Tema   ? Bantuan   Enter Buka   Esc Kembali                  │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Keybinding

| Tombol | Fungsi |
|---|---|
| `↑` / `↓` / `j` / `k` | Berpindah item daftar |
| `Enter` | Membuka item atau tab |
| `Tab` / `Shift+Tab` | Berpindah fokus |
| `/` | Fokus ke kolom pencarian pada layar aktif |
| `Ctrl+R` | Menjalankan demo pada layar demo |
| `t` | Mengganti tema terang/gelap |
| `?` | Membuka bantuan |
| `Ctrl+P` | Command palette Textual |
| `Esc` | Kembali dari layar detail/demo |
| `q` | Keluar dari layar utama atau menutup bantuan |

### Layar

- **Home** — ringkasan aplikasi dan panduan alur.
- **Projects** — 12 proyek, pencarian, detail dengan tab Ringkasan, Metode,
  Hubungan, Dataset, dan Demo.
- **Methods** — 7 metode, pencarian, materi dengan tab Pengertian, Istilah,
  Cara Kerja, Trade-off, Proses Internal, dan Demo.
- **Datasets** — 16 dataset, pencarian, informasi path/kolom/contoh baris/pemakai.
- **About** — informasi aplikasi dan pemeriksaan integritas katalog/dataset.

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

Setiap proyek menjelaskan latar belakang, tujuan, skenario, input/output, alasan
pemilihan setiap metode, perannya, dan hubungan antarmetode secara teknis.
Proyek tidak dipaksa menjadi satu pipeline berurutan.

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

- layar **Datasets** di TUI (path, kolom, contoh baris, pemakai);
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

Demo dijalankan dari tab **Demo** pada proyek atau metode:

1. Isi form parameter di panel kiri.
2. Tekan **Jalankan** atau `Ctrl+R`.
3. Baca output inline di panel kanan; scroll bila panjang.
4. Gunakan **Reset** untuk mengembalikan nilai awal, **Kembali**/`Esc` untuk keluar.

Jenis output yang ditampilkan:

| Metode | Yang ditampilkan |
|---|---|
| Supervised Learning | data, pembagian train/test, loss per epoch, prediksi, confusion matrix, metrik, bobot |
| Decision Tree | impurity akar, kandidat split + gain, pohon, jalur keputusan, feature importance |
| Neural Network | bobot/bias, perhitungan z dan aktivasi per neuron, loss, prediksi sebelum/sesudah, sensitivitas bobot |
| Clustering | scatter ASCII, centroid awal, riwayat assignment/update, inertia, silhouette, jarak titik baru |
| Q-Learning | grid, Q-Table awal/akhir, return per blok episode, kebijakan greedy, jalur dan reward per langkah |
| Fuzzy Logic | derajat keanggotaan, aturan aktif, clipping/agregasi, perhitungan centroid |
| NLP | hasil setiap tahap preprocessing, BoW, peluang Naive Bayes, token pendukung, sentimen leksikon |

Demo proyek memakai dataset proyek masing-masing dan menjalankan 2–3 mini-demo
untuk memperlihatkan peran metode yang berbeda. Semua output berasal dari
algoritma yang benar-benar dijalankan, bukan teks statis.

---

## Struktur Direktori

```text
prototype-ai/
├── pyproject.toml
├── README.md
├── LICENSE
├── MANIFEST.in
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
│       ├── main.py         # entry point TUI
│       ├── tui/
│       │   ├── app.py          # App Textual
│       │   ├── views.py        # Home, Projects, Methods, Datasets, About
│       │   ├── demo_screen.py  # form demo + output inline
│       │   ├── demo_runner.py  # menjalankan demo lama dari form
│       │   ├── forms.py        # spesifikasi form semua demo
│       │   ├── render.py       # konten proyek/metode/dataset
│       │   ├── capture.py      # renderer output demo
│       │   └── styles.tcss     # tema dan layout Textual
│       ├── catalog/
│       │   ├── projects.py
│       │   └── methods.py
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
│           ├── loader.py
│           └── registry.py
└── tests/
    ├── conftest.py
    ├── test_catalog.py
    ├── test_methods.py
    ├── test_forms.py
    ├── test_tui.py
    └── test_entrypoint.py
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

Cakupan:

- **Katalog**: jumlah proyek/metode, kelengkapan field, validitas metode,
  keberadaan dataset.
- **Metode**: split data, regresi logistik/linear, metrik, Gini/Entropy, pohon
  keputusan, XOR neural network, forward trace, K-Means + silhouette, Q-Learning,
  fungsi keanggotaan fuzzy, preprocessing NLP, Naive Bayes, TF-IDF, sentimen.
- **Form demo**: semua 20 form berjalan dengan nilai default, tidak menyisakan
  jawaban, tidak menghasilkan traceback, dan menghasilkan output.
- **TUI**: navigasi sidebar, detail proyek, tab, pencarian, dataset explorer,
  demo form, validasi input salah, reset, bantuan, tema, dan entry point.

Pengujian TUI memakai `App.run_test()` dan `Pilot` Textual, sehingga tidak
memerlukan terminal interaktif.

---

## Catatan Implementasi

- Algoritma utama ditulis dengan NumPy/Python agar proses dapat diajarkan.
- Konten proyek, materi metode, dataset, dan TUI dipisahkan ke modul berbeda.
- Demo tetap memakai alur `Display` lama, tetapi input form diteruskan sebagai
  jawaban dan output ditangkap ke buffer. TUI hanya menampilkan hasil akhirnya.
- Form demo didefinisikan terpusat di `tui/forms.py`; menambah field berarti
  menambah spesifikasi dan pemetaan jawaban, bukan menulis ulang algoritma.
- `About` menjalankan pemeriksaan integritas katalog, metode, dan dataset.

---

## Batasan

- Dataset sintetis dan berukuran kecil; bukan untuk klaim performa nyata.
- Model tidak divalidasi untuk keputusan berisiko tinggi.
- Stemming bahasa Indonesia memakai aturan + kamus kecil, bukan stemmer lengkap.
- Naive Bayes mengasumsikan independensi kata; leksikon sentimen tidak memahami
  sarkasme atau konteks panjang.
- Q-Learning tabular hanya cocok untuk state/action diskret dan kecil.
- Clustering selalu menghasilkan kelompok, bahkan jika data tidak berkelompok.
- Aplikasi membutuhkan terminal interaktif; tidak ada mode CLI/pipe.

---

## Lisensi

MIT License. Lihat [`LICENSE`](LICENSE).
