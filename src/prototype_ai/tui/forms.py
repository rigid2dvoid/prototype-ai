"""Spesifikasi form demo untuk TUI.

Demo yang sudah ada tetap menjadi sumber perilaku. Modul ini hanya mendefinisikan
field yang ditampilkan dan menerjemahkan nilai form menjadi urutan jawaban yang
diharapkan oleh alur demo tersebut.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str
    default: Any
    minimum: float | None = None
    maximum: float | None = None
    options: tuple[tuple[str, str], ...] = ()
    help: str = ""
    multiline: bool = False


@dataclass(frozen=True)
class DemoForm:
    id: str
    title: str
    description: str
    target_id: str
    target_kind: str  # "method" atau "project"
    fields: tuple[FieldSpec, ...]
    build_answers: Callable[[dict[str, Any]], list[str]]


def _field(
    name: str,
    label: str,
    kind: str,
    default: Any,
    minimum: float | None = None,
    maximum: float | None = None,
    options: tuple[tuple[str, str], ...] = (),
    help_text: str = "",
    multiline: bool = False,
) -> FieldSpec:
    return FieldSpec(
        name=name,
        label=label,
        kind=kind,
        default=default,
        minimum=minimum,
        maximum=maximum,
        options=options,
        help=help_text,
        multiline=multiline,
    )


def _num(value: Any) -> str:
    return str(value)


def _yes_no(value: Any) -> str:
    return "y" if value else "n"


# ---------------------------------------------------------------- method forms
SUPERVISED_CLASSIFICATION = DemoForm(
    id="supervised-classification",
    title="Supervised Learning — Klasifikasi",
    description=(
        "Prediksi status kelulusan dengan regresi logistik. Atur pembagian data, "
        "learning rate, dan epoch, lalu masukkan profil sampel."
    ),
    target_id="supervised",
    target_kind="method",
    fields=(
        _field("test_size", "Proporsi data uji", "float", 0.25, 0.15, 0.40, help_text="0,15 – 0,40"),
        _field("learning_rate", "Learning rate", "float", 0.30, 0.01, 1.0, help_text="0,01 – 1,0"),
        _field("epochs", "Jumlah epoch", "int", 800, 100, 3000),
        _field("study_hours", "Jam belajar per minggu", "float", 4.5, 0, 24),
        _field("attendance", "Kehadiran (%)", "float", 82, 0, 100),
        _field("prior_score", "Nilai awal", "float", 70, 0, 100),
    ),
    build_answers=lambda v: [
        "1",
        _num(v["test_size"]),
        _num(v["learning_rate"]),
        str(int(v["epochs"])),
        _num(v["study_hours"]),
        _num(v["attendance"]),
        _num(v["prior_score"]),
        "n",
    ],
)

SUPERVISED_REGRESSION = DemoForm(
    id="supervised-regression",
    title="Supervised Learning — Regresi",
    description=(
        "Prediksi nilai akhir dengan regresi linear. Bandingkan prediksi model "
        "dengan baseline rata-rata pada data uji."
    ),
    target_id="supervised",
    target_kind="method",
    fields=(
        _field("test_size", "Proporsi data uji", "float", 0.25, 0.15, 0.40),
        _field("learning_rate", "Learning rate", "float", 0.05, 0.005, 0.2),
        _field("epochs", "Jumlah epoch", "int", 1500, 100, 3000),
        _field("study_hours", "Jam belajar per minggu", "float", 4.5, 0, 24),
        _field("attendance", "Kehadiran (%)", "float", 82, 0, 100),
        _field("prior_score", "Nilai awal", "float", 70, 0, 100),
        _field("sleep_hours", "Jam tidur", "float", 7, 0, 12),
    ),
    build_answers=lambda v: [
        "2",
        _num(v["test_size"]),
        _num(v["learning_rate"]),
        str(int(v["epochs"])),
        _num(v["study_hours"]),
        _num(v["attendance"]),
        _num(v["prior_score"]),
        _num(v["sleep_hours"]),
        "n",
    ],
)

DECISION_TREE = DemoForm(
    id="decision-tree",
    title="Decision Tree",
    description=(
        "Bentuk pohon keputusan dan telusuri jalur keputusan untuk satu sampel. "
        "Bandingkan Gini dan Entropy pada dataset kecil atau dataset performa mahasiswa."
    ),
    target_id="decision_tree",
    target_kind="method",
    fields=(
        _field(
            "dataset",
            "Dataset",
            "select",
            "2",
            options=(("Dataset kecil (12 baris)", "1"), ("Performa mahasiswa (24 baris)", "2")),
        ),
        _field(
            "criterion",
            "Kriteria split",
            "select",
            "1",
            options=(("Gini Impurity", "1"), ("Entropy / Information Gain", "2")),
        ),
        _field("max_depth", "Kedalaman maksimum", "int", 3, 1, 5),
        _field("study_hours", "Jam belajar sampel", "float", 4.5, 0, 12),
        _field("attendance", "Kehadiran sampel (%)", "float", 80, 0, 100),
        _field("prior_score", "Nilai awal sampel (dataset besar)", "float", 70, 0, 100),
    ),
    build_answers=lambda v: (
        [
            str(v["dataset"]),
            str(v["criterion"]),
            str(int(v["max_depth"])),
            _num(v["study_hours"]),
            _num(v["attendance"]),
        ]
        + ([_num(v["prior_score"])] if str(v["dataset"]) == "2" else [])
        + ["n"]
    ),
)

NEURAL_NETWORK = DemoForm(
    id="neural-network",
    title="Basic Neural Network",
    description=(
        "Latih jaringan satu hidden layer pada XOR. Amati forward propagation, "
        "perubahan loss, prediksi sebelum/sesudah training, dan sensitivitas bobot."
    ),
    target_id="neural_network",
    target_kind="method",
    fields=(
        _field("hidden", "Hidden neuron", "int", 3, 2, 5),
        _field("learning_rate", "Learning rate", "float", 0.5, 0.05, 2.0),
        _field("epochs", "Jumlah epoch", "int", 2500, 500, 5000),
        _field("x1", "Input x1 (0/1)", "int", 1, 0, 1),
        _field("x2", "Input x2 (0/1)", "int", 0, 0, 1),
        _field("delta", "Perubahan bobot untuk uji sensitivitas", "float", 0.5, -3, 3),
    ),
    build_answers=lambda v: [
        str(int(v["hidden"])),
        _num(v["learning_rate"]),
        str(int(v["epochs"])),
        str(int(v["x1"])),
        str(int(v["x2"])),
        _num(v["delta"]),
        "n",
    ],
)

CLUSTERING = DemoForm(
    id="clustering",
    title="Unsupervised Learning / Clustering",
    description=(
        "Jalankan K-Means pada data dua dimensi, lihat riwayat centroid, "
        "silhouette score, dan alasan sebuah titik masuk ke cluster tertentu."
    ),
    target_id="clustering",
    target_kind="method",
    fields=(
        _field("k", "Jumlah cluster (k)", "int", 3, 2, 5),
        _field("max_iter", "Maksimum iterasi", "int", 10, 1, 20),
        _field("seed", "Random seed", "int", 42, 0, 999),
        _field("study_hours", "Jam belajar sampel", "float", 4.2, 0, 12),
        _field("attendance", "Kehadiran sampel (%)", "float", 76, 0, 100),
    ),
    build_answers=lambda v: [
        str(int(v["k"])),
        str(int(v["max_iter"])),
        str(int(v["seed"])),
        _num(v["study_hours"]),
        _num(v["attendance"]),
        "n",
    ],
)

Q_LEARNING = DemoForm(
    id="q-learning",
    title="Reinforcement Learning / Q-Learning",
    description=(
        "Latih agen pada grid world. Bandingkan Q-Table sebelum/sesudah training, "
        "lihat kebijakan greedy, dan telusuri jalur menuju goal."
    ),
    target_id="q_learning",
    target_kind="method",
    fields=(
        _field("episodes", "Jumlah episode", "int", 250, 0, 2000),
        _field("alpha", "Learning rate (alpha)", "float", 0.15, 0.01, 1.0),
        _field("gamma", "Discount factor (gamma)", "float", 0.9, 0, 1),
        _field("epsilon", "Epsilon eksplorasi", "float", 0.2, 0, 1),
        _field("decay", "Kurangi epsilon selama training", "bool", True),
        _field("row", "Baris state yang diperiksa", "int", 4, 0, 4),
        _field("col", "Kolom state yang diperiksa", "int", 0, 0, 4),
    ),
    build_answers=lambda v: [
        str(int(v["episodes"])),
        _num(v["alpha"]),
        _num(v["gamma"]),
        _num(v["epsilon"]),
        _yes_no(v["decay"]),
        str(int(v["row"])),
        str(int(v["col"])),
        "n",
    ],
)

FUZZY = DemoForm(
    id="fuzzy",
    title="Fuzzy Logic",
    description=(
        "Hitung prioritas tugas dengan inferensi Mamdani. Lihat derajat keanggotaan, "
        "aturan aktif, agregasi output, dan hasil defuzzifikasi centroid."
    ),
    target_id="fuzzy",
    target_kind="method",
    fields=(
        _field("urgency", "Urgensi (0-10)", "float", 9, 0, 10),
        _field("effort", "Estimasi usaha (0-10 jam)", "float", 6, 0, 10),
        _field("deadline", "Sisa hari menuju tenggat (0-14)", "float", 2, 0, 14),
    ),
    build_answers=lambda v: [
        _num(v["urgency"]),
        _num(v["effort"]),
        _num(v["deadline"]),
        "n",
        "n",
    ],
)

NLP = DemoForm(
    id="nlp",
    title="Basic Natural Language Processing",
    description=(
        "Masukkan kalimat untuk melihat case folding, tokenisasi, stopword removal, "
        "stemming, Bag of Words, klasifikasi Naive Bayes, dan sentimen leksikon."
    ),
    target_id="nlp",
    target_kind="method",
    fields=(
        _field(
            "sentence",
            "Kalimat umpan balik",
            "text",
            "Dosen menjelaskan materi dengan sangat jelas dan mudah dipahami.",
            multiline=True,
            help_text="Gunakan kalimat berbahasa Indonesia.",
        ),
    ),
    build_answers=lambda v: [str(v["sentence"]), "n"],
)


# --------------------------------------------------------------- project forms
def _project_form(
    project_id: str,
    title: str,
    description: str,
    fields: tuple[FieldSpec, ...],
    build_answers: Callable[[dict[str, Any]], list[str]],
) -> DemoForm:
    return DemoForm(
        id=f"project-{project_id}",
        title=title,
        description=description,
        target_id=project_id,
        target_kind="project",
        fields=fields,
        build_answers=build_answers,
    )


STUDENT_PERFORMANCE = _project_form(
    "student-performance",
    "Student Performance Analyzer",
    "Masukkan profil mahasiswa. Demo menjalankan pohon keputusan, regresi logistik, dan K-Means.",
    (
        _field("study_hours", "Jam belajar per minggu", "float", 4.0, 0, 12),
        _field("attendance", "Kehadiran (%)", "float", 78, 0, 100),
        _field("prior_score", "Nilai awal", "float", 66, 0, 100),
    ),
    lambda v: [_num(v["study_hours"]), _num(v["attendance"]), _num(v["prior_score"])],
)

ADAPTIVE_LEARNING = _project_form(
    "adaptive-learning",
    "Adaptive Learning System",
    "Masukkan kondisi sesi belajar. Demo menampilkan prediksi gain, rekomendasi fuzzy, dan kebijakan Q-Learning.",
    (
        _field("accuracy", "Akurasi kuis (%)", "float", 62, 0, 100),
        _field("response", "Waktu respons (detik)", "float", 55, 5, 120),
        _field("hints", "Jumlah hint", "int", 2, 0, 5),
        _field(
            "difficulty",
            "Kesulitan sesi saat ini",
            "select",
            "2",
            options=(("Mudah", "1"), ("Sedang", "2"), ("Sulit", "3")),
        ),
    ),
    lambda v: [
        _num(v["accuracy"]),
        _num(v["response"]),
        str(int(v["hints"])),
        str(v["difficulty"]),
    ],
)

FEEDBACK_ANALYZER = _project_form(
    "student-feedback",
    "Student Feedback Analyzer",
    "Masukkan umpan balik. Demo menampilkan preprocessing, klasifikasi sentimen/kategori, dan cluster teks.",
    (
        _field(
            "sentence",
            "Umpan balik",
            "text",
            "Materi dosen sangat jelas tetapi jadwal tugas terlalu padat.",
            multiline=True,
        ),
    ),
    lambda v: [str(v["sentence"])],
)

QUIZ_RECOMMENDATION = _project_form(
    "quiz-recommendation",
    "Intelligent Quiz Recommendation",
    "Masukkan profil siswa dan pilih tingkat kesulitan soal. Demo menampilkan peluang benar, cluster, dan rekomendasi fuzzy.",
    (
        _field("prior", "Akurasi sebelumnya (%)", "float", 65, 0, 100),
        _field("time", "Waktu pengerjaan (detik)", "float", 55, 10, 120),
        _field(
            "difficulty",
            "Kesulitan soal",
            "select",
            "2",
            options=(("Mudah", "1"), ("Sedang", "2"), ("Sulit", "3")),
        ),
    ),
    lambda v: [_num(v["prior"]), _num(v["time"]), str(v["difficulty"])],
)

ACADEMIC_CLASSIFIER = _project_form(
    "academic-classifier",
    "Academic Text Classifier",
    "Masukkan judul/abstrak. Demo menampilkan kata kunci, prediksi kategori, dan cluster dokumen terdekat.",
    (
        _field(
            "text",
            "Judul / abstrak",
            "text",
            "Penelitian ini mengelompokkan dokumen akademik menggunakan TF-IDF dan naive Bayes. "
            "Evaluasi dilakukan pada empat kategori dokumen.",
            multiline=True,
        ),
    ),
    lambda v: [str(v["text"])],
)

VOCABULARY_ASSISTANT = _project_form(
    "vocabulary-assistant",
    "Vocabulary Learning Assistant",
    "Pilih kata dari dataset. Demo menampilkan peluang ingat, kelompok kata, dan kebijakan review.",
    (_field("word", "Kata (bahasa Inggris)", "text", "analyze"),),
    lambda v: [str(v["word"]).strip().lower()],
)

TASK_PRIORITIZATION = _project_form(
    "task-prioritization",
    "Intelligent Task Prioritization",
    "Masukkan karakteristik tugas. Demo menampilkan skor fuzzy, pohon keputusan, dan cluster tugas serupa.",
    (
        _field("urgency", "Urgensi (0-10)", "float", 8, 0, 10),
        _field("impact", "Dampak (0-10)", "float", 7, 0, 10),
        _field("effort", "Estimasi usaha (jam)", "float", 3, 0, 10),
        _field("deadline", "Sisa hari menuju tenggat", "float", 2, 0, 14),
    ),
    lambda v: [
        _num(v["urgency"]),
        _num(v["impact"]),
        _num(v["effort"]),
        _num(v["deadline"]),
    ],
)

PRODUCTIVITY_ANALYZER = _project_form(
    "productivity-analyzer",
    "Personal Productivity Analyzer",
    "Masukkan profil hari. Demo menampilkan tipe hari, prediksi skor fokus, dan kualitas hari versi fuzzy.",
    (
        _field("deep_work", "Jam kerja mendalam", "float", 4.0, 0, 8),
        _field("meetings", "Jam rapat", "float", 1.0, 0, 6),
        _field("interruptions", "Jumlah interupsi", "int", 2, 0, 10),
        _field("sleep", "Jam tidur", "float", 7.0, 0, 10),
        _field("tasks", "Jumlah tugas selesai", "int", 3, 0, 8),
    ),
    lambda v: [
        _num(v["deep_work"]),
        _num(v["meetings"]),
        str(int(v["interruptions"])),
        _num(v["sleep"]),
        str(int(v["tasks"])),
    ],
)

SCHEDULE_ASSISTANT = _project_form(
    "schedule-assistant",
    "Smart Schedule Assistant",
    "Masukkan slot waktu. Demo menampilkan kelayakan fuzzy, peluang selesai, dan kebijakan waktu.",
    (
        _field("start_hour", "Jam mulai", "int", 19, 0, 23),
        _field("duration", "Durasi (jam)", "float", 2.0, 0.5, 5),
        _field("energy", "Tingkat energi", "float", 4.0, 1, 10),
        _field("deadline", "Sisa hari menuju tenggat", "float", 2.0, 0, 7),
    ),
    lambda v: [
        str(int(v["start_hour"])),
        _num(v["duration"]),
        _num(v["energy"]),
        _num(v["deadline"]),
    ],
)

NOTE_ORGANIZER = _project_form(
    "note-organizer",
    "Intelligent Note Organizer",
    "Masukkan catatan. Demo menampilkan kata kunci, prediksi kategori, dan cluster catatan terdekat.",
    (
        _field(
            "note",
            "Isi catatan",
            "text",
            "Ide membuat pengingat adaptif yang memakai riwayat kebiasaan dan waktu terbaik untuk belajar.",
            multiline=True,
        ),
    ),
    lambda v: [str(v["note"])],
)

HABIT_ANALYZER = _project_form(
    "habit-analyzer",
    "Personal Habit Analyzer",
    "Pilih kebiasaan dan kondisi saat ini. Demo menampilkan peluang selesai, kelompok kondisi, dan kebijakan intervensi.",
    (
        _field(
            "habit",
            "Kebiasaan",
            "select",
            "3",
            options=(("Journaling", "1"), ("Membaca", "2"), ("Olahraga", "3")),
        ),
        _field("streak", "Panjang streak", "int", 3, 0, 20),
        _field("sleep", "Jam tidur", "float", 6.5, 0, 12),
        _field("workload", "Beban kerja (1-10)", "int", 7, 1, 10),
        _field("reminder", "Gunakan pengingat", "bool", True),
    ),
    lambda v: [
        str(v["habit"]),
        str(int(v["streak"])),
        _num(v["sleep"]),
        str(int(v["workload"])),
        _yes_no(v["reminder"]),
    ],
)

EXPENSE_PLANNER = _project_form(
    "expense-planner",
    "Smart Expense Planner",
    "Pilih kategori dan rencana anggaran. Demo menampilkan nominal tipikal, cluster transaksi, dan status anggaran.",
    (
        _field(
            "category",
            "Kategori pengeluaran",
            "select",
            "4",
            options=(
                ("Buku", "1"),
                ("Hiburan", "2"),
                ("Kesehatan", "3"),
                ("Makan", "4"),
                ("Tagihan", "5"),
                ("Transport", "6"),
            ),
        ),
        _field("planned", "Nominal rencana (Rp)", "float", 30000, 1000, 5000000),
        _field("budget", "Anggaran bulanan (Rp)", "float", 1500000, 500000, 10000000),
        _field("days", "Sisa hari", "int", 15, 0, 31),
    ),
    lambda v: [
        str(v["category"]),
        _num(v["planned"]),
        _num(v["budget"]),
        str(int(v["days"])),
    ],
)


METHOD_FORMS: dict[str, list[DemoForm]] = {
    "supervised": [SUPERVISED_CLASSIFICATION, SUPERVISED_REGRESSION],
    "decision_tree": [DECISION_TREE],
    "neural_network": [NEURAL_NETWORK],
    "clustering": [CLUSTERING],
    "q_learning": [Q_LEARNING],
    "fuzzy": [FUZZY],
    "nlp": [NLP],
}

PROJECT_FORMS: dict[str, DemoForm] = {
    form.target_id: form
    for form in [
        STUDENT_PERFORMANCE,
        ADAPTIVE_LEARNING,
        FEEDBACK_ANALYZER,
        QUIZ_RECOMMENDATION,
        ACADEMIC_CLASSIFIER,
        VOCABULARY_ASSISTANT,
        TASK_PRIORITIZATION,
        PRODUCTIVITY_ANALYZER,
        SCHEDULE_ASSISTANT,
        NOTE_ORGANIZER,
        HABIT_ANALYZER,
        EXPENSE_PLANNER,
    ]
}

ALL_FORMS: dict[str, DemoForm] = {
    form.id: form
    for forms in METHOD_FORMS.values()
    for form in forms
}
ALL_FORMS.update({form.id: form for form in PROJECT_FORMS.values()})


def method_forms(method_id: str) -> list[DemoForm]:
    return METHOD_FORMS.get(method_id, [])


def project_form(project_id: str) -> DemoForm:
    return PROJECT_FORMS[project_id]


def get_form(form_id: str) -> DemoForm:
    return ALL_FORMS[form_id]
