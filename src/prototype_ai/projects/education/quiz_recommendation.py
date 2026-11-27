"""Proyek 4: Intelligent Quiz Recommendation."""

from __future__ import annotations

from ...demonstrations.common import (
    mini_fuzzy,
    mini_kmeans,
    mini_logistic,
    show_dataset,
)
from ...methods.fuzzy_logic import (
    FuzzyRule,
    FuzzySet,
    FuzzySystem,
    FuzzyVariable,
    TriangularMF,
)

PROJECT = {
    "id": "quiz-recommendation",
    "number": 4,
    "name": "Intelligent Quiz Recommendation",
    "category": "Pendidikan",
    "summary": "Merekomendasikan soal berdasarkan peluang benar, pola latihan, dan tingkat penguasaan.",
    "problem": (
        "Soal latihan sering diberikan dengan tingkat kesulitan yang sama untuk semua siswa. "
        "Akibatnya, sebagian siswa hanya mengulang soal yang terlalu mudah, sementara yang lain "
        "menghadapi soal terlalu sulit dan kehilangan motivasi. Guru juga tidak sempat menganalisis "
        "riwayat setiap siswa secara manual."
    ),
    "goal": (
        "Membangun prototipe yang memperkirakan peluang menjawab benar, mengelompokkan siswa "
        "berdasarkan pola latihan, dan menerjemahkan keduanya menjadi rekomendasi tingkat kesulitan "
        "berikutnya."
    ),
    "scenario": (
        "Dataset mencatat 30 percobaan soal dari 10 siswa, mencakup topik, tingkat kesulitan, "
        "kebenaran, waktu pengerjaan, dan akurasi sebelumnya. Pengguna memasukkan profil siswa; "
        "sistem menampilkan peluang benar, kelompok kemampuan, dan level soal yang disarankan."
    ),
    "data": {
        "dataset": "education/quiz_recommendation.csv",
        "description": "30 percobaan; fitur numerik dan kategorikal; label correct (0/1).",
        "columns": "attempt_id, student_id, topic, difficulty, correct, time_sec, prior_accuracy",
        "limitations": (
            "Hanya 30 percobaan dan tiga topik. Tidak ada informasi kualitas soal, guessed answer, "
            "atau riwayat jangka panjang. Tingkat kesulitan dienkode sebagai angka 0/1/2 untuk model."
        ),
    },
    "input": [
        "Akurasi sebelumnya.",
        "Waktu pengerjaan.",
        "Tingkat kesulitan soal yang akan diberikan.",
        "Riwayat percobaan untuk clustering siswa.",
    ],
    "output": [
        "Peluang menjawab benar pada tingkat kesulitan tertentu.",
        "Kelompok kemampuan siswa dan profil waktunya.",
        "Rekomendasi tingkat kesulitan berikutnya.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Label benar/salah tersedia untuk setiap percobaan, sehingga peluang menjawab benar "
                "dapat dipelajari sebagai klasifikasi biner."
            ),
            "role": "Memperkirakan peluang benar berdasarkan kesulitan, waktu, dan akurasi sebelumnya.",
        },
        {
            "id": "clustering",
            "reason": (
                "Siswa dengan akurasi serupa dapat memiliki pola waktu berbeda. Clustering membantu "
                "melihat kelompok kemampuan tanpa mengandalkan satu label."
            ),
            "role": "Membentuk profil kelompok siswa berdasarkan akurasi dan waktu rata-rata.",
        },
        {
            "id": "fuzzy",
            "reason": (
                "Rekomendasi kesulitan bukan sekadar 'peluang > 0,5'. Guru mempertimbangkan seberapa "
                "kuat penguasaan dan seberapa tinggi peluang berhasil. Fuzzy menangani gradasi ini."
            ),
            "role": "Memetakan peluang benar dan penguasaan menjadi level soal yang disarankan.",
        },
    ],
    "relationships": [
        {
            "title": "Supervised memberi sinyal peluang, fuzzy memberi keputusan level",
            "description": (
                "Regresi logistik menghasilkan peluang pada level tertentu. Fuzzy memakai peluang itu "
                "sebagai salah satu input (opsional) dan menambahkan penguasaan untuk memilih level. "
                "Hubungan ini dapat berupa rangkaian informasi, tetapi fuzzy juga dapat berjalan "
                "hanya dengan input penguasaan."
            ),
        },
        {
            "title": "Clustering adalah lensa kelompok yang terpisah",
            "description": (
                "Clustering tidak memprediksi jawaban benar dan tidak dipakai sebagai label. Ia "
                "membantu memahami apakah siswa termasuk kelompok cepat-akurat, lambat-akurat, atau "
                "cepat-tidak-akurat. Informasi ini dapat memperkaya rekomendasi, tetapi bukan "
                "prasyarat teknis bagi classifier."
            ),
        },
        {
            "title": "Tiga sudut pandang untuk satu keputusan",
            "description": (
                "Peluang benar (supervised), posisi relatif siswa (clustering), dan aturan pemilihan "
                "level (fuzzy) menjawab pertanyaan berbeda. Keputusan akhir dapat memakai salah satu "
                "atau menggabungkan pertimbangan secara eksplisit; aplikasi tidak memaksakan urutan "
                "pipeline."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan akurasi dan waktu siswa, memilih satu tingkat kesulitan, lalu menampilkan "
        "peluang benar, cluster kemampuan, dan rekomendasi fuzzy."
    ),
}


def _recommendation_system() -> FuzzySystem:
    probability = FuzzyVariable(
        "peluang",
        0,
        1,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 0.55)),
            "sedang": FuzzySet("sedang", TriangularMF(0.35, 0.6, 0.85)),
            "tinggi": FuzzySet("tinggi", TriangularMF(0.7, 1, 1)),
        },
    )
    mastery = FuzzyVariable(
        "penguasaan",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 55)),
            "sedang": FuzzySet("sedang", TriangularMF(40, 65, 90)),
            "tinggi": FuzzySet("tinggi", TriangularMF(75, 100, 100)),
        },
        unit="%",
    )
    level = FuzzyVariable(
        "level",
        0,
        100,
        {
            "mudah": FuzzySet("mudah", TriangularMF(0, 0, 40)),
            "sedang": FuzzySet("sedang", TriangularMF(30, 50, 70)),
            "sulit": FuzzySet("sulit", TriangularMF(60, 100, 100)),
        },
    )
    rules = [
        FuzzyRule((("peluang", "rendah"), ("penguasaan", "rendah")), "mudah"),
        FuzzyRule((("peluang", "rendah"), ("penguasaan", "tinggi")), "sedang"),
        FuzzyRule((("peluang", "tinggi"), ("penguasaan", "tinggi")), "sulit"),
        FuzzyRule((("peluang", "tinggi"), ("penguasaan", "sedang")), "sedang"),
        FuzzyRule((("peluang", "sedang"),), "sedang"),
        FuzzyRule((("penguasaan", "rendah"),), "mudah"),
        FuzzyRule((("penguasaan", "tinggi"), ("peluang", "sedang")), "sulit"),
    ]
    return FuzzySystem(
        variables={"peluang": probability, "penguasaan": mastery},
        output_variable=level,
        rules=rules,
    )


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Intelligent Quiz Recommendation: data",
        limit=9,
        columns=["student_id", "topic", "difficulty", "correct", "time_sec", "prior_accuracy"],
    )
    ui.section("Profil siswa")
    prior = ui.ask_float("Akurasi sebelumnya (0-100)", 0, 100, 65)
    response_time = ui.ask_float("Waktu pengerjaan rata-rata (10-120 detik)", 10, 120, 55)
    difficulty_choice = ui.menu(
        [(1, "Mudah"), (2, "Sedang"), (3, "Sulit")],
        "Tingkat kesulitan soal yang ingin dievaluasi",
    )
    difficulty_name = {1: "mudah", 2: "sedang", 3: "sulit"}[difficulty_choice]
    difficulty_number = {"mudah": 0.0, "sedang": 1.0, "sulit": 2.0}[difficulty_name]

    transformed = []
    for row in rows:
        transformed.append(
            {
                "difficulty_num": {"mudah": 0, "sedang": 1, "sulit": 2}[row["difficulty"]],
                "time_sec": row["time_sec"],
                "prior_accuracy": row["prior_accuracy"],
                "correct": row["correct"],
            }
        )
    logistic = mini_logistic(
        ui,
        transformed,
        ["difficulty_num", "time_sec", "prior_accuracy"],
        "correct",
        [difficulty_number, response_time, prior],
        label_names={0: "Salah", 1: "Benar"},
        title="Supervised: peluang menjawab benar",
    )
    probability = float(logistic["probability"])
    ui.info(
        f"Peluang benar pada soal {difficulty_name} diperkirakan {probability:.3f}. "
        "Angka ini adalah estimasi, bukan jaminan."
    )

    # Profil siswa: rata-rata akurasi dan waktu per siswa.
    student_profiles: dict[str, dict[str, float]] = {}
    for row in rows:
        student = row["student_id"]
        profile = student_profiles.setdefault(
            student, {"prior": 0.0, "time": 0.0, "correct": 0.0, "count": 0.0}
        )
        profile["prior"] += float(row["prior_accuracy"])
        profile["time"] += float(row["time_sec"])
        profile["correct"] += float(row["correct"])
        profile["count"] += 1
    points = [
        [
            profile["prior"] / profile["count"],
            profile["time"] / profile["count"],
            profile["correct"] / profile["count"],
        ]
        for profile in student_profiles.values()
    ]
    mini_kmeans(
        ui,
        points,
        ["akurasi", "waktu", "rasio_benar"],
        sample=[prior, response_time, probability],
        k=3,
        title="Clustering: kelompok kemampuan siswa",
    )

    system = _recommendation_system()
    result = mini_fuzzy(
        ui,
        system,
        {"peluang": probability, "penguasaan": prior},
        title="Fuzzy: rekomendasi tingkat kesulitan",
    )
    recommended = (
        "mudah" if result.crisp_value < 35 else ("sedang" if result.crisp_value < 65 else "sulit")
    )
    ui.success(f"Rekomendasi level berikutnya: {recommended} (skor fuzzy {result.crisp_value:.1f}).")
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Peluang benar berasal dari model supervised pada data percobaan.",
            "Cluster menunjukkan posisi siswa relatif terhadap siswa lain.",
            "Fuzzy menerjemahkan peluang dan penguasaan menjadi level yang dapat ditindaklanjuti.",
            "Jika rekomendasi fuzzy dan pilihan guru berbeda, perbedaan itu dapat didiskusikan, bukan dipaksakan.",
        ]
    )
