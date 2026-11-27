"""Proyek 2: Adaptive Learning System."""

from __future__ import annotations

from ...demonstrations.common import (
    ContextualBandit,
    mini_fuzzy,
    mini_linear,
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
    "id": "adaptive-learning",
    "number": 2,
    "name": "Adaptive Learning System",
    "category": "Pendidikan",
    "summary": "Menyesuaikan kesulitan dan strategi latihan berdasarkan performa serta respons siswa.",
    "problem": (
        "Materi latihan yang sama diberikan kepada semua siswa. Siswa yang cepat bosan, sedangkan "
        "siswa yang lambat frustrasi karena soal terlalu sulit. Guru juga sulit memantau perubahan "
        "kondisi dari sesi ke sesi dan memilih tingkat kesulitan berikutnya secara konsisten."
    ),
    "goal": (
        "Merancang prototipe yang memperkirakan dampak sesi berikutnya, menerjemahkan kondisi siswa "
        "menjadi tingkat kesulitan yang sesuai, dan mempelajari kebijakan kesulitan dari pengalaman. "
        "Tujuannya menjaga siswa tetap dalam zona tantangan yang produktif."
    ),
    "scenario": (
        "Setiap sesi mencatat akurasi kuis, waktu respons, penggunaan hint, tingkat kesulitan, dan "
        "kenaikan skor pada sesi berikutnya. Pengguna memasukkan kondisi sesi saat ini; sistem "
        "memperkirakan gain, menilai kesulitan yang cocok secara fuzzy, lalu menunjukkan kebijakan "
        "Q-Learning yang dipelajari dari simulasi reward."
    ),
    "data": {
        "dataset": "education/adaptive_learning.csv",
        "description": "20 sesi latihan dengan akurasi, waktu respons, hint, kesulitan, dan gain skor.",
        "columns": "session_id, student_id, quiz_accuracy, response_time_sec, hint_usage, difficulty_level, next_score_gain",
        "limitations": (
            "Data sintetis dan tidak memodelkan motivasi, kelelahan, atau perbedaan individu secara "
            "mendalam. Reward pada simulasi adalah asumsi desain, bukan hasil eksperimen."
        ),
    },
    "input": [
        "Akurasi kuis sesi saat ini.",
        "Waktu respons rata-rata.",
        "Jumlah hint yang dipakai.",
        "Tingkat kesulitan sesi saat ini (untuk model supervised).",
    ],
    "output": [
        "Perkiraan kenaikan skor pada sesi berikutnya.",
        "Rekomendasi tingkat kesulitan dari aturan fuzzy.",
        "Kebijakan kesulitan dari Q-Learning untuk tiap kelompok performa.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Kenaikan skor adalah nilai kontinu dan tersedia data historis, sehingga regresi dapat "
                "memperkirakan dampak kondisi sesi terhadap hasil berikutnya."
            ),
            "role": "Memperkirakan next_score_gain sebagai sinyal awal tentang efektivitas sesi.",
        },
        {
            "id": "fuzzy",
            "reason": (
                "Batas antara 'akurasi rendah' dan 'sedang' tidak tajam. Guru berpikir dengan konsep "
                "seperti 'cukup cepat' atau 'masih rendah', sehingga fuzzy lebih sesuai daripada "
                "threshold kaku."
            ),
            "role": "Menerjemahkan akurasi dan waktu respons menjadi derajat kesesuaian, lalu merekomendasikan level.",
        },
        {
            "id": "q_learning",
            "reason": (
                "Kesulitan yang tepat bergantung pada respons siswa dan berubah dari waktu ke waktu. "
                "Q-Learning dapat mempelajari nilai action (mudah/sedang/sulit) untuk setiap kelompok "
                "kondisi melalui reward."
            ),
            "role": "Mempelajari kebijakan adaptif dari simulasi pengalaman, bukan dari label tetap.",
        },
    ],
    "relationships": [
        {
            "title": "Supervised dan fuzzy: estimasi hasil vs penetapan level",
            "description": (
                "Regresi memperkirakan gain jika kondisi sesi tertentu terjadi. Fuzzy tidak memprediksi "
                "gain; ia memetakan kondisi saat ini ke level kesulitan yang sesuai. Output keduanya "
                "berbeda dan dapat ditampilkan berdampingan tanpa saling menjadi input wajib."
            ),
        },
        {
            "title": "Q-Learning sebagai pembelajaran kebijakan dari pengalaman",
            "description": (
                "Q-Learning memakai reward untuk menilai action pada tiap state performa. Ia tidak "
                "memerlukan fuzzy sebagai langkah awal. Dalam implementasi nyata, reward dapat berasal "
                "dari gain yang diukur, sehingga supervised dan Q-Learning dapat dibandingkan sebagai "
                "dua cara berbeda memanfaatkan sinyal hasil belajar."
            ),
        },
        {
            "title": "Fuzzy dan Q-Learning: alternatif yang dapat dibandingkan",
            "description": (
                "Fuzzy memberi kebijakan yang ditulis pakar dan mudah dijelaskan; Q-Learning memberi "
                "kebijakan yang dipelajari dari data interaksi. Keduanya dapat menghasilkan rekomendasi "
                "berbeda pada kondisi yang sama. Perbedaan itu justru bahan evaluasi: mana yang lebih "
                "sesuai dengan tujuan pembelajaran?"
            ),
        },
    ],
    "demo_note": (
        "Demo memakai satu sesi sebagai input, menampilkan prediksi gain, rekomendasi fuzzy, dan "
        "kebijakan Q-Learning satu langkah untuk kelompok performa yang sesuai."
    ),
}


def _difficulty_system() -> FuzzySystem:
    accuracy = FuzzyVariable(
        "akurasi",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 55)),
            "sedang": FuzzySet("sedang", TriangularMF(40, 65, 90)),
            "tinggi": FuzzySet("tinggi", TriangularMF(75, 100, 100)),
        },
        unit="%",
    )
    response = FuzzyVariable(
        "waktu",
        5,
        120,
        {
            "cepat": FuzzySet("cepat", TriangularMF(5, 5, 45)),
            "sedang": FuzzySet("sedang", TriangularMF(30, 60, 90)),
            "lambat": FuzzySet("lambat", TriangularMF(75, 120, 120)),
        },
        unit="detik",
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
        FuzzyRule((("akurasi", "tinggi"), ("waktu", "cepat")), "sulit"),
        FuzzyRule((("akurasi", "tinggi"), ("waktu", "lambat")), "sedang"),
        FuzzyRule((("akurasi", "tinggi"),), "sulit"),
        FuzzyRule((("akurasi", "sedang"), ("waktu", "cepat")), "sedang"),
        FuzzyRule((("akurasi", "sedang"), ("waktu", "lambat")), "mudah"),
        FuzzyRule((("akurasi", "sedang"),), "sedang"),
        FuzzyRule((("akurasi", "rendah"), ("waktu", "cepat")), "sedang"),
        FuzzyRule((("akurasi", "rendah"), ("waktu", "lambat")), "mudah"),
        FuzzyRule((("akurasi", "rendah"),), "mudah"),
    ]
    return FuzzySystem(
        variables={"akurasi": accuracy, "waktu": response},
        output_variable=level,
        rules=rules,
    )


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Adaptive Learning System: data sesi",
        limit=8,
        columns=["quiz_accuracy", "response_time_sec", "hint_usage", "difficulty_level", "next_score_gain"],
    )
    ui.section("Kondisi sesi saat ini")
    accuracy = ui.ask_float("Akurasi kuis (0-100)", 0, 100, 62)
    response = ui.ask_float("Waktu respons rata-rata dalam detik (5-120)", 5, 120, 55)
    hints = ui.ask_int("Jumlah hint yang dipakai (0-5)", 0, 5, 2)
    difficulty_choice = ui.menu(
        [(1, "Mudah"), (2, "Sedang"), (3, "Sulit")],
        "Tingkat kesulitan sesi saat ini",
    )
    difficulty_level = float(difficulty_choice)

    sample = [accuracy, response, float(hints), difficulty_level]
    mini_linear(
        ui,
        rows,
        ["quiz_accuracy", "response_time_sec", "hint_usage", "difficulty_level"],
        "next_score_gain",
        sample,
        title="Supervised: perkiraan kenaikan skor",
    )
    ui.text(
        "Prediksi gain bersifat estimasi dari pola data. Nilai negatif berarti kombinasi kondisi "
        "ini cenderung diikuti penurunan skor pada data historis."
    )

    system = _difficulty_system()
    result = mini_fuzzy(
        ui,
        system,
        {"akurasi": accuracy, "waktu": response},
        title="Fuzzy: kesulitan yang sesuai",
    )
    level = "mudah" if result.crisp_value < 35 else ("sedang" if result.crisp_value < 65 else "sulit")
    ui.success(f"Rekomendasi fuzzy untuk sesi berikutnya: level {level} (skor {result.crisp_value:.1f}).")
    ui.text(
        "Aturan fuzzy memakai derajat keanggotaan, sehingga akurasi 62 dan 64 dapat menghasilkan "
        "rekomendasi yang sedikit berbeda tanpa lompatan tajam."
    )

    states = ["performa rendah", "performa sedang", "performa tinggi"]
    actions = ["mudah", "sedang", "sulit"]
    reward_table = {
        "performa rendah": {"mudah": 3.0, "sedang": 1.0, "sulit": -2.0},
        "performa sedang": {"mudah": 1.0, "sedang": 3.0, "sulit": 1.0},
        "performa tinggi": {"mudah": -1.0, "sedang": 1.0, "sulit": 3.0},
    }
    bandit = ContextualBandit(
        states, actions, lambda state, action: reward_table[state][action]
    ).train(episodes=600)
    bandit.show(ui, "Q-Learning: kebijakan kesulitan dari pengalaman")
    current_state = (
        "performa rendah" if accuracy < 55 else ("performa sedang" if accuracy < 75 else "performa tinggi")
    )
    ui.success(
        f"Untuk kondisi '{current_state}', kebijakan Q-Learning memilih action "
        f"'{bandit.policy()[current_state]}'."
    )
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Regresi menjawab: seberapa besar gain yang diperkirakan?",
            "Fuzzy menjawab: level apa yang masuk akal menurut aturan pakar?",
            "Q-Learning menjawab: action apa yang memberi reward terbaik menurut pengalaman?",
            "Ketiganya dapat dibandingkan; tidak wajib dijalankan berurutan.",
        ]
    )
