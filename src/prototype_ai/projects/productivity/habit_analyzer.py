"""Proyek 11: Personal Habit Analyzer."""

from __future__ import annotations

from ...demonstrations.common import (
    ContextualBandit,
    mini_kmeans,
    mini_logistic,
    show_dataset,
)

PROJECT = {
    "id": "habit-analyzer",
    "number": 11,
    "name": "Personal Habit Analyzer",
    "category": "Produktivitas",
    "summary": "Menganalisis pola kebiasaan, memperkirakan kepatuhan, dan mengeksplorasi strategi pengingat.",
    "problem": (
        "Kebiasaan sering gagal dipertahankan bukan karena kurang niat, tetapi karena kondisi yang "
        "berubah: kurang tidur, beban kerja tinggi, atau streak yang terputus. Tanpa analisis pola, "
        "pengguna sulit tahu kapan harus memberi pengingat dan kapan justru perlu apresiasi."
    ),
    "goal": (
        "Membangun prototipe yang memperkirakan peluang menyelesaikan kebiasaan, mengelompokkan "
        "kondisi harian, dan mengeksplorasi kebijakan pengingat yang sesuai dengan panjang streak."
    ),
    "scenario": (
        "Dataset berisi 30 catatan harian untuk tiga kebiasaan, dengan status selesai, streak, "
        "penggunaan pengingat, jam tidur, dan beban kerja. Pengguna memasukkan kondisi saat ini; "
        "sistem menampilkan peluang selesai, kelompok kondisi, dan kebijakan pengingat."
    ),
    "data": {
        "dataset": "productivity/habit_tracking.csv",
        "description": "30 catatan; tiga kebiasaan; label completed; fitur streak, tidur, beban kerja, reminder.",
        "columns": "date, habit, completed, streak, reminder_used, sleep_hours, workload",
        "limitations": (
            "Data sintetis dan hanya mencakup 10 hari. Hubungan sebab-akibat tidak dapat disimpulkan; "
            "pengingat mungkin berkorelasi dengan kondisi tertentu, bukan menyebabkan kepatuhan."
        ),
    },
    "input": [
        "Panjang streak saat ini.",
        "Jam tidur.",
        "Beban kerja (1-10).",
        "Apakah pengingat digunakan.",
    ],
    "output": [
        "Peluang kebiasaan selesai.",
        "Kelompok kondisi harian dengan profilnya.",
        "Kebijakan pengingat/apresiasi berdasarkan tingkat streak.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Status completed tersedia sebagai label biner dan berhubungan dengan streak, tidur, "
                "beban kerja, serta pengingat."
            ),
            "role": "Memperkirakan peluang menyelesaikan kebiasaan pada kondisi tertentu.",
        },
        {
            "id": "clustering",
            "reason": (
                "Kondisi harian dapat dikelompokkan tanpa label untuk melihat pola seperti hari "
                "berisiko tinggi atau hari mendukung."
            ),
            "role": "Membentuk profil kondisi berdasarkan streak, tidur, beban kerja, dan pengingat.",
        },
        {
            "id": "q_learning",
            "reason": (
                "Pilihan intervensi (tanpa pengingat, pengingat, apresiasi) adalah action yang dapat "
                "dinilai dari respons pengguna. Q-Learning dapat mempelajari kebijakan untuk tiap state streak."
            ),
            "role": "Mempelajari kebijakan intervensi dari reward simulasi.",
        },
    ],
    "relationships": [
        {
            "title": "Prediksi kepatuhan dan profil kondisi",
            "description": (
                "Regresi logistik memberi peluang selesai untuk satu kondisi. Clustering memberi "
                "gambaran kondisi serupa dalam bentuk kelompok. Keduanya memakai fitur yang sama, "
                "tetapi satu memakai label dan satu tidak."
            ),
        },
        {
            "title": "Q-Learning memilih intervensi, bukan memprediksi kepatuhan",
            "description": (
                "Q-Learning tidak memerlukan classifier untuk memilih action. Ia belajar dari reward "
                "yang diberikan setelah intervensi. Peluang dari classifier dapat dipakai sebagai "
                "bahan desain reward, tetapi itu pilihan integrasi, bukan keharusan."
            ),
        },
        {
            "title": "Cluster dan kebijakan saling melengkapi untuk refleksi",
            "description": (
                "Cluster menjelaskan 'kondisi seperti apa yang sedang dihadapi', sedangkan kebijakan "
                "menjelaskan 'intervensi apa yang sebaiknya dicoba'. Pengguna dapat memakai keduanya "
                "untuk merancang eksperimen pribadi."
            ),
        },
    ],
    "demo_note": (
        "Demo memilih satu kebiasaan, memasukkan kondisi, lalu menampilkan peluang selesai, "
        "kelompok kondisi, dan kebijakan intervensi."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Personal Habit Analyzer: data",
        limit=10,
        columns=["date", "habit", "completed", "streak", "reminder_used", "sleep_hours", "workload"],
    )
    habits = sorted({row["habit"] for row in rows})
    habit_choice = ui.menu(
        [(index + 1, habit) for index, habit in enumerate(habits)],
        "Pilih kebiasaan",
    )
    habit = habits[habit_choice - 1]
    ui.section(f"Kondisi untuk kebiasaan: {habit}")
    streak = ui.ask_int("Panjang streak saat ini (0-20)", 0, 20, 3)
    sleep = ui.ask_float("Jam tidur (0-12)", 0, 12, 6.5)
    workload = ui.ask_int("Beban kerja (1-10)", 1, 10, 7)
    reminder = ui.ask_yes_no("Apakah pengingat digunakan?", True)
    sample = [float(streak), sleep, float(workload), 1.0 if reminder else 0.0]

    mini_logistic(
        ui,
        rows,
        ["streak", "sleep_hours", "workload", "reminder_used"],
        "completed",
        sample,
        label_names={0: "Tidak selesai", 1: "Selesai"},
        title="Supervised: peluang kebiasaan selesai",
    )
    ui.text(
        "Peluang ini adalah estimasi dari pola data. Korelasi antara pengingat dan kepatuhan belum "
        "tentu menunjukkan sebab-akibat."
    )

    points = [
        [
            float(row["streak"]),
            float(row["sleep_hours"]),
            float(row["workload"]),
            float(row["reminder_used"]),
        ]
        for row in rows
    ]
    cluster_result = mini_kmeans(
        ui,
        points,
        ["streak", "tidur", "beban", "pengingat"],
        sample=sample,
        k=3,
        title="Clustering: kelompok kondisi",
    )
    cluster = int(cluster_result["cluster"])
    dates = [
        rows[index]["date"]
        for index, label in enumerate(cluster_result["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(f"Kondisi serupa terjadi pada tanggal: {', '.join(sorted(set(dates)))}.")

    states = ["streak rendah", "streak sedang", "streak tinggi"]
    actions = ["tanpa pengingat", "pengingat", "apresiasi"]
    rewards = {
        "streak rendah": [-1.0, 3.0, 1.0],
        "streak sedang": [0.0, 3.0, 2.0],
        "streak tinggi": [1.0, 0.0, 3.0],
    }
    bandit = ContextualBandit(
        states, actions, lambda state, action: rewards[state][actions.index(action)]
    ).train(episodes=600)
    bandit.show(ui, "Q-Learning: kebijakan intervensi")
    state = (
        "streak rendah" if streak < 3 else ("streak sedang" if streak < 7 else "streak tinggi")
    )
    ui.success(
        f"Untuk '{state}', kebijakan memilih '{bandit.policy()[state]}'."
    )
    ui.text(
        "Reward simulasi ini hanyalah asumsi: pengingat membantu saat streak rendah, apresiasi "
        "lebih berguna saat streak tinggi. Pada aplikasi nyata, reward harus diukur dari respons "
        "pengguna dan hasil jangka panjang."
    )
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Supervised memperkirakan peluang selesai untuk kondisi yang dimasukkan.",
            "Clustering menunjukkan kondisi historis yang mirip.",
            "Q-Learning memilih intervensi berdasarkan state streak.",
            "Tidak ada urutan wajib; ketiganya adalah alat refleksi yang berbeda.",
        ]
    )
