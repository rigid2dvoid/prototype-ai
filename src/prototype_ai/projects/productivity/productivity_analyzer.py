"""Proyek 8: Personal Productivity Analyzer."""

from __future__ import annotations

from ...demonstrations.common import mini_fuzzy, mini_kmeans, mini_linear, show_dataset
from ...methods.fuzzy_logic import build_quality_system

PROJECT = {
    "id": "productivity-analyzer",
    "number": 8,
    "name": "Personal Productivity Analyzer",
    "category": "Produktivitas",
    "summary": "Menganalisis pola aktivitas harian, mengelompokkan tipe hari, dan memperkirakan skor fokus.",
    "problem": (
        "Produktivitas tidak hanya soal jumlah jam kerja. Hari dengan banyak rapat dan interupsi bisa "
        "terasa sibuk tetapi menghasilkan sedikit pekerjaan mendalam. Tanpa refleksi berbasis data, "
        "pengguna sulit melihat pola penyebab dan kapan kondisi terbaiknya."
    ),
    "goal": (
        "Membangun prototipe yang mengelompokkan hari berdasarkan pola aktivitas, memperkirakan skor "
        "fokus, dan menilai kualitas hari dengan aturan fuzzy. Tujuannya membantu eksperimen perbaikan "
        "kebiasaan kerja."
    ),
    "scenario": (
        "Dataset berisi 21 hari dengan jam kerja mendalam, jam rapat, jumlah interupsi, jam tidur, "
        "jumlah tugas selesai, dan skor fokus. Pengguna memasukkan profil satu hari dan melihat "
        "kelompok hari, prediksi skor fokus, serta penilaian fuzzy."
    ),
    "data": {
        "dataset": "productivity/productivity_activity.csv",
        "description": "21 hari; fitur aktivitas dan skor fokus kontinu.",
        "columns": "day, deep_work_hours, meetings_hours, interruptions, sleep_hours, tasks_done, focus_score",
        "limitations": (
            "Data sintetis dan berasal dari satu pola. Skor fokus adalah proksi, bukan ukuran "
            "produktivitas objektif. Faktor kesehatan, jenis pekerjaan, dan lingkungan tidak dimodelkan."
        ),
    },
    "input": [
        "Jam kerja mendalam.",
        "Jam rapat.",
        "Jumlah interupsi.",
        "Jam tidur dan jumlah tugas selesai.",
    ],
    "output": [
        "Kelompok tipe hari dan profil rata-ratanya.",
        "Perkiraan skor fokus.",
        "Penilaian kualitas hari dari aturan fuzzy.",
    ],
    "methods": [
        {
            "id": "clustering",
            "reason": (
                "Tipe hari tidak diberikan sebagai label. Clustering dapat menemukan pola alami, "
                "misalnya hari fokus, hari terfragmentasi, dan hari seimbang."
            ),
            "role": "Membentuk profil tipe hari berdasarkan fitur aktivitas.",
        },
        {
            "id": "supervised",
            "reason": (
                "Skor fokus adalah nilai kontinu yang tercatat, sehingga regresi dapat memperkirakan "
                "skor dari pola aktivitas."
            ),
            "role": "Memprediksi skor fokus untuk profil hari baru.",
        },
        {
            "id": "fuzzy",
            "reason": (
                "Kualitas hari dipengaruhi konsep seperti 'fokus tinggi' dan 'interupsi banyak' yang "
                "tidak memiliki batas tegas."
            ),
            "role": "Menilai kualitas hari secara gradual dari fokus, interupsi, dan tidur.",
        },
    ],
    "relationships": [
        {
            "title": "Clustering dan regresi: deskripsi pola vs prediksi nilai",
            "description": (
                "Clustering menjawab 'hari ini bertipe apa?', sedangkan regresi menjawab 'berapa skor "
                "fokusnya?'. Keduanya memakai fitur aktivitas yang sama, tetapi satu tanpa label dan "
                "satu dengan label kontinu. Tidak ada ketergantungan wajib di antara keduanya."
            ),
        },
        {
            "title": "Fuzzy memberi penilaian yang dapat dijelaskan",
            "description": (
                "Aturan fuzzy seperti 'IF fokus tinggi AND interupsi sedikit THEN kualitas baik' "
                "memberi penjelasan kualitatif yang melengkapi angka regresi. Fuzzy dapat berjalan "
                "hanya dengan input aktivitas, tanpa memakai model supervised."
            ),
        },
        {
            "title": "Perbedaan hasil sebagai bahan refleksi",
            "description": (
                "Jika regresi memprediksi skor tinggi tetapi fuzzy menilai kualitas rendah, "
                "periksa aturan yang aktif dan fitur yang berbeda. Perbedaan ini dapat menunjukkan "
                "aspek yang tidak tertangkap model, bukan berarti salah satu algoritma rusak."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan satu profil hari, menampilkan kelompok hari, prediksi skor fokus, dan "
        "penilaian kualitas dari sistem fuzzy."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Personal Productivity Analyzer: data",
        limit=10,
        columns=["day", "deep_work_hours", "meetings_hours", "interruptions", "sleep_hours", "tasks_done", "focus_score"],
    )
    ui.section("Profil hari yang ingin dianalisis")
    deep_work = ui.ask_float("Jam kerja mendalam (0-8)", 0, 8, 4.0)
    meetings = ui.ask_float("Jam rapat (0-6)", 0, 6, 1.0)
    interruptions = ui.ask_int("Jumlah interupsi (0-10)", 0, 10, 2)
    sleep = ui.ask_float("Jam tidur (0-10)", 0, 10, 7.0)
    tasks = ui.ask_int("Jumlah tugas selesai (0-8)", 0, 8, 3)
    sample = [deep_work, meetings, float(interruptions), sleep, float(tasks)]

    points = [
        [
            float(row["deep_work_hours"]),
            float(row["meetings_hours"]),
            float(row["interruptions"]),
            float(row["sleep_hours"]),
            float(row["tasks_done"]),
        ]
        for row in rows
    ]
    cluster_result = mini_kmeans(
        ui,
        points,
        ["deep_work", "meetings", "interruptions", "sleep", "tasks"],
        sample=sample,
        k=3,
        title="Clustering: tipe hari",
    )
    cluster = int(cluster_result["cluster"])
    member_days = [
        rows[index]["day"]
        for index, label in enumerate(cluster_result["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(f"Hari pada cluster {cluster + 1}: hari ke-{', '.join(member_days)}.")

    mini_linear(
        ui,
        rows,
        ["deep_work_hours", "meetings_hours", "interruptions", "sleep_hours", "tasks_done"],
        "focus_score",
        sample,
        title="Supervised: prediksi skor fokus",
    )

    fuzzy_result = mini_fuzzy(
        ui,
        build_quality_system(),
        {"fokus": deep_work, "interupsi": float(interruptions), "tidur": sleep},
        title="Fuzzy: kualitas hari",
    )
    category = fuzzy_result.category(low=40, high=65)
    ui.success(f"Penilaian fuzzy: {fuzzy_result.crisp_value:.1f}/100 ({category}).")
    ui.text(
        "Perhatikan bahwa regresi dan fuzzy memakai fitur yang tidak sepenuhnya sama. Regresi juga "
        "mempertimbangkan rapat dan jumlah tugas; fuzzy menekankan fokus, interupsi, dan tidur."
    )
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Cluster menjawab: hari ini paling mirip dengan tipe hari yang mana?",
            "Regresi menjawab: berapa skor fokus yang diperkirakan?",
            "Fuzzy menjawab: seberapa baik kualitas hari menurut aturan yang dapat dijelaskan?",
            "Gunakan ketiganya untuk eksperimen, misalnya menguji apakah mengurangi interupsi menaikkan skor.",
        ]
    )
