"""Proyek 7: Intelligent Task Prioritization."""

from __future__ import annotations

from ...demonstrations.common import mini_fuzzy, mini_kmeans, mini_tree, show_dataset
from ...methods.fuzzy_logic import (
    FuzzyRule,
    FuzzySet,
    FuzzySystem,
    FuzzyVariable,
    TriangularMF,
)

PROJECT = {
    "id": "task-prioritization",
    "number": 7,
    "name": "Intelligent Task Prioritization",
    "category": "Produktivitas",
    "summary": "Menentukan prioritas tugas dari urgensi, dampak, usaha, dan tenggat dengan tiga pendekatan.",
    "problem": (
        "Daftar tugas sering terasa sama pentingnya. Tanpa kriteria yang konsisten, pekerjaan yang "
        "mendesak dan berdampak tinggi bisa tertunda oleh tugas kecil yang terasa mudah. Prioritas "
        "yang berubah-ubah juga membuat jadwal sulit disusun."
    ),
    "goal": (
        "Membangun prototipe yang memberi skor prioritas, memprediksi label prioritas berdasarkan "
        "data historis, dan mengelompokkan tugas dengan karakteristik serupa. Tujuannya membantu "
        "pengguna mengambil keputusan yang konsisten dan dapat dijelaskan."
    ),
    "scenario": (
        "Dataset berisi 20 tugas dengan urgensi, dampak, estimasi usaha, sisa tenggat, dan label "
        "prioritas. Pengguna memasukkan satu tugas baru; sistem menampilkan skor fuzzy, prediksi "
        "pohon keputusan, dan kelompok tugas yang mirip."
    ),
    "data": {
        "dataset": "productivity/task_prioritization.csv",
        "description": "20 tugas; empat fitur numerik; label Tinggi/Sedang/Rendah.",
        "columns": "task_id, task, urgency, impact, effort_hours, deadline_days, priority_label",
        "limitations": (
            "Label prioritas dibuat dengan aturan sederhana dan data sintetis. Prioritas nyata juga "
            "dipengaruhi konteks, energi, komitmen, dan ketergantungan antar tugas."
        ),
    },
    "input": [
        "Tingkat urgensi (0-10).",
        "Tingkat dampak (0-10).",
        "Estimasi usaha dalam jam.",
        "Sisa hari menuju tenggat.",
    ],
    "output": [
        "Skor prioritas kontinu dan kategori dari fuzzy.",
        "Prediksi label prioritas dari pohon keputusan.",
        "Kelompok tugas dengan profil serupa.",
    ],
    "methods": [
        {
            "id": "fuzzy",
            "reason": (
                "Urgensi, dampak, dan usaha adalah konsep samar. Aturan fuzzy memungkinkan penilaian "
                "gradual tanpa batas kaku dan mudah disesuaikan."
            ),
            "role": "Menghasilkan skor prioritas 0-100 dan aturan yang dapat dibaca.",
        },
        {
            "id": "supervised",
            "reason": (
                "Data historis memiliki label prioritas, sehingga pohon keputusan dapat mempelajari "
                "pola label dan memberi prediksi yang dapat ditelusuri."
            ),
            "role": "Memprediksi label Tinggi/Sedang/Rendah dari fitur tugas.",
        },
        {
            "id": "clustering",
            "reason": (
                "Tugas dapat memiliki karakteristik serupa meskipun labelnya berbeda. Clustering "
                "membantu melihat kelompok tugas, misalnya 'cepat-mendesak' atau 'besar-tidak-mendesak'."
            ),
            "role": "Mengelompokkan tugas berdasarkan urgensi, dampak, usaha, dan tenggat.",
        },
    ],
    "relationships": [
        {
            "title": "Fuzzy dan pohon: skor kontinu vs label historis",
            "description": (
                "Fuzzy menghitung prioritas dari aturan pakar dan menghasilkan skor kontinu. Pohon "
                "mempelajari label dari data historis dan menghasilkan kelas. Keduanya dapat memberi "
                "jawaban berbeda pada tugas yang sama; perbedaan itu dapat dibandingkan untuk melihat "
                "apakah aturan pakar selaras dengan data."
            ),
        },
        {
            "title": "Clustering menemukan profil, bukan prioritas",
            "description": (
                "Cluster tidak memberi label prioritas. Ia menunjukkan tugas mana yang mirip secara "
                "karakteristik. Hasilnya dapat dipakai untuk menyusun strategi, misalnya menyelesaikan "
                "beberapa tugas cepat dalam satu blok waktu, tanpa mengubah skor fuzzy."
            ),
        },
        {
            "title": "Tiga alat, satu keputusan yang tetap milik pengguna",
            "description": (
                "Skor fuzzy, prediksi pohon, dan profil cluster adalah informasi pendukung. Pengguna "
                "tetap dapat mempertimbangkan konteks yang tidak ada di data. Aplikasi tidak memaksa "
                "ketiganya menjadi satu pipeline otomatis."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan satu tugas, menampilkan skor fuzzy, jalur pohon keputusan, dan kelompok "
        "tugas yang paling mirip."
    ),
}


def _priority_system() -> FuzzySystem:
    urgency = FuzzyVariable(
        "urgensi",
        0,
        10,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 4)),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8)),
            "tinggi": FuzzySet("tinggi", TriangularMF(6, 10, 10)),
        },
    )
    impact = FuzzyVariable(
        "dampak",
        0,
        10,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 4)),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8)),
            "tinggi": FuzzySet("tinggi", TriangularMF(6, 10, 10)),
        },
    )
    effort = FuzzyVariable(
        "usaha",
        0,
        10,
        {
            "kecil": FuzzySet("kecil", TriangularMF(0, 0, 4)),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8)),
            "besar": FuzzySet("besar", TriangularMF(6, 10, 10)),
        },
    )
    deadline = FuzzyVariable(
        "tenggat",
        0,
        14,
        {
            "dekat": FuzzySet("dekat", TriangularMF(0, 0, 5)),
            "sedang": FuzzySet("sedang", TriangularMF(3, 8, 12)),
            "jauh": FuzzySet("jauh", TriangularMF(8, 14, 14)),
        },
        unit="hari",
    )
    priority = FuzzyVariable(
        "prioritas",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 40)),
            "sedang": FuzzySet("sedang", TriangularMF(30, 50, 70)),
            "tinggi": FuzzySet("tinggi", TriangularMF(60, 100, 100)),
        },
    )
    rules = [
        FuzzyRule((("urgensi", "tinggi"), ("dampak", "tinggi")), "tinggi"),
        FuzzyRule((("urgensi", "tinggi"), ("tenggat", "dekat")), "tinggi"),
        FuzzyRule((("urgensi", "tinggi"), ("usaha", "besar")), "tinggi"),
        FuzzyRule((("dampak", "tinggi"), ("tenggat", "dekat")), "tinggi"),
        FuzzyRule((("dampak", "tinggi"), ("usaha", "kecil")), "tinggi"),
        FuzzyRule((("tenggat", "dekat"), ("usaha", "kecil")), "tinggi"),
        FuzzyRule((("urgensi", "sedang"), ("dampak", "sedang")), "sedang"),
        FuzzyRule((("urgensi", "rendah"), ("dampak", "tinggi")), "sedang"),
        FuzzyRule((("urgensi", "sedang"), ("tenggat", "jauh")), "sedang"),
        FuzzyRule((("usaha", "besar"), ("tenggat", "jauh")), "sedang"),
        FuzzyRule((("urgensi", "rendah"), ("dampak", "rendah")), "rendah"),
        FuzzyRule((("urgensi", "rendah"), ("tenggat", "jauh")), "rendah"),
        FuzzyRule((("dampak", "rendah"), ("usaha", "kecil")), "rendah"),
        FuzzyRule((("urgensi", "sedang"),), "sedang"),
    ]
    return FuzzySystem(
        variables={"urgensi": urgency, "dampak": impact, "usaha": effort, "tenggat": deadline},
        output_variable=priority,
        rules=rules,
    )


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Intelligent Task Prioritization: data",
        limit=10,
        columns=["task", "urgency", "impact", "effort_hours", "deadline_days", "priority_label"],
    )
    ui.section("Tugas baru")
    urgency = ui.ask_float("Urgensi (0-10)", 0, 10, 8)
    impact = ui.ask_float("Dampak (0-10)", 0, 10, 7)
    effort = ui.ask_float("Estimasi usaha dalam jam (0-10)", 0, 10, 3)
    deadline = ui.ask_float("Sisa hari menuju tenggat (0-14)", 0, 14, 2)
    sample = [urgency, impact, effort, deadline]

    result = mini_fuzzy(
        ui,
        _priority_system(),
        {"urgensi": urgency, "dampak": impact, "usaha": effort, "tenggat": deadline},
        title="Fuzzy: skor prioritas",
    )
    ui.success(
        f"Skor prioritas {result.crisp_value:.1f}/100 -> kategori {result.category()}. "
        "Perhatikan aturan aktif yang membentuk skor ini."
    )

    ui.text(
        "Pohon keputusan di bawah dilatih dari label historis. Ia dapat menghasilkan prediksi yang "
        "berbeda dari fuzzy karena belajar dari data, bukan dari aturan yang sama."
    )
    mini_tree(
        ui,
        rows,
        ["urgency", "impact", "effort_hours", "deadline_days"],
        "priority_label",
        sample,
        title="Decision Tree: prediksi label prioritas",
        max_depth=3,
    )

    points = [
        [float(row["urgency"]), float(row["impact"]), float(row["effort_hours"]), float(row["deadline_days"])]
        for row in rows
    ]
    cluster_result = mini_kmeans(
        ui,
        points,
        ["urgency", "impact", "effort", "deadline"],
        sample=sample,
        k=3,
        title="Clustering: kelompok karakteristik tugas",
    )
    cluster = int(cluster_result["cluster"])
    members = [
        rows[index]["task"]
        for index, label in enumerate(cluster_result["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(f"Tugas yang mirip dengan sampel (cluster {cluster + 1}): {', '.join(members)}.")
    ui.section("Membaca hasil")
    ui.bullet(
        [
            "Skor fuzzy berasal dari aturan yang ditulis manusia dan memberi nilai kontinu.",
            "Pohon keputusan mempelajari label dari data historis dan memberi jalur aturan.",
            "Cluster menunjukkan tugas yang mirip, bukan tingkat prioritas.",
            "Gunakan perbedaan hasil sebagai bahan refleksi, bukan sebagai kebenaran tunggal.",
        ]
    )
