"""Proyek 9: Smart Schedule Assistant."""

from __future__ import annotations

from ...demonstrations.common import (
    ContextualBandit,
    mini_fuzzy,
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
    "id": "schedule-assistant",
    "number": 9,
    "name": "Smart Schedule Assistant",
    "category": "Produktivitas",
    "summary": "Menilai kelayakan slot waktu, memperkirakan penyelesaian, dan memilih waktu terbaik.",
    "problem": (
        "Menyusun jadwal bukan sekadar mencari slot kosong. Tingkat energi, durasi tugas, dan "
        "kedekatan tenggat memengaruhi apakah pekerjaan benar-benar selesai. Jadwal yang padat di "
        "jam energi rendah sering berakhir dengan penundaan."
    ),
    "goal": (
        "Membangun prototipe yang menilai kelayakan sebuah slot, memperkirakan peluang penyelesaian, "
        "dan mempelajari pilihan waktu (pagi/siang/malam) berdasarkan tingkat energi. Tujuannya "
        "membantu menyusun jadwal yang lebih realistis."
    ),
    "scenario": (
        "Dataset berisi 20 slot jadwal dengan hari, jam mulai, jenis kegiatan, durasi, energi, "
        "tenggat, dan status selesai. Pengguna memasukkan satu slot; sistem menampilkan skor fuzzy, "
        "peluang selesai, dan kebijakan waktu dari Q-Learning."
    ),
    "data": {
        "dataset": "productivity/schedule_assistant.csv",
        "description": "20 slot; fitur waktu, durasi, energi, tenggat; label completed.",
        "columns": "slot_id, day, start_hour, task_type, duration_hours, energy_level, deadline_days, completed",
        "limitations": (
            "Data sintetis dan tidak mencatat konflik jadwal, prioritas tugas lain, atau perubahan "
            "energi sepanjang hari. Model hanya memberi sinyal awal."
        ),
    },
    "input": [
        "Jam mulai slot.",
        "Durasi kegiatan.",
        "Tingkat energi saat slot.",
        "Sisa hari menuju tenggat.",
    ],
    "output": [
        "Skor kelayakan slot dari fuzzy.",
        "Peluang kegiatan selesai.",
        "Kebijakan waktu terbaik untuk tingkat energi tertentu.",
    ],
    "methods": [
        {
            "id": "fuzzy",
            "reason": (
                "Kelayakan slot dipengaruhi konsep seperti 'energi rendah' dan 'durasi panjang' yang "
                "tidak memiliki batas tajam."
            ),
            "role": "Menghasilkan skor kelayakan slot yang dapat dijelaskan melalui aturan.",
        },
        {
            "id": "supervised",
            "reason": (
                "Status selesai tersedia sebagai label, sehingga peluang penyelesaian dapat dipelajari "
                "dari kombinasi durasi, energi, jam, dan tenggat."
            ),
            "role": "Memperkirakan peluang kegiatan selesai pada slot tertentu.",
        },
        {
            "id": "q_learning",
            "reason": (
                "Pemilihan waktu adalah keputusan berulang yang dapat dinilai dari hasil. Q-Learning "
                "dapat mempelajari action waktu terbaik untuk tiap tingkat energi."
            ),
            "role": "Mempelajari kebijakan waktu dari reward simulasi.",
        },
    ],
    "relationships": [
        {
            "title": "Fuzzy menilai slot, supervised memprediksi hasil",
            "description": (
                "Fuzzy memberi skor kelayakan berdasarkan aturan desain. Supervised memberi peluang "
                "selesai berdasarkan data historis. Keduanya menilai slot yang sama dari sumber "
                "pengetahuan berbeda dan dapat dibandingkan."
            ),
        },
        {
            "title": "Q-Learning memilih kebijakan, bukan menilai satu slot",
            "description": (
                "Q-Learning tidak menghitung skor satu slot secara langsung; ia memilih action waktu "
                "untuk suatu state energi. Karena itu, ia menjawab pertanyaan berbeda dari fuzzy dan "
                "supervised, dan tidak wajib memakai keluaran keduanya."
            ),
        },
        {
            "title": "Gabungan informasi tetap transparan",
            "description": (
                "Pengguna dapat melihat skor fuzzy, peluang selesai, dan rekomendasi waktu secara "
                "terpisah. Jika ketiganya tidak sepakat, pengguna dapat memeriksa aturan dan data "
                "yang mendasari masing-masing, bukan menerima satu angka gabungan tanpa penjelasan."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan satu slot, menampilkan kelayakan fuzzy, peluang selesai, dan kebijakan "
        "waktu untuk tingkat energi yang sesuai."
    ),
}


def _slot_system() -> FuzzySystem:
    energy = FuzzyVariable(
        "energi",
        1,
        10,
        {
            "rendah": FuzzySet("rendah", TriangularMF(1, 1, 5)),
            "sedang": FuzzySet("sedang", TriangularMF(3, 6, 8)),
            "tinggi": FuzzySet("tinggi", TriangularMF(7, 10, 10)),
        },
    )
    duration = FuzzyVariable(
        "durasi",
        0.5,
        5,
        {
            "pendek": FuzzySet("pendek", TriangularMF(0.5, 0.5, 2)),
            "sedang": FuzzySet("sedang", TriangularMF(1, 2.5, 4)),
            "panjang": FuzzySet("panjang", TriangularMF(3, 5, 5)),
        },
        unit="jam",
    )
    deadline = FuzzyVariable(
        "tenggat",
        0,
        7,
        {
            "dekat": FuzzySet("dekat", TriangularMF(0, 0, 3)),
            "sedang": FuzzySet("sedang", TriangularMF(1, 4, 6)),
            "jauh": FuzzySet("jauh", TriangularMF(4, 7, 7)),
        },
        unit="hari",
    )
    suitability = FuzzyVariable(
        "kelayakan",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 40)),
            "sedang": FuzzySet("sedang", TriangularMF(30, 55, 75)),
            "tinggi": FuzzySet("tinggi", TriangularMF(65, 100, 100)),
        },
    )
    rules = [
        FuzzyRule((("energi", "tinggi"), ("durasi", "panjang")), "tinggi"),
        FuzzyRule((("energi", "tinggi"), ("tenggat", "dekat")), "tinggi"),
        FuzzyRule((("energi", "sedang"), ("durasi", "pendek")), "tinggi"),
        FuzzyRule((("energi", "rendah"), ("durasi", "panjang")), "rendah"),
        FuzzyRule((("energi", "rendah"), ("tenggat", "jauh")), "rendah"),
        FuzzyRule((("energi", "sedang"),), "sedang"),
        FuzzyRule((("durasi", "panjang"), ("tenggat", "jauh")), "sedang"),
        FuzzyRule((("tenggat", "dekat"), ("durasi", "pendek")), "tinggi"),
        FuzzyRule((("energi", "rendah"),), "rendah"),
        FuzzyRule((("energi", "tinggi"), ("tenggat", "jauh")), "sedang"),
    ]
    return FuzzySystem(
        variables={"energi": energy, "durasi": duration, "tenggat": deadline},
        output_variable=suitability,
        rules=rules,
    )


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Smart Schedule Assistant: data",
        limit=10,
        columns=["day", "start_hour", "task_type", "duration_hours", "energy_level", "deadline_days", "completed"],
    )
    ui.section("Slot yang ingin dinilai")
    start_hour = ui.ask_int("Jam mulai (0-23)", 0, 23, 19)
    duration = ui.ask_float("Durasi kegiatan dalam jam (0,5-5)", 0.5, 5, 2)
    energy = ui.ask_float("Tingkat energi (1-10)", 1, 10, 4)
    deadline = ui.ask_float("Sisa hari menuju tenggat (0-7)", 0, 7, 2)
    sample = [float(start_hour), duration, energy, deadline]

    fuzzy_result = mini_fuzzy(
        ui,
        _slot_system(),
        {"energi": energy, "durasi": duration, "tenggat": deadline},
        title="Fuzzy: kelayakan slot",
    )
    ui.success(
        f"Kelayakan slot {fuzzy_result.crisp_value:.1f}/100 ({fuzzy_result.category()})."
    )

    mini_logistic(
        ui,
        rows,
        ["start_hour", "duration_hours", "energy_level", "deadline_days"],
        "completed",
        sample,
        label_names={0: "Tidak selesai", 1: "Selesai"},
        title="Supervised: peluang kegiatan selesai",
    )
    ui.text(
        "Model supervised memakai data historis; ia dapat menangkap pola yang tidak tertulis di "
        "aturan fuzzy, tetapi juga mewarisi bias data."
    )

    states = ["energi rendah", "energi sedang", "energi tinggi"]
    actions = ["pagi", "siang", "malam"]
    rewards = {
        "energi rendah": [0.0, 2.0, 2.5],
        "energi sedang": [2.0, 3.0, 1.0],
        "energi tinggi": [3.0, 2.0, 1.0],
    }
    bandit = ContextualBandit(
        states, actions, lambda state, action: rewards[state][actions.index(action)]
    ).train(episodes=600)
    bandit.show(ui, "Q-Learning: kebijakan waktu")
    state = (
        "energi rendah" if energy < 4 else ("energi sedang" if energy < 7 else "energi tinggi")
    )
    ui.success(
        f"Untuk '{state}', kebijakan Q-Learning memilih waktu '{bandit.policy()[state]}'."
    )
    ui.text(
        "Reward pada simulasi ini adalah asumsi: energi rendah lebih cocok untuk sesi malam yang "
        "tenang, energi tinggi untuk pagi. Pada data nyata, reward harus berasal dari penyelesaian "
        "dan kualitas hasil."
    )
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Fuzzy menilai kelayakan slot berdasarkan aturan energi, durasi, dan tenggat.",
            "Supervised memperkirakan peluang selesai dari data historis slot.",
            "Q-Learning memilih waktu terbaik untuk tingkat energi, bukan menilai satu slot.",
            "Ketiganya dapat ditampilkan terpisah agar pengguna melihat alasan masing-masing.",
        ]
    )
