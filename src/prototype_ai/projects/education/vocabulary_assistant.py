"""Proyek 6: Vocabulary Learning Assistant."""

from __future__ import annotations

from ...demonstrations.common import (
    ContextualBandit,
    mini_kmeans,
    mini_logistic,
    show_dataset,
)

PROJECT = {
    "id": "vocabulary-assistant",
    "number": 6,
    "name": "Vocabulary Learning Assistant",
    "category": "Pendidikan",
    "summary": "Memperkirakan daya ingat kata, mengelompokkan kata berdasarkan penguasaan, dan menjadwalkan review.",
    "problem": (
        "Pembelajar kosakata sering mengulang kata secara acak. Kata yang sudah dikuasai dibaca "
        "terlalu sering, sedangkan kata yang hampir lupa tidak muncul tepat waktu. Tanpa catatan "
        "penguasaan dan jeda review, pengulangan menjadi tidak efisien."
    ),
    "goal": (
        "Membangun prototipe yang memperkirakan peluang mengingat sebuah kata, mengelompokkan kata "
        "berdasarkan penguasaan dan jeda review, serta memilih waktu review berikutnya melalui "
        "kebijakan yang dipelajari."
    ),
    "scenario": (
        "Dataset memuat 20 kata dengan skor penguasaan, jumlah percobaan, rasio benar, hari sejak "
        "review terakhir, dan status ingat. Pengguna memilih kata; sistem menampilkan peluang ingat, "
        "kelompok kata, dan rekomendasi waktu review."
    ),
    "data": {
        "dataset": "education/vocabulary_progress.csv",
        "description": "20 kata Inggris; fitur penguasaan, percobaan, akurasi, jeda review; label recalled.",
        "columns": "word_id, word, mastery_score, attempts, correct_rate, days_since_review, recalled",
        "limitations": (
            "Status ingat biner dan data sintetis. Model tidak mengukur kualitas pengucapan, konteks "
            "pemakaian, atau perbedaan strategi belajar antarindividu."
        ),
    },
    "input": [
        "Skor penguasaan kata.",
        "Jumlah percobaan dan rasio jawaban benar.",
        "Hari sejak review terakhir.",
    ],
    "output": [
        "Peluang kata masih diingat.",
        "Kelompok kata berdasarkan penguasaan dan jeda review.",
        "Rekomendasi waktu review berikutnya.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Status recalled tersedia sebagai label biner dan berhubungan dengan penguasaan serta "
                "jeda review, sehingga cocok untuk klasifikasi."
            ),
            "role": "Memperkirakan peluang sebuah kata masih diingat.",
        },
        {
            "id": "clustering",
            "reason": (
                "Kata-kata dapat dikelompokkan tanpa label untuk melihat mana yang perlu perhatian, "
                "mana yang stabil, dan mana yang baru mulai dipelajari."
            ),
            "role": "Membentuk kelompok kata berdasarkan penguasaan, jumlah percobaan, dan jeda review.",
        },
        {
            "id": "q_learning",
            "reason": (
                "Waktu review berikutnya adalah keputusan berulang yang dapat dinilai dari hasil "
                "(ingat/tidak). Q-Learning dapat mempelajari action terbaik untuk tiap tingkat penguasaan."
            ),
            "role": "Mempelajari kebijakan interval review dari reward simulasi.",
        },
    ],
    "relationships": [
        {
            "title": "Prediksi recall dan clustering: dua cara memprioritaskan kata",
            "description": (
                "Regresi logistik memberi peluang per kata. Clustering mengelompokkan kata dengan "
                "profil serupa. Keduanya dapat dipakai untuk memilih kata yang perlu direview, tetapi "
                "dengan granularitas berbeda: per kata vs per kelompok."
            ),
        },
        {
            "title": "Q-Learning memakai state penguasaan, bukan prediksi langsung",
            "description": (
                "Kebijakan review dapat dilatih dari state penguasaan dan reward, tanpa memerlukan "
                "keluaran classifier. Jika peluang recall dipakai sebagai bagian dari reward, itu "
                "adalah integrasi opsional yang harus dievaluasi, bukan keharusan."
            ),
        },
        {
            "title": "Clustering dan Q-Learning: profil vs tindakan",
            "description": (
                "Cluster menjelaskan 'kelompok kata ini seperti apa', sedangkan Q-Learning memilih "
                "'apa yang sebaiknya dilakukan'. Keduanya saling melengkapi dalam antarmuka, tetapi "
                "algoritmanya berdiri sendiri."
            ),
        },
    ],
    "demo_note": (
        "Demo memilih satu kata dari dataset, menampilkan peluang ingat, kelompok kata, dan "
        "kebijakan review untuk tingkat penguasaannya."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Vocabulary Learning Assistant: data",
        limit=10,
        columns=["word", "mastery_score", "attempts", "correct_rate", "days_since_review", "recalled"],
    )
    words = [row["word"] for row in rows]
    ui.info("Kata yang tersedia: " + ", ".join(words))
    selected_word = ui.ask("Pilih kata", "analyze").strip().lower()
    row = next((item for item in rows if item["word"].lower() == selected_word), None)
    if row is None:
        row = rows[0]
        selected_word = row["word"]
        ui.warning(f"Kata tidak ditemukan; memakai '{selected_word}'.")

    features = ["mastery_score", "attempts", "correct_rate", "days_since_review"]
    sample = [float(row[name]) for name in features]
    ui.section(f"Kata terpilih: {selected_word}")
    ui.kv(
        [
            ("Penguasaan", f"{row['mastery_score']}/100"),
            ("Percobaan", row["attempts"]),
            ("Rasio benar", row["correct_rate"]),
            ("Hari sejak review", row["days_since_review"]),
            ("Status ingat (label)", "ingat" if row["recalled"] == "1" else "lupa"),
        ]
    )

    logistic = mini_logistic(
        ui,
        rows,
        features,
        "recalled",
        sample,
        label_names={0: "Lupa", 1: "Ingat"},
        title="Supervised: peluang masih ingat",
    )
    probability = float(logistic["probability"])
    ui.info(f"Perkiraan peluang ingat dari model: {probability:.3f}.")
    ui.text(
        "Model memakai pola historis. Peluang tinggi bukan jaminan; kata yang baru saja dipelajari "
        "bisa memiliki penguasaan rendah tetapi masih ingat dalam jangka pendek."
    )

    points = [[float(item[name]) for name in features] for item in rows]
    cluster_result = mini_kmeans(
        ui,
        points,
        features,
        sample=sample,
        k=3,
        title="Clustering: kelompok kata",
    )
    cluster = int(cluster_result["cluster"])
    members = [
        item["word"] for index, item in enumerate(rows) if int(cluster_result["model"].labels_[index]) == cluster
    ]
    ui.info(f"Kata pada cluster {cluster + 1}: {', '.join(members)}")

    states = ["penguasaan rendah", "penguasaan sedang", "penguasaan tinggi"]
    actions = ["review besok", "review 3 hari", "review 1 minggu"]
    rewards = {
        "penguasaan rendah": [3.0, 1.0, -2.0],
        "penguasaan sedang": [1.0, 3.0, 1.0],
        "penguasaan tinggi": [-1.0, 1.0, 3.0],
    }

    def reward(state: str, action: str) -> float:
        return rewards[state][actions.index(action)]

    bandit = ContextualBandit(states, actions, reward).train(episodes=600)
    bandit.show(ui, "Q-Learning: kebijakan waktu review")
    mastery = float(row["mastery_score"])
    state = "penguasaan rendah" if mastery < 55 else ("penguasaan sedang" if mastery < 80 else "penguasaan tinggi")
    ui.success(
        f"Untuk '{selected_word}' dengan {state}, kebijakan memilih '{bandit.policy()[state]}'."
    )
    ui.text(
        "Reward di sini adalah asumsi desain: review terlalu cepat membuang waktu, terlalu lambat "
        "membuat lupa. Pada aplikasi nyata, reward dapat berasal dari hasil review yang sebenarnya."
    )
