"""Proyek 1: Student Performance Analyzer."""

from __future__ import annotations

from ...demonstrations.common import mini_kmeans, mini_logistic, mini_tree, show_dataset

PROJECT = {
    "id": "student-performance",
    "number": 1,
    "name": "Student Performance Analyzer",
    "category": "Pendidikan",
    "summary": "Menganalisis faktor akademik, memprediksi kelulusan, dan mengelompokkan profil mahasiswa.",
    "problem": (
        "Dosen dan pembimbing akademik sering baru menyadari mahasiswa berisiko gagal setelah nilai "
        "akhir keluar. Padahal kehadiran, kebiasaan belajar, dan nilai assessment sebelumnya sudah "
        "tersedia lebih awal. Tanpa alat bantu, sulit melihat mahasiswa mana yang perlu pendampingan "
        "dan faktor apa yang paling perlu dibenahi. Mendiagnosis satu per satu juga memakan waktu."
    ),
    "goal": (
        "Membangun prototipe analisis yang (1) memperkirakan peluang kelulusan seorang mahasiswa, "
        "(2) menjelaskan aturan atau faktor yang mendorong prediksi, dan (3) mengelompokkan mahasiswa "
        "dengan karakteristik belajar serupa agar intervensi dapat dirancang per kelompok. Fokusnya "
        "adalah pemahaman dan prioritas tindakan, bukan menggantikan penilaian dosen."
    ),
    "scenario": (
        "Dataset berisi 24 mahasiswa dengan jam belajar per minggu, persentase kehadiran, nilai "
        "assessment sebelumnya, jam tidur, nilai akhir, dan status lulus. Data sengaja kecil dan "
        "sintetis. Nilai akhir dihitung dari pola yang masuk akal, tetapi hubungan di dalamnya "
        "tidak boleh dianggap kausal. Pengguna dapat memasukkan profil mahasiswa baru dan melihat "
        "hasil ketiga pendekatan."
    ),
    "data": {
        "dataset": "education/student_performance.csv",
        "description": "24 baris; fitur numerik; label biner passed (1 lulus, 0 tidak).",
        "columns": "student_id, study_hours, attendance, prior_score, sleep_hours, final_score, passed",
        "limitations": (
            "Ukuran data sangat kecil, tidak ada informasi latar belakang sosial-ekonomi, dan label "
            "hanya biner. Model ini tidak layak dipakai untuk keputusan akademik nyata tanpa validasi "
            "yang jauh lebih ketat."
        ),
    },
    "input": [
        "Jam belajar per minggu.",
        "Persentase kehadiran.",
        "Nilai assessment sebelumnya.",
        "Opsional: jam tidur dan nilai akhir untuk analisis data historis.",
    ],
    "output": [
        "Peluang lulus beserta prediksi kelas.",
        "Pohon aturan yang menjelaskan jalur keputusan.",
        "Kelompok profil mahasiswa dan karakteristik rata-rata kelompok.",
        "Petunjuk faktor yang perlu diperhatikan, bukan keputusan final.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Status lulus/tidak adalah label yang tersedia, sehingga masalahnya cocok dimodelkan "
                "sebagai klasifikasi biner. Regresi logistik memberi peluang yang dapat dibandingkan "
                "dengan ambang dan mudah dihitung gradiennya."
            ),
            "role": (
                "Menjadi baseline prediktif: memperkirakan peluang kelulusan dan menunjukkan arah "
                "pengaruh fitur setelah standardisasi."
            ),
        },
        {
            "id": "decision_tree",
            "reason": (
                "Dosen perlu memahami alasan sebuah peringatan, bukan hanya angka peluang. Pohon "
                "keputusan menghasilkan aturan IF-THEN yang dapat dibaca dan diperiksa."
            ),
            "role": (
                "Menyediakan model alternatif yang interpretatif untuk memprediksi kelulusan dan "
                "menunjukkan fitur yang paling banyak menurunkan impurity."
            ),
        },
        {
            "id": "clustering",
            "reason": (
                "Tidak semua mahasiswa membutuhkan intervensi yang sama. Clustering membantu menemukan "
                "kelompok dengan pola belajar dan kehadiran serupa tanpa memakai label."
            ),
            "role": (
                "Melakukan profiling kelompok, misalnya kelompok belajar rendah, menengah, dan tinggi, "
                "agar saran pendampingan dapat disesuaikan."
            ),
        },
    ],
    "relationships": [
        {
            "title": "Supervised learning dan decision tree: pendekatan alternatif, bukan tahapan",
            "description": (
                "Keduanya memprediksi label yang sama dari fitur yang sama. Regresi logistik memberi "
                "peluang kontinu dan cocok untuk peringkat risiko; pohon keputusan memberi aturan yang "
                "mudah dibaca. Keduanya dapat dilatih secara terpisah dan dibandingkan akurasi serta "
                "interpretasinya. Tidak ada keharusan menjalankan yang satu sebelum yang lain."
            ),
        },
        {
            "title": "Clustering menangani tugas yang berbeda",
            "description": (
                "Clustering tidak memprediksi kelulusan dan tidak memakai label passed. Ia menjawab "
                "pertanyaan 'kelompok mahasiswa seperti apa yang ada?'. Karena itu, cluster bukan "
                "fitur wajib bagi classifier. Jika suatu saat cluster dipakai sebagai fitur tambahan, "
                "itu adalah keputusan desain terpisah yang harus divalidasi, bukan hubungan otomatis."
            ),
        },
        {
            "title": "Pohon dan cluster saling melengkapi pada tingkat yang berbeda",
            "description": (
                "Pohon memberi penjelasan tingkat individu ('mahasiswa ini masuk daun tidak lulus'), "
                "sedangkan cluster memberi gambaran tingkat kelompok ('kelompok ini rata-rata hadir "
                "60%'). Keduanya dapat disajikan berdampingan kepada pembimbing akademik: satu untuk "
                "kasus spesifik, satu untuk perencanaan intervensi kelompok."
            ),
        },
    ],
    "demo_note": (
        "Demo memasukkan satu profil mahasiswa, lalu menjalankan pohon keputusan, regresi logistik, "
        "dan K-Means pada dataset yang sama. Perhatikan bahwa ketiganya menjawab pertanyaan berbeda."
    ),
}


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Student Performance Analyzer: data",
        limit=8,
        columns=["study_hours", "attendance", "prior_score", "final_score", "passed"],
    )
    ui.section("Profil mahasiswa yang ingin dianalisis")
    sample = [
        ui.ask_float("Jam belajar per minggu (0-12)", 0, 12, 4.0),
        ui.ask_float("Kehadiran (0-100)", 0, 100, 78),
        ui.ask_float("Nilai awal (0-100)", 0, 100, 66),
    ]
    features = ["study_hours", "attendance", "prior_score"]

    ui.text(
        "Langkah 1 memakai pohon keputusan untuk melihat aturan yang berlaku bagi sampel. "
        "Ini bukan langkah prasyarat bagi langkah berikutnya."
    )
    mini_tree(
        ui,
        rows,
        features,
        "passed",
        sample,
        title="Pohon keputusan: aturan kelulusan",
        max_depth=3,
    )

    ui.text(
        "Langkah 2 menjalankan regresi logistik sebagai pembanding. Perhatikan peluang dan akurasi "
        "data uji; model ini tidak memakai aturan pohon."
    )
    mini_logistic(
        ui,
        rows,
        features,
        "passed",
        sample,
        label_names={0: "Tidak lulus", 1: "Lulus"},
        title="Regresi logistik: peluang kelulusan",
    )

    ui.text(
        "Langkah 3 melakukan clustering tanpa label. Tujuannya menemukan kelompok profil, bukan "
        "menentukan lulus/tidak."
    )
    points = [[float(row[name]) for name in features] for row in rows]
    result = mini_kmeans(
        ui,
        points,
        features,
        sample=sample,
        k=3,
        title="K-Means: kelompok profil mahasiswa",
    )
    cluster = int(result["cluster"])
    ui.info(
        f"Sampel berada di cluster {cluster + 1}. Bandingkan rata-rata cluster itu dengan profil "
        "sampel untuk melihat apakah mahasiswa ini mirip kelompok berisiko atau kelompok kuat."
    )
    ui.section("Cara membaca hasil")
    ui.bullet(
        [
            "Pohon keputusan menjawab: aturan apa yang membuat sampel ini diprediksi lulus/tidak?",
            "Regresi logistik menjawab: seberapa besar peluang lulus dan fitur mana yang mendorongnya?",
            "Clustering menjawab: sampel ini paling mirip dengan kelompok mahasiswa yang mana?",
            "Tidak ada urutan wajib; ketiganya adalah lensa berbeda terhadap data yang sama.",
        ]
    )
