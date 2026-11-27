"""Proyek 12: Smart Expense Planner."""

from __future__ import annotations

from ...demonstrations.common import mini_fuzzy, mini_kmeans, mini_linear, show_dataset
from ...methods.fuzzy_logic import build_budget_system

PROJECT = {
    "id": "expense-planner",
    "number": 12,
    "name": "Smart Expense Planner",
    "category": "Produktivitas",
    "summary": "Menganalisis pola pengeluaran, mengelompokkan transaksi, dan menilai status anggaran.",
    "problem": (
        "Pengeluaran kecil yang sering tidak terasa dapat menghabiskan anggaran sebelum akhir bulan. "
        "Tanpa analisis kategori dan status anggaran, pengguna baru menyadari masalah setelah uang "
        "habis. Rata-rata pengeluaran saja juga tidak menunjukkan kategori mana yang perlu dikendalikan."
    ),
    "goal": (
        "Membangun prototipe yang memperkirakan nominal tipikal, mengelompokkan transaksi berdasarkan "
        "pola pengeluaran, dan menilai status anggaran dengan aturan fuzzy. Tujuannya membantu "
        "perencanaan, bukan menghakimi pengeluaran."
    ),
    "scenario": (
        "Dataset berisi 30 transaksi dengan kategori, nominal, status kebutuhan pokok, dan metode "
        "pembayaran. Pengguna memilih kategori dan memasukkan rencana anggaran; sistem menampilkan "
        "nominal tipikal, kelompok transaksi, dan status anggaran."
    ),
    "data": {
        "dataset": "productivity/expenses.csv",
        "description": "30 transaksi; enam kategori; nominal rupiah; label essential.",
        "columns": "expense_id, date, category, amount, essential, payment_method",
        "limitations": (
            "Data sintetis selama 15 hari dan tidak mencakup pemasukan, tagihan berulang, atau "
            "perubahan harga. Status anggaran hanya ilustrasi."
        ),
    },
    "input": [
        "Kategori pengeluaran.",
        "Nominal yang direncanakan.",
        "Total anggaran dan sisa hari dalam periode.",
    ],
    "output": [
        "Perkiraan nominal tipikal untuk kategori.",
        "Kelompok transaksi berdasarkan nominal dan sifat kebutuhan.",
        "Status anggaran: aman, waspada, atau kritis.",
    ],
    "methods": [
        {
            "id": "supervised",
            "reason": (
                "Nominal transaksi adalah nilai kontinu, sehingga regresi dapat memperkirakan nominal "
                "tipikal dari kategori dan status kebutuhan."
            ),
            "role": "Memberi perkiraan nominal untuk perencanaan kategori.",
        },
        {
            "id": "clustering",
            "reason": (
                "Transaksi dapat dikelompokkan tanpa label untuk melihat pola, misalnya pengeluaran "
                "kecil rutin, kebutuhan besar, dan pengeluaran tidak rutin."
            ),
            "role": "Mengelompokkan transaksi berdasarkan nominal, kategori, dan status kebutuhan.",
        },
        {
            "id": "fuzzy",
            "reason": (
                "Status anggaran tidak berubah tajam pada satu rupiah. Konsep 'pemakaian tinggi' dan "
                "'sisa hari sedikit' lebih tepat dimodelkan secara gradual."
            ),
            "role": "Menilai status anggaran dari persentase pemakaian dan sisa hari.",
        },
    ],
    "relationships": [
        {
            "title": "Regresi memperkirakan, clustering mengelompokkan",
            "description": (
                "Regresi memberi angka nominal tipikal untuk kategori. Clustering memberi kelompok "
                "transaksi dengan pola serupa. Keduanya tidak saling membutuhkan dan menjawab "
                "pertanyaan berbeda: 'berapa kira-kira?' vs 'transaksi ini mirip kelompok mana?'."
            ),
        },
        {
            "title": "Fuzzy menilai anggaran, bukan nominal transaksi",
            "description": (
                "Fuzzy memakai total pemakaian dan sisa hari, bukan prediksi nominal. Ia dapat "
                "berjalan mandiri dan memberi status yang mudah dijelaskan. Prediksi nominal dapat "
                "menjadi masukan perencanaan, tetapi tidak wajib."
            ),
        },
        {
            "title": "Tiga lapis informasi untuk keputusan yang lebih sadar",
            "description": (
                "Nominal tipikal membantu menyusun rencana, cluster membantu melihat pola, dan status "
                "fuzzy membantu memantau anggaran. Pengguna tetap menentukan prioritas berdasarkan "
                "kebutuhan dan nilai pribadi."
            ),
        },
    ],
    "demo_note": (
        "Demo memilih kategori, memasukkan rencana nominal dan anggaran, lalu menampilkan nominal "
        "tipikal, cluster transaksi, dan status anggaran fuzzy."
    ),
}


MONTHLY_BUDGET_DEFAULT = 1_500_000


def run_demo(ui) -> None:
    rows = show_dataset(
        ui,
        PROJECT["data"]["dataset"],
        title="Smart Expense Planner: data",
        limit=10,
        columns=["date", "category", "amount", "essential", "payment_method"],
    )
    categories = sorted({row["category"] for row in rows})
    category_choice = ui.menu(
        [(index + 1, category) for index, category in enumerate(categories)],
        "Pilih kategori pengeluaran",
    )
    category = categories[category_choice - 1]
    category_rows = [row for row in rows if row["category"] == category]
    average = sum(float(row["amount"]) for row in category_rows) / len(category_rows)
    essential = 1.0 if category_rows[0]["essential"] == "1" else 0.0

    ui.section(f"Ringkasan kategori: {category}")
    ui.table(
        ["Transaksi", "Nominal", "Kebutuhan pokok"],
        [
            [row["expense_id"], f"Rp {int(float(row['amount'])):,}", "ya" if row["essential"] == "1" else "tidak"]
            for row in category_rows
        ],
    )
    ui.kv(
        [
            ("Rata-rata aktual", f"Rp {average:,.0f}"),
            ("Jumlah transaksi", str(len(category_rows))),
        ]
    )
    planned = ui.ask_float(
        "Nominal yang direncanakan (Rp)", 1_000, 5_000_000, round(average)
    )
    ui.info(f"Rencana Rp {planned:,.0f} dibandingkan dengan rata-rata kategori Rp {average:,.0f}.")

    transformed = []
    for row in rows:
        transformed.append(
            {
                "category_num": float(categories.index(row["category"])),
                "essential": float(row["essential"]),
                "amount": row["amount"],
            }
        )
    category_num = float(categories.index(category))
    mini_linear(
        ui,
        transformed,
        ["category_num", "essential"],
        "amount",
        [category_num, essential],
        title="Supervised: nominal tipikal",
    )
    ui.text(
        "Regresi memakai kategori sebagai angka urut. Pada data nyata, kategori sebaiknya diwakili "
        "one-hot encoding agar model tidak menganggap urutan kategori sebagai besaran."
    )

    points = [
        [float(row["amount"]), float(row["essential"]), float(categories.index(row["category"]))]
        for row in rows
    ]
    cluster_result = mini_kmeans(
        ui,
        points,
        ["nominal", "essential", "kategori"],
        sample=[planned, essential, category_num],
        k=3,
        title="Clustering: kelompok transaksi",
    )
    cluster = int(cluster_result["cluster"])
    member_ids = [
        rows[index]["expense_id"]
        for index, label in enumerate(cluster_result["model"].labels_)
        if int(label) == cluster
    ]
    ui.info(f"Transaksi pada cluster {cluster + 1}: {', '.join(member_ids)}.")

    budget = ui.ask_float(
        "Total anggaran bulanan (Rp)", 500_000, 10_000_000, MONTHLY_BUDGET_DEFAULT
    )
    days_remaining = ui.ask_int("Sisa hari dalam periode (0-31)", 0, 31, 15)
    spent = sum(float(row["amount"]) for row in rows)
    usage = spent / budget * 100 if budget else 100
    fuzzy_usage = min(100.0, max(0.0, usage))
    fuzzy_result = mini_fuzzy(
        ui,
        build_budget_system(),
        {"pemakaian": fuzzy_usage, "sisa_hari": float(days_remaining)},
        title="Fuzzy: status anggaran",
    )
    status = (
        "aman" if fuzzy_result.crisp_value < 35 else ("waspada" if fuzzy_result.crisp_value < 65 else "kritis")
    )
    ui.success(
        f"Pemakaian Rp {spent:,.0f} dari Rp {budget:,.0f} ({usage:.1f}%), "
        f"sisa {days_remaining} hari -> status {status} (skor {fuzzy_result.crisp_value:.1f})."
    )
    if usage > 100:
        ui.warning("Pemakaian melebihi anggaran; input fuzzy dibatasi pada 100%.")
    if status == "kritis":
        ui.info("Rekomendasi: tahan pengeluaran tidak pokok dan prioritaskan kebutuhan pokok.")
    elif status == "waspada":
        ui.info("Rekomendasi: tetapkan batas per kategori dan pantau transaksi kecil.")
    else:
        ui.info("Rekomendasi: pertahankan pola dan tetap sisihkan dana cadangan.")
    ui.section("Membaca hubungan")
    ui.bullet(
        [
            "Regresi memperkirakan nominal tipikal, bukan total pengeluaran.",
            "Clustering menunjukkan transaksi yang mirip, bukan status anggaran.",
            "Fuzzy menilai anggaran dari pemakaian dan sisa hari.",
            "Keputusan akhir tetap mempertimbangkan kebutuhan dan prioritas pribadi.",
        ]
    )
