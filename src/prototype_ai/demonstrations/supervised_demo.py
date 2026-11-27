"""Demonstrasi interaktif Supervised Learning."""

from __future__ import annotations

import numpy as np

from ..methods.supervised_learning import (
    LinearRegressionGD,
    LogisticRegressionGD,
    StandardScaler,
    accuracy_score,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
    train_test_split,
)
from .common import show_classification_metrics, show_dataset, show_regression_metrics

FEATURES = ["study_hours", "attendance", "prior_score"]
DATASET = "education/student_performance.csv"


def _print_loss_samples(ui, losses: list[float], epochs: int) -> None:
    if not losses:
        return
    points = sorted({1, max(1, epochs // 10), max(1, epochs // 2), epochs})
    rows = []
    for epoch in points:
        index = min(epoch, len(losses)) - 1
        rows.append([epoch, f"{losses[index]:.4f}"])
    ui.table(["Epoch", "Loss"], rows, title="Perkembangan loss (contoh titik)")


def _classification(ui) -> None:
    rows = show_dataset(
        ui,
        DATASET,
        title="Data sebelum pelatihan",
        limit=8,
        columns=["study_hours", "attendance", "prior_score", "final_score", "passed"],
    )
    X = [[float(row[name]) for name in FEATURES] for row in rows]
    y = [int(row["passed"]) for row in rows]

    ui.section("Pengaturan training")
    test_size = ui.ask_float("Proporsi data uji (0,15-0,40)", 0.15, 0.40, 0.25)
    learning_rate = ui.ask_float("Learning rate (0,01-1,0)", 0.01, 1.0, 0.3)
    epochs = ui.ask_int("Jumlah epoch (100-3000)", 100, 3000, 800)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    ui.section("Pembagian data")
    ui.kv(
        [
            ("Total data", str(len(X))),
            ("Training", f"{len(X_train)} baris"),
            ("Testing", f"{len(X_test)} baris"),
            ("Kelas training", f"lulus={sum(y_train)}, tidak={len(y_train) - sum(y_train)}"),
            ("Kelas testing", f"lulus={sum(y_test)}, tidak={len(y_test) - sum(y_test)}"),
        ]
    )
    ui.text(
        "Standardisasi dilakukan setelah split. Rata-rata dan simpangan baku hanya dihitung "
        "dari data training agar informasi data uji tidak bocor ke proses pelatihan."
    )
    means = ", ".join(f"{name}={value:.2f}" for name, value in zip(FEATURES, scaler.mean_))
    ui.info(f"Rata-rata training: {means}")

    model = LogisticRegressionGD(learning_rate=learning_rate, epochs=epochs).fit(
        X_train_scaled, y_train
    )
    ui.section("Proses training")
    ui.text(
        "Setiap epoch menghitung z = Xw + b, mengubahnya menjadi peluang dengan sigmoid, "
        "menghitung log-loss, lalu memperbarui bobot dengan gradient descent."
    )
    _print_loss_samples(ui, model.loss_history_, epochs)

    probabilities = model.predict_proba(X_test_scaled)
    predictions = (probabilities >= 0.5).astype(int)
    ui.section("Prediksi pada data uji")
    table_rows = []
    for index in range(len(y_test)):
        table_rows.append(
            [
                index + 1,
                int(y_test[index]),
                int(predictions[index]),
                f"{probabilities[index]:.3f}",
                "benar" if int(predictions[index]) == int(y_test[index]) else "salah",
            ]
        )
    ui.table(
        ["No", "Aktual", "Prediksi", "Peluang kelas 1", "Hasil"],
        table_rows,
        title="Prediksi vs aktual",
    )
    show_classification_metrics(
        ui,
        [int(value) for value in y_test],
        [int(value) for value in predictions],
        [0, 1],
        {0: "Tidak lulus", 1: "Lulus"},
    )

    majority = max(sum(y_test), len(y_test) - sum(y_test)) / len(y_test)
    ui.kv(
        [
            ("Akurasi model", f"{accuracy_score(y_test, predictions):.3f}"),
            ("Baseline kelas mayoritas", f"{majority:.3f}"),
        ]
    )
    ui.text(
        "Baseline adalah strategi sederhana 'selalu prediksi kelas terbanyak'. Model hanya "
        "berguna jika secara jelas mengalahkan baseline, bukan sekadar terlihat tinggi."
    )

    ui.section("Interpretasi bobot")
    weight_rows = [
        [name, f"{weight:+.3f}"] for name, weight in zip(FEATURES, model.weights_)
    ]
    weight_rows.append(["bias", f"{model.bias_:+.3f}"])
    ui.table(["Fitur (setelah standardisasi)", "Bobot"], weight_rows)
    ui.text(
        "Bobot positif berarti fitur yang lebih tinggi cenderung menaikkan peluang lulus. "
        "Karena fitur sudah distandarkan, besar bobot dapat dibandingkan secara kasar."
    )

    ui.section("Coba prediksi sampel baru")
    sample = [
        ui.ask_float("Jam belajar per minggu (0-24)", 0, 24, 4.5),
        ui.ask_float("Kehadiran (0-100)", 0, 100, 82),
        ui.ask_float("Nilai awal (0-100)", 0, 100, 70),
    ]
    sample_scaled = scaler.transform([sample])
    probability = float(model.predict_proba(sample_scaled)[0])
    ui.kv(
        [
            ("Sampel", f"belajar={sample[0]}, hadir={sample[1]}, nilai awal={sample[2]}"),
            ("z (skor linear)", f"{float((sample_scaled @ model.weights_ + model.bias_)[0]):.3f}"),
            ("Peluang lulus", f"{probability:.3f}"),
            ("Prediksi", "Lulus" if probability >= 0.5 else "Tidak lulus"),
        ]
    )
    ui.info(
        "Ubah salah satu input dan jalankan demo lagi untuk melihat arah perubahan peluang."
    )


def _regression(ui) -> None:
    rows = show_dataset(
        ui,
        DATASET,
        title="Data sebelum pelatihan",
        limit=8,
        columns=["study_hours", "attendance", "prior_score", "sleep_hours", "final_score"],
    )
    features = ["study_hours", "attendance", "prior_score", "sleep_hours"]
    X = [[float(row[name]) for name in features] for row in rows]
    y = [float(row["final_score"]) for row in rows]

    ui.section("Pengaturan training")
    test_size = ui.ask_float("Proporsi data uji (0,15-0,40)", 0.15, 0.40, 0.25)
    learning_rate = ui.ask_float("Learning rate (0,005-0,2)", 0.005, 0.2, 0.05)
    epochs = ui.ask_int("Jumlah epoch (100-3000)", 100, 3000, 1500)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    model = LinearRegressionGD(
        learning_rate=learning_rate, epochs=epochs, standardize=True
    ).fit(X_train, y_train)
    predictions = model.predict(X_test)

    ui.section("Pembagian data dan training")
    ui.kv(
        [
            ("Total data", str(len(X))),
            ("Training / testing", f"{len(X_train)} / {len(X_test)}"),
            ("Target", "final_score"),
        ]
    )
    _print_loss_samples(ui, model.loss_history_, epochs)

    ui.section("Prediksi pada data uji")
    table_rows = []
    for index in range(len(y_test)):
        table_rows.append(
            [
                index + 1,
                f"{y_test[index]:.1f}",
                f"{predictions[index]:.1f}",
                f"{predictions[index] - y_test[index]:+.2f}",
            ]
        )
    ui.table(["No", "Aktual", "Prediksi", "Selisih"], table_rows)
    show_regression_metrics(ui, y_test, predictions)

    baseline = np.full(len(y_test), float(np.mean(y_train)))
    ui.kv(
        [
            ("Baseline MSE (rata-rata training)", f"{mean_squared_error(y_test, baseline):.2f}"),
            ("Model MSE", f"{mean_squared_error(y_test, predictions):.2f}"),
            ("R2 model", f"{r2_score(y_test, predictions):.3f}"),
            ("RMSE model", f"{root_mean_squared_error(y_test, predictions):.2f}"),
        ]
    )
    ui.text(
        "R2 = 1 berarti prediksi sempurna; R2 = 0 berarti model tidak lebih baik daripada "
        "selalu menebak rata-rata. Nilai negatif berarti lebih buruk daripada baseline."
    )

    ui.section("Coba prediksi sampel baru")
    sample = [
        ui.ask_float("Jam belajar per minggu (0-24)", 0, 24, 4.5),
        ui.ask_float("Kehadiran (0-100)", 0, 100, 82),
        ui.ask_float("Nilai awal (0-100)", 0, 100, 70),
        ui.ask_float("Jam tidur (0-12)", 0, 12, 7),
    ]
    prediction = float(model.predict([sample])[0])
    ui.success(f"Perkiraan nilai akhir untuk sampel tersebut: {prediction:.1f}")

    ui.section("Interpretasi koefisien")
    ui.text(
        "Karena fitur distandarkan, koefisien menunjukkan perubahan target untuk kenaikan "
        "satu simpangan baku fitur, dengan fitur lain dianggap tetap."
    )
    ui.table(
        ["Fitur", "Koefisien"],
        [[name, f"{weight:+.2f}"] for name, weight in zip(features, model.weights_)],
    )


def run(ui) -> None:
    ui.title("Demo: Supervised Learning", "Belajar dari data berlabel")
    ui.text(
        "Demonstrasi ini memakai dataset performa mahasiswa. Anda dapat memilih masalah "
        "klasifikasi (lulus/tidak) atau regresi (nilai akhir), mengatur pembagian data dan "
        "parameter training, lalu melihat proses serta evaluasinya."
    )
    choice = ui.menu(
        [
            (1, "Klasifikasi status kelulusan (logistic regression)"),
            (2, "Regresi nilai akhir (linear regression)"),
        ],
        "Pilih jenis tugas",
    )
    if choice == 1:
        _classification(ui)
    else:
        _regression(ui)

    if ui.ask_yes_no("Ulangi demonstrasi supervised learning?", False):
        run(ui)
