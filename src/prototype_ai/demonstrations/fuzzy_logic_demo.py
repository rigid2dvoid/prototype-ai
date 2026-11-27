"""Demonstrasi interaktif Fuzzy Logic (Mamdani)."""

from __future__ import annotations

import numpy as np

from ..methods.fuzzy_logic import FuzzyVariable, build_priority_system


def _show_variables(ui, variables: dict[str, FuzzyVariable], output: FuzzyVariable) -> None:
    rows = []
    for variable in [*variables.values(), output]:
        for name, fuzzy_set in variable.sets.items():
            rows.append(
                [
                    variable.name,
                    f"{variable.minimum:g}-{variable.maximum:g}",
                    name,
                    fuzzy_set.membership.describe(),
                ]
            )
    ui.table(["Variabel", "Rentang", "Himpunan", "Fungsi keanggotaan"], rows)


def _show_aggregation(ui, result, system) -> None:
    output = system.output_variable
    rows = []
    for name in output.sets:
        curve = result.aggregated[name]
        height = float(np.max(curve)) if len(curve) else 0.0
        rows.append([name, f"{height:.3f}", f"{result.output_memberships[name]:.3f}"])
    ui.table(
        ["Himpunan output", "Tinggi setelah clipping", "Keanggotaan di nilai crisp"],
        rows,
    )
    # result.aggregated berisi kurva per himpunan; gabungkan dengan max.
    aggregate_curve = np.zeros_like(result.universe)
    for curve in result.aggregated.values():
        aggregate_curve = np.maximum(aggregate_curve, curve)
    numerator = float(np.sum(result.universe * aggregate_curve))
    denominator = float(np.sum(aggregate_curve))
    ui.kv(
        [
            ("Rumus", "centroid = sum(x * mu(x)) / sum(mu(x))"),
            ("Pembilang", f"{numerator:.2f}"),
            ("Penyebut", f"{denominator:.3f}"),
            ("Nilai crisp", f"{numerator / denominator if denominator else 0:.2f}"),
        ]
    )


def run(ui) -> None:
    ui.title("Demo: Fuzzy Logic", "Fuzzifikasi -> inferensi -> defuzzifikasi")
    ui.text(
        "Kasus: menentukan prioritas tugas dari urgensi, estimasi usaha, dan sisa tenggat. "
        "Aturan fuzzy memakai kata seperti rendah, sedang, tinggi, dekat, dan jauh."
    )
    system = build_priority_system()
    _show_variables(ui, system.variables, system.output_variable)

    while True:
        ui.section("Input crisp")
        urgency = ui.ask_float("Urgensi (0-10)", 0, 10, 9)
        effort = ui.ask_float("Estimasi usaha dalam jam (0-10)", 0, 10, 6)
        deadline = ui.ask_float("Sisa hari menuju tenggat (0-14)", 0, 14, 2)

        result = system.evaluate(
            {"urgensi": urgency, "usaha": effort, "tenggat": deadline}
        )

        ui.section("1. Fuzzifikasi")
        rows = []
        for variable_name, memberships in result.memberships.items():
            for set_name, degree in memberships.items():
                rows.append([variable_name, f"{degree:.3f}", set_name])
        ui.table(["Variabel", "Derajat", "Himpunan"], rows)
        ui.text(
            "Derajat 1 berarti nilai sepenuhnya berada pada himpunan tersebut; 0 berarti tidak "
            "termasuk. Satu nilai dapat menjadi anggota beberapa himpunan sekaligus."
        )

        ui.section("2. Inferensi aturan")
        ui.text(
            "Setiap aturan IF-THEN dihitung kekuatannya. Untuk AND, kekuatan = minimum derajat "
            "anteceden. Baris dengan kekuatan > 0 adalah aturan yang aktif."
        )
        ordered = sorted(result.activations, key=lambda activation: -activation.strength)
        rows = []
        for activation in ordered:
            status = "aktif" if activation.strength > 1e-12 else "tidak aktif"
            rows.append([f"{activation.strength:.3f}", status, activation.description])
        ui.table(["Kekuatan", "Status", "Aturan"], rows)

        active = result.active_rules()
        if active:
            strongest = max(active, key=lambda activation: activation.strength)
            ui.info(
                f"Aturan terkuat: '{strongest.description}' dengan kekuatan {strongest.strength:.3f}."
            )
        else:
            ui.warning("Tidak ada aturan aktif; hasil akan menjadi titik tengah output.")

        ui.section("3. Agregasi dan defuzzifikasi")
        _show_aggregation(ui, result, system)
        ui.text(
            "Setiap himpunan output dipotong setinggi kekuatan aturannya (implikasi min). "
            "Potongan-potongan digabung dengan max, lalu centroid area gabungan dihitung."
        )
        ui.kv(
            [
                ("Skor prioritas", f"{result.crisp_value:.2f} / 100"),
                ("Kategori", result.category()),
            ]
        )
        if result.crisp_value >= 65:
            ui.success("Rekomendasi: kerjakan segera atau jadwalkan di blok waktu pertama.")
        elif result.crisp_value >= 35:
            ui.info("Rekomendasi: masukkan ke jadwal mingguan, pantau tenggatnya.")
        else:
            ui.info("Rekomendasi: tunda dengan aman, tetapi tinjau kembali bila kondisi berubah.")

        ui.text(
            "Perhatikan bahwa output berubah halus ketika input berubah, tidak melompat tajam "
            "seperti aturan threshold biasa."
        )
        if not ui.ask_yes_no("Coba kombinasi input lain?", False):
            break

    if ui.ask_yes_no("Ulangi demonstrasi fuzzy logic dari awal?", False):
        run(ui)
