"""Demonstrasi interaktif Decision Tree."""

from __future__ import annotations

from ..methods.decision_tree import (
    DecisionTreeClassifier,
    entropy,
    gini_impurity,
)
from .common import fmt, show_dataset

SIMPLE = "methods/decision_tree_sample.csv"
FULL = "education/student_performance.csv"


def _show_impurity(ui, y: list[str], criterion: str) -> None:
    counts: dict[str, int] = {}
    for label in y:
        counts[label] = counts.get(label, 0) + 1
    total = len(y)
    ui.section("Impurity simpul akar")
    ui.table(
        ["Kelas", "Jumlah", "Proporsi"],
        [[label, count, f"{count / total:.3f}"] for label, count in sorted(counts.items())],
    )
    gini = gini_impurity(y)
    ent = entropy(y)
    ui.kv(
        [
            ("Gini", f"{gini:.4f}  (1 - jumlah p^2)"),
            ("Entropy", f"{ent:.4f}  (-jumlah p log2 p)"),
            ("Kriteria aktif", criterion),
        ]
    )


def run(ui) -> None:
    ui.title("Demo: Decision Tree", "Membentuk dan menelusuri pohon keputusan")
    choice = ui.menu(
        [
            (1, "Dataset kecil (12 baris, 2 fitur)"),
            (2, "Dataset performa mahasiswa (24 baris, 3 fitur)"),
        ],
        "Pilih dataset",
    )
    if choice == 1:
        path = SIMPLE
        features = ["study_hours", "attendance"]
    else:
        path = FULL
        features = ["study_hours", "attendance", "prior_score"]
    rows = show_dataset(
        ui, path, title="Data sebelum pembentukan pohon", limit=12, columns=features + ["passed"]
    )
    criterion_choice = ui.menu(
        [(1, "Gini Impurity"), (2, "Entropy / Information Gain")],
        "Pilih kriteria split",
    )
    criterion = "gini" if criterion_choice == 1 else "entropy"
    max_depth = ui.ask_int("Kedalaman maksimum (1-5)", 1, 5, 3)

    X = [[float(row[name]) for name in features] for row in rows]
    y = [row["passed"] for row in rows]
    _show_impurity(ui, y, criterion)

    model = DecisionTreeClassifier(max_depth=max_depth, criterion=criterion).fit(
        X, y, features
    )

    ui.section("Kandidat split terbaik di akar")
    ui.text(
        "Setiap fitur diuji pada threshold di antara nilai unik. Information gain = "
        "impurity induk - impurity anak berbobot. Algoritma memilih gain terbesar."
    )
    candidates = model.root_split_report(top_n=6)
    rows_table = []
    for candidate in candidates:
        rows_table.append(
            [
                candidate.feature_name,
                fmt(candidate.threshold),
                f"{candidate.gain:.4f}",
                f"{candidate.left_size}/{candidate.right_size}",
                f"{candidate.left_impurity:.3f}",
                f"{candidate.right_impurity:.3f}",
            ]
        )
    ui.table(
        ["Fitur", "Threshold", "Gain", "Kiri/Kanan", "Impurity kiri", "Impurity kanan"],
        rows_table,
    )

    ui.section("Pohon yang terbentuk")
    for line in model.export_text():
        ui.code(line)
    ui.kv(
        [
            ("Jumlah daun", str(model.leaf_count())),
            ("Kedalaman aktual", str(model.tree_depth())),
            ("Akurasi data latih", f"{model.score(X, y):.3f}"),
        ]
    )
    ui.text(
        "Pohon berhenti pada daun murni atau ketika batas kedalaman tercapai. "
        "Kedalaman kecil mengurangi overfitting, tetapi dapat membuat underfitting."
    )

    ui.section("Feature importance")
    importance_rows = sorted(
        zip(features, model.feature_importances_), key=lambda item: -item[1]
    )
    ui.table(
        ["Fitur", "Importance"],
        [[name, f"{value:.3f}"] for name, value in importance_rows],
    )

    ui.section("Telusuri satu sampel")
    sample = []
    defaults = [4.5, 80, 70]
    limits = [(0, 12), (0, 100), (0, 100)]
    labels = ["Jam belajar", "Kehadiran (%)", "Nilai awal"]
    for index, feature in enumerate(features):
        sample.append(
            ui.ask_float(
                labels[index] if index < len(labels) else feature,
                limits[index][0],
                limits[index][1],
                defaults[index],
            )
        )

    path_steps = model.decision_path(sample)
    ui.text("Jejak dari akar sampai daun:")
    for step in path_steps:
        if step["type"] == "split":
            ui.bullet(
                [
                    f"Kedalaman {step['depth']}: {step['feature']} = "
                    f"{fmt(step['feature_value'])}; uji {step['operator']} "
                    f"{fmt(step['threshold'])}. "
                    f"n={step['n_samples']}, impurity={step['impurity']:.4f}, gain={step['gain']:.4f}"
                ]
            )
        else:
            proba_text = ", ".join(
                f"{label}: {value:.2f}" for label, value in step["proba"].items()
            )
            ui.bullet(
                [
                    f"Daun: prediksi {step['value']} dengan probabilitas {{{proba_text}}}; "
                    f"n={step['n_samples']}"
                ]
            )
    ui.success(
        f"Prediksi akhir: {model.predict([sample])[0]}. "
        "Angka pada daun adalah proporsi kelas pada data latih yang mencapai daun tersebut."
    )
    ui.info(
        "Perhatikan bahwa impurity 0 pada daun berarti semua data latih di daun itu memiliki kelas yang sama."
    )
    ui.blank()
    ui.text(
        "Pohon dapat berubah cukup banyak jika data berubah sedikit. Pada praktiknya, "
        "max_depth, min_samples_leaf, dan pemangkasan (pruning) dipakai untuk menstabilkan model."
    )

    if ui.ask_yes_no("Ulangi demonstrasi decision tree?", False):
        run(ui)
