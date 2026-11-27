"""Demonstrasi interaktif K-Means clustering."""

from __future__ import annotations

import numpy as np

from ..methods.clustering import KMeans, elbow_values, silhouette_score
from .common import ascii_cluster_plot, fmt, show_dataset


def _assignment_text(points: list[list[float]], labels, centroids) -> str:
    groups: dict[int, list[str]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(
            f"({fmt(points[index][0])}, {fmt(points[index][1])})"
        )
    return " | ".join(
        f"C{cluster + 1}: {', '.join(members)}" for cluster, members in sorted(groups.items())
    )


def run(ui) -> None:
    ui.title("Demo: Unsupervised Learning / K-Means", "Menemukan kelompok dari jarak")
    rows = show_dataset(
        ui,
        "methods/clustering_students.csv",
        title="Data sebelum clustering",
        limit=18,
        columns=["student", "study_hours", "attendance"],
    )
    points = [[float(row["study_hours"]), float(row["attendance"])] for row in rows]
    ascii_cluster_plot(ui, points, title="Sebaran awal (belum ada label cluster)")

    k = ui.ask_int("Jumlah cluster k (2-5)", 2, 5, 3)
    max_iter = ui.ask_int("Maksimum iterasi (1-20)", 1, 20, 10)
    seed = ui.ask_int("Random seed (0-999)", 0, 999, 42)
    model = KMeans(n_clusters=k, max_iter=max_iter, random_state=seed).fit(points)

    ui.section("Centroid awal")
    ui.table(
        ["Centroid", "Jam belajar", "Kehadiran"],
        [
            [f"C{index + 1}", fmt(centroid[0]), fmt(centroid[1])]
            for index, centroid in enumerate(model.initial_centroids_)
        ],
    )
    ui.text(
        "Inisialisasi k-means++ memilih centroid pertama secara acak, lalu memilih centroid "
        "berikutnya dengan peluang sebanding kuadrat jarak ke centroid terdekat."
    )

    ui.section("Riwayat iterasi")
    for iteration in model.history_:
        ui.text(
            f"Iterasi {iteration.number}: inertia={iteration.inertia:.3f}, "
            f"titik berpindah cluster={iteration.changed}"
        )
        ui.table(
            ["Centroid", "Posisi", "Anggota"],
            [
                [
                    f"C{index + 1}",
                    f"({fmt(centroid[0])}, {fmt(centroid[1])})",
                    sum(1 for label in iteration.assignments if int(label) == index),
                ]
                for index, centroid in enumerate(iteration.centroids)
            ],
        )
        ui.info("Assignment: " + _assignment_text(points, iteration.assignments, iteration.centroids))

    ui.section("Hasil akhir")
    profiles = model.cluster_profiles(points, ["jam_belajar", "kehadiran"])
    for profile in profiles:
        ui.kv(
            [
                (f"Cluster {profile['cluster'] + 1}", f"{profile['size']} anggota"),
                (
                    "Rata-rata",
                    ", ".join(
                        f"{name}={fmt(value)}" for name, value in profile["means"].items()
                    ),
                ),
            ]
        )
    ascii_cluster_plot(
        ui,
        points,
        labels=[int(label) for label in model.labels_],
        centroids=[centroid.tolist() for centroid in model.centroids_],
        title="Hasil clustering",
    )
    silhouette = silhouette_score(points, model.labels_)
    ui.kv(
        [
            ("Iterasi berhenti", str(model.n_iter_)),
            ("Inertia akhir", f"{model.inertia_:.3f}"),
            ("Silhouette Score", f"{silhouette:.3f}"),
        ]
    )
    if silhouette > 0.5:
        ui.success("Struktur cluster cukup jelas: titik dekat dengan clusternya dan jauh dari cluster lain.")
    elif silhouette > 0.25:
        ui.info("Struktur cluster moderat; mungkin ada titik di perbatasan.")
    else:
        ui.warning("Struktur cluster lemah; coba k lain atau periksa skala fitur.")

    ui.section("Mengapa data masuk ke cluster tertentu?")
    sample = [
        ui.ask_float("Jam belajar sampel (0-12)", 0, 12, 4.2),
        ui.ask_float("Kehadiran sampel (0-100)", 0, 100, 76),
    ]
    distances = model.distances([sample])[0]
    nearest = int(np.argmin(distances))
    ui.table(
        ["Centroid", "Posisi", "Jarak Euclidean"],
        [
            [
                f"C{index + 1}",
                f"({fmt(centroid[0])}, {fmt(centroid[1])})",
                f"{distance:.3f}",
            ]
            for index, (centroid, distance) in enumerate(zip(model.centroids_, distances))
        ],
    )
    ui.success(
        f"Sampel ({fmt(sample[0])}, {fmt(sample[1])}) masuk cluster {nearest + 1} "
        f"karena jaraknya paling kecil ({distances[nearest]:.3f})."
    )
    ui.text(
        "Jarak dihitung dari selisih setiap fitur. Karena kehadiran memiliki rentang puluhan "
        "dan jam belajar hanya satuan, skala fitur sangat memengaruhi hasil. Pada data nyata, "
        "standardisasi sering diperlukan."
    )

    ui.section("Bagaimana memilih k?")
    values = elbow_values(points, max_k=min(5, len(points) - 1), random_state=seed)
    ui.table(
        ["k", "Inertia"],
        [[k_value, f"{inertia:.2f}"] for k_value, inertia in values],
    )
    ui.text(
        "Inertia selalu turun ketika k bertambah, jadi tidak bisa dipakai sendirian. "
        "Cari titik siku (elbow) atau bandingkan silhouette, lalu pertimbangkan apakah "
        "cluster dapat dijelaskan secara domain."
    )

    if ui.ask_yes_no("Ulangi demonstrasi clustering?", False):
        run(ui)
