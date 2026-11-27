"""K-Means sederhana dengan riwayat iterasi dan Silhouette Score.

Implementasi memperlihatkan dua langkah inti: assignment (titik ke centroid
terdekat) dan update (centroid menjadi rata-rata anggota cluster).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def squared_distance(a: Sequence[float], b: Sequence[float]) -> float:
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(difference @ difference)


@dataclass
class KMeansIteration:
    number: int
    centroids: Array
    assignments: Array
    inertia: float
    changed: int


class KMeans:
    """K-Means dengan inisialisasi k-means++ dan pembaruan batch."""

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 100,
        tolerance: float = 1e-6,
        random_state: int = 42,
        init: str = "kmeans++",
    ) -> None:
        if n_clusters < 1:
            raise ValueError("n_clusters harus positif.")
        if init not in {"kmeans++", "random"}:
            raise ValueError("init harus 'kmeans++' atau 'random'.")
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state
        self.init = init
        self.centroids_: Array | None = None
        self.labels_: Array | None = None
        self.inertia_: float = 0.0
        self.n_iter_: int = 0
        self.history_: list[KMeansIteration] = []
        self.initial_centroids_: Array | None = None

    def _initialize(self, X: Array, rng: np.random.Generator) -> Array:
        n_samples = len(X)
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # k-means++: titik pertama acak, titik berikutnya dipilih dengan peluang
        # sebanding dengan kuadrat jarak ke centroid terdekat.
        centroids = [X[rng.integers(0, n_samples)].copy()]
        for _ in range(1, self.n_clusters):
            distances = np.min(
                [np.sum((X - centroid) ** 2, axis=1) for centroid in centroids], axis=0
            )
            total = float(np.sum(distances))
            if total <= 0:
                index = int(rng.integers(0, n_samples))
            else:
                probabilities = distances / total
                index = int(rng.choice(n_samples, p=probabilities))
            centroids.append(X[index].copy())
        return np.asarray(centroids)

    def fit(self, X: Sequence[Sequence[float]]) -> KMeans:
        X_array = np.asarray(X, dtype=float)
        if len(X_array) < self.n_clusters:
            raise ValueError("Jumlah sampel harus >= jumlah cluster.")
        rng = np.random.default_rng(self.random_state)
        self.centroids_ = self._initialize(X_array, rng)
        self.initial_centroids_ = self.centroids_.copy()
        self.history_ = []
        previous_labels: Array | None = None

        for iteration in range(1, self.max_iter + 1):
            # Langkah 1: assignment berdasarkan jarak Euclidean kuadrat.
            distances = np.linalg.norm(
                X_array[:, np.newaxis, :] - self.centroids_[np.newaxis, :, :], axis=2
            )
            labels = np.argmin(distances, axis=1)

            # Langkah 2: update centroid. Cluster kosong dipindah ke titik
            # terjauh dari centroid saat ini agar tidak "mati".
            new_centroids = self.centroids_.copy()
            for cluster in range(self.n_clusters):
                members = X_array[labels == cluster]
                if len(members) > 0:
                    new_centroids[cluster] = members.mean(axis=0)
                else:
                    farthest_index = int(np.argmax(np.min(distances, axis=1)))
                    new_centroids[cluster] = X_array[farthest_index]

            shift = float(
                np.max(np.linalg.norm(new_centroids - self.centroids_, axis=1))
            )
            inertia = float(
                np.sum(np.min(np.linalg.norm(
                    X_array[:, np.newaxis, :] - new_centroids[np.newaxis, :, :], axis=2
                ), axis=1) ** 2)
            )
            changed = (
                0
                if previous_labels is None
                else int(np.sum(labels != previous_labels))
            )
            converged = previous_labels is not None and changed == 0
            self.history_.append(
                KMeansIteration(
                    number=iteration,
                    centroids=new_centroids.copy(),
                    assignments=labels.copy(),
                    inertia=inertia,
                    changed=changed,
                )
            )
            self.centroids_ = new_centroids
            self.labels_ = labels
            self.inertia_ = inertia
            self.n_iter_ = iteration
            previous_labels = labels.copy()

            if shift <= self.tolerance or converged:
                break
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> Array:
        if self.centroids_ is None:
            raise RuntimeError("Model belum di-fit.")
        X_array = np.asarray(X, dtype=float)
        distances = np.linalg.norm(
            X_array[:, np.newaxis, :] - self.centroids_[np.newaxis, :, :], axis=2
        )
        return np.argmin(distances, axis=1)

    def distances(self, X: Sequence[Sequence[float]]) -> Array:
        if self.centroids_ is None:
            raise RuntimeError("Model belum di-fit.")
        X_array = np.asarray(X, dtype=float)
        return np.linalg.norm(
            X_array[:, np.newaxis, :] - self.centroids_[np.newaxis, :, :], axis=2
        )

    def cluster_profiles(
        self, X: Sequence[Sequence[float]], feature_names: Sequence[str]
    ) -> list[dict[str, object]]:
        if self.labels_ is None:
            raise RuntimeError("Model belum di-fit.")
        X_array = np.asarray(X, dtype=float)
        profiles = []
        for cluster in range(self.n_clusters):
            members = X_array[self.labels_ == cluster]
            if len(members) == 0:
                continue
            profiles.append(
                {
                    "cluster": cluster,
                    "size": len(members),
                    "means": {
                        name: float(members[:, index].mean())
                        for index, name in enumerate(feature_names)
                    },
                }
            )
        return profiles


def silhouette_score(X: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Silhouette rata-rata: (b - a) / max(a, b) untuk setiap titik.

    a = jarak rata-rata ke anggota cluster sendiri, b = jarak rata-rata
    terendah ke cluster lain. Nilai mendekati 1 berarti cluster rapat dan
    terpisah; mendekati 0 berarti cluster saling tumpang tindih.
    """
    X_array = np.asarray(X, dtype=float)
    label_array = np.asarray(labels)
    unique_labels = np.unique(label_array)
    if len(unique_labels) < 2 or len(unique_labels) >= len(X_array):
        return 0.0

    pairwise = np.linalg.norm(
        X_array[:, np.newaxis, :] - X_array[np.newaxis, :, :], axis=2
    )
    scores: list[float] = []
    for index in range(len(X_array)):
        own_label = label_array[index]
        own_cluster = np.flatnonzero(label_array == own_label)
        own_cluster = own_cluster[own_cluster != index]
        if len(own_cluster) == 0:
            scores.append(0.0)
            continue
        a = float(np.mean(pairwise[index, own_cluster]))
        b = float(
            min(
                np.mean(pairwise[index, np.flatnonzero(label_array == other)])
                for other in unique_labels
                if other != own_label
            )
        )
        denominator = max(a, b)
        scores.append(0.0 if denominator == 0 else (b - a) / denominator)
    return float(np.mean(scores))


def elbow_values(
    X: Sequence[Sequence[float]],
    max_k: int = 6,
    random_state: int = 42,
) -> list[tuple[int, float]]:
    """Inertia untuk beberapa nilai k, berguna untuk diskusi elbow method."""
    X_array = np.asarray(X, dtype=float)
    values: list[tuple[int, float]] = []
    for k in range(1, min(max_k, len(X_array)) + 1):
        model = KMeans(n_clusters=k, random_state=random_state).fit(X_array)
        values.append((k, model.inertia_))
    return values


METHOD_ID = "clustering"
NAME = "Unsupervised Learning / Clustering"
SUMMARY = (
    "Menemukan kelompok alami dalam data tanpa label dengan mengukur kemiripan "
    "dan memperbarui pusat kelompok secara iteratif."
)

CONTENT = {
    "tagline": "Mencari struktur tanpa jawaban benar yang diberikan lebih dulu.",
    "definition": [
        "Unsupervised learning adalah pembelajaran tanpa label target. Model tidak diberi tahu "
        "'jawaban yang benar'; ia mencari pola, struktur, atau representasi dari data itu sendiri.",
        "Clustering adalah salah satu tugas unsupervised yang paling umum: membagi data menjadi "
        "kelompok sehingga anggota satu kelompok lebih mirip satu sama lain daripada dengan anggota "
        "kelompok lain. K-Means adalah algoritma clustering berbasis centroid yang paling banyak dipakai.",
    ],
    "intuition": [
        "Bayangkan Anda menerima tumpukan kartu tanpa kategori. Anda mulai memisahkan kartu berdasarkan "
        "kemiripan warna, bentuk, atau angka. Tidak ada label benar/salah; yang penting adalah kelompok "
        "yang terbentuk masuk akal dan konsisten.",
        "K-Means melakukan hal serupa secara numerik. Ia menempatkan k pusat (centroid), memasukkan setiap "
        "titik ke pusat terdekat, lalu memindahkan pusat ke rata-rata anggotanya. Dua langkah ini diulang "
        "sampai pembagian stabil.",
    ],
    "problems": [
        "Segmentasi pelanggan atau mahasiswa berdasarkan perilaku.",
        "Pengelompokan dokumen, catatan, atau umpan balik berdasarkan kemiripan teks.",
        "Pengelompokan hari berdasarkan pola aktivitas dan fokus.",
        "Pengelompokan pengeluaran untuk memahami kategori belanja.",
        "Deteksi anomali sederhana: titik yang jauh dari centroid mana pun.",
    ],
    "terms": [
        ("Unsupervised learning", "Pembelajaran tanpa label target."),
        ("Cluster", "Kelompok data yang anggotanya relatif mirip."),
        ("Centroid", "Pusat cluster; pada K-Means berupa rata-rata koordinat anggota."),
        ("Distance", "Ukuran ketidakmiripan, misalnya Euclidean: akar dari jumlah selisih kuadrat."),
        ("Assignment", "Langkah menetapkan setiap titik ke centroid terdekat."),
        ("Update", "Langkah memindahkan centroid ke rata-rata anggota cluster."),
        ("Inertia / SSE", "Jumlah jarak kuadrat semua titik ke centroid cluster-nya; semakin kecil semakin rapat."),
        ("Silhouette Score", "Ukuran seberapa rapat cluster dan seberapa jauh dari cluster lain (-1 sampai 1)."),
        ("k-means++", "Inisialisasi centroid yang menyebar untuk mengurangi hasil buruk."),
        ("Elbow method", "Melihat titik siku penurunan inertia untuk memilih k."),
    ],
    "steps": [
        ("1. Pilih fitur", "Gunakan fitur yang relevan dan skalanya sebanding; standardisasi bila perlu."),
        ("2. Tentukan k", "Tentukan jumlah cluster, misalnya dari domain, elbow method, atau silhouette."),
        ("3. Inisialisasi centroid", "Pilih k titik awal, sebaiknya dengan k-means++."),
        ("4. Assignment", "Hitung jarak setiap titik ke semua centroid dan tetapkan ke yang terdekat."),
        ("5. Update", "Hitung rata-rata anggota setiap cluster dan jadikan centroid baru."),
        ("6. Cek konvergensi", "Ulangi langkah 4-5 sampai keanggotaan tidak berubah atau pergeseran centroid sangat kecil."),
        ("7. Evaluasi", "Gunakan inertia dan silhouette; periksa apakah cluster dapat dijelaskan."),
        ("8. Interpretasi", "Beri nama cluster berdasarkan profil rata-rata fitur, bukan hanya nomor cluster."),
    ],
    "example": {
        "scenario": "Mengelompokkan mahasiswa berdasarkan jam belajar dan kehadiran.",
        "input": "k = 3, 18 titik data dua dimensi",
        "output": "tiga cluster: belajar rendah, sedang, dan tinggi",
        "walkthrough": [
            "Misalnya centroid awal berada di (1,5; 55), (4,0; 80), dan (7,0; 95).",
            "Titik (2,0; 60) berjarak 0,5 ke centroid pertama, sekitar 2,8 ke centroid kedua, dan 6,0 ke centroid ketiga. "
            "Titik masuk cluster pertama.",
            "Setelah semua titik ditetapkan, centroid baru dihitung dari rata-rata anggota masing-masing cluster.",
            "Assignment dan update diulang. Ketika tidak ada titik yang berpindah cluster, algoritma berhenti.",
            "Silhouette Score mengukur apakah titik benar-benar dekat dengan clusternya dan jauh dari cluster lain. "
            "Nilai sekitar 0,6 menunjukkan struktur yang cukup jelas pada data mainan ini.",
        ],
    },
    "pros": [
        "Tidak membutuhkan data berlabel.",
        "Mudah dipahami dan relatif cepat untuk data kecil.",
        "Berguna untuk eksplorasi awal dan segmentasi.",
        "Hasilnya dapat divisualisasikan dan diinterpretasikan sebagai profil kelompok.",
    ],
    "cons": [
        "Jumlah k harus ditentukan pengguna; hasil bisa berbeda untuk k berbeda.",
        "Mengasumsikan cluster berbentuk bulat dan berukuran mirip.",
        "Sensitif terhadap skala fitur, outlier, dan inisialisasi.",
        "Selalu menghasilkan cluster, bahkan jika data sebenarnya tidak berkelompok.",
        "Tidak memberikan label semantik; penamaan cluster tetap membutuhkan penilaian manusia.",
    ],
    "when_fit": [
        "Ingin mengeksplorasi struktur data tanpa label.",
        "Fitur numerik dan skala dapat diseragamkan.",
        "Diharapkan cluster yang relatif kompak dan terpisah.",
        "Tujuan awalnya segmentasi atau ringkasan, bukan prediksi individual.",
    ],
    "when_not_fit": [
        "Data memiliki bentuk cluster yang sangat tidak beraturan atau kepadatan berbeda.",
        "Ada banyak outlier yang tidak ditangani.",
        "Jumlah cluster tidak dapat diinterpretasikan secara bermakna.",
        "Tujuan sebenarnya adalah klasifikasi dengan label yang tersedia.",
    ],
    "internal": [
        "Jarak Euclidean antara titik x dan centroid c adalah ||x - c|| = akar(sum((x_j - c_j)^2)). "
        "Assignment memilih c dengan jarak terkecil. Untuk efisiensi, perbandingan dapat memakai jarak kuadrat.",
        "Update menghitung c_k = (1/|S_k|) sum(x untuk x di S_k). Jika cluster kosong, implementasi demonstrasi "
        "memindahkan centroid ke titik terjauh agar cluster tidak mati.",
        "Inertia = sum ||x - c(x)||^2. Inertia selalu turun atau tetap pada setiap iterasi K-Means, tetapi "
        "algoritma hanya menemukan optimum lokal. Inisialisasi k-means++ memilih titik baru dengan peluang "
        "sebanding kuadrat jarak ke centroid terdekat sehingga pusat awal lebih tersebar.",
        "Silhouette untuk titik i adalah (b - a) / max(a, b), dengan a jarak rata-rata ke cluster sendiri dan "
        "b jarak rata-rata terendah ke cluster lain. Nilai mendekati 1 berarti titik cocok dengan clusternya; "
        "nilai negatif berarti titik mungkin salah cluster.",
    ],
}


def run_demo(ui):
    from ..demonstrations.clustering_demo import run

    return run(ui)

