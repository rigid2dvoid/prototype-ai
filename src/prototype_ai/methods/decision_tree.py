"""Pohon keputusan CART sederhana (fitur numerik).

Pemilihan split memakai Gini Impurity atau Entropy/Information Gain. Kode
ditulis manual agar setiap perhitungan dapat ditampilkan pada demonstrasi.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray


def gini_impurity(y: Sequence[Any]) -> float:  # type: ignore[name-defined]
    """Gini = 1 - sum(p_i^2)."""
    labels = list(y)
    if not labels:
        return 0.0
    total = len(labels)
    counts: dict[Any, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return 1.0 - sum((count / total) ** 2 for count in counts.values())


def entropy(y: Sequence[Any]) -> float:  # type: ignore[name-defined]
    """Entropy = -sum(p_i * log2(p_i))."""
    labels = list(y)
    if not labels:
        return 0.0
    total = len(labels)
    counts: dict[Any, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return -sum(
        (count / total) * np.log2(count / total) for count in counts.values() if count
    )


def impurity(y: Sequence[Any], criterion: str = "gini") -> float:  # type: ignore[name-defined]
    if criterion == "gini":
        return gini_impurity(y)
    if criterion == "entropy":
        return entropy(y)
    raise ValueError("criterion harus 'gini' atau 'entropy'.")


def weighted_impurity(
    left: Sequence[Any],  # type: ignore[name-defined]
    right: Sequence[Any],  # type: ignore[name-defined]
    criterion: str = "gini",
) -> float:
    total = len(left) + len(right)
    if total == 0:
        return 0.0
    return (len(left) / total) * impurity(left, criterion) + (
        len(right) / total
    ) * impurity(right, criterion)


def information_gain(
    parent: Sequence[Any],  # type: ignore[name-defined]
    left: Sequence[Any],  # type: ignore[name-defined]
    right: Sequence[Any],  # type: ignore[name-defined]
    criterion: str = "gini",
) -> float:
    return impurity(parent, criterion) - weighted_impurity(left, right, criterion)


@dataclass
class Node:
    """Satu simpul pohon. Simpul daun tidak memiliki fitur dan threshold."""

    n_samples: int
    impurity: float
    value: Any = None
    proba: dict[Any, float] = field(default_factory=dict)
    feature: int | None = None
    threshold: float | None = None
    gain: float = 0.0
    left: Node | None = None
    right: Node | None = None
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


@dataclass
class SplitCandidate:
    feature: int
    feature_name: str
    threshold: float
    gain: float
    left_size: int
    right_size: int
    left_impurity: float
    right_impurity: float
    weighted_child_impurity: float


class DecisionTreeClassifier:
    """Pohon keputusan untuk klasifikasi dengan fitur numerik."""

    def __init__(
        self,
        max_depth: int | None = 4,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        criterion: str = "gini",
    ) -> None:
        if criterion not in {"gini", "entropy"}:
            raise ValueError("criterion harus 'gini' atau 'entropy'.")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.root_: Node | None = None
        self.classes_: list[Any] = []
        self.feature_names_: list[str] = []
        self.feature_importances_: Array | None = None
        self._X: Array | None = None
        self._y_encoded: Array | None = None

    # ---------------------------------------------------------------- training
    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[Any],  # type: ignore[name-defined]
        feature_names: Sequence[str] | None = None,
    ) -> DecisionTreeClassifier:
        X_array = np.asarray(X, dtype=float)
        y_list = list(y)
        if len(X_array) != len(y_list):
            raise ValueError("Jumlah baris X dan y harus sama.")
        if len(X_array) == 0:
            raise ValueError("Dataset kosong.")

        self.classes_ = sorted(set(y_list), key=str)
        class_index = {label: index for index, label in enumerate(self.classes_)}
        self._y_encoded = np.asarray([class_index[label] for label in y_list], dtype=int)
        self._X = X_array
        self.feature_names_ = (
            list(feature_names)
            if feature_names is not None
            else [f"fitur_{index}" for index in range(X_array.shape[1])]
        )
        self.feature_importances_ = np.zeros(X_array.shape[1])

        indices = np.arange(len(X_array))
        self.root_ = self._grow(indices, depth=0)
        total_importance = float(np.sum(self.feature_importances_))
        if total_importance > 0:
            self.feature_importances_ /= total_importance
        return self

    def _grow(self, indices: Array, depth: int) -> Node:
        assert self._X is not None and self._y_encoded is not None
        X = self._X[indices]
        y = self._y_encoded[indices]
        node_impurity = self._impurity_encoded(y)
        counts = np.bincount(y, minlength=len(self.classes_))
        proba = {
            label: float(counts[index] / len(y))
            for index, label in enumerate(self.classes_)
        }
        majority_index = int(np.argmax(counts))
        node = Node(
            n_samples=len(y),
            impurity=node_impurity,
            value=self.classes_[majority_index],
            proba=proba,
            depth=depth,
        )

        should_stop = (
            node_impurity <= 1e-12
            or len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        )
        if should_stop:
            return node

        best = self._best_split(X, y)
        if best is None:
            return node

        left_mask = X[:, best.feature] <= best.threshold
        right_mask = ~left_mask
        left_indices = indices[left_mask]
        right_indices = indices[right_mask]
        if len(left_indices) < self.min_samples_leaf or len(right_indices) < self.min_samples_leaf:
            return node

        # Kontribusi impurity decrease terhadap importance fitur.
        self.feature_importances_[best.feature] += (
            len(indices) / len(self._X)
        ) * node_impurity - (len(indices) / len(self._X)) * best.weighted_child_impurity

        node.feature = best.feature
        node.threshold = best.threshold
        node.gain = best.gain
        node.left = self._grow(left_indices, depth + 1)
        node.right = self._grow(right_indices, depth + 1)
        return node

    def _best_split(self, X: Array, y: Array) -> SplitCandidate | None:
        best: SplitCandidate | None = None
        parent_impurity = self._impurity_encoded(y)
        n_features = X.shape[1]
        for feature in range(n_features):
            values = np.unique(X[:, feature])
            if len(values) < 2:
                continue
            thresholds = (values[:-1] + values[1:]) / 2.0
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                if not left_mask.any() or not right_mask.any():
                    continue
                left_y = y[left_mask]
                right_y = y[right_mask]
                left_imp = self._impurity_encoded(left_y)
                right_imp = self._impurity_encoded(right_y)
                child_imp = (len(left_y) / len(y)) * left_imp + (len(right_y) / len(y)) * right_imp
                gain = parent_impurity - child_imp
                if best is None or gain > best.gain + 1e-12:
                    best = SplitCandidate(
                        feature=feature,
                        feature_name=self.feature_names_[feature],
                        threshold=float(threshold),
                        gain=float(gain),
                        left_size=int(left_mask.sum()),
                        right_size=int(right_mask.sum()),
                        left_impurity=float(left_imp),
                        right_impurity=float(right_imp),
                        weighted_child_impurity=float(child_imp),
                    )
        return best

    def _impurity_encoded(self, y_encoded: Array) -> float:
        if len(y_encoded) == 0:
            return 0.0
        counts = np.bincount(y_encoded, minlength=len(self.classes_))
        probabilities = counts / len(y_encoded)
        if self.criterion == "gini":
            return float(1.0 - np.sum(probabilities**2))
        probabilities = probabilities[probabilities > 0]
        return float(-np.sum(probabilities * np.log2(probabilities)))

    # --------------------------------------------------------------- prediction
    def predict(self, X: Sequence[Sequence[float]]) -> Array:
        X_array = np.asarray(X, dtype=float)
        return np.asarray([self._predict_one(row) for row in X_array])

    def _predict_one(self, row: Array) -> Any:  # type: ignore[name-defined]
        if self.root_ is None:
            raise RuntimeError("Model belum di-fit.")
        node = self.root_
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            node = node.left if row[node.feature] <= node.threshold else node.right
            assert node is not None
        return node.value

    def predict_proba(self, X: Sequence[Sequence[float]]) -> Array:
        X_array = np.asarray(X, dtype=float)
        return np.asarray([self._leaf_for(row).proba for row in X_array])

    def _leaf_for(self, row: Array) -> Node:  # type: ignore[name-defined]
        if self.root_ is None:
            raise RuntimeError("Model belum di-fit.")
        node = self.root_
        while not node.is_leaf:
            assert node.feature is not None and node.threshold is not None
            node = node.left if row[node.feature] <= node.threshold else node.right
            assert node is not None
        return node

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:  # type: ignore[name-defined]
        predictions = self.predict(X)
        return float(np.mean(predictions == np.asarray(y)))

    def decision_path(self, x: Sequence[float]) -> list[dict[str, Any]]:
        """Jejak keputusan satu sampel, dari akar sampai daun."""
        if self.root_ is None:
            raise RuntimeError("Model belum di-fit.")
        row = np.asarray(x, dtype=float)
        node = self.root_
        path: list[dict[str, Any]] = []
        while True:
            if node.is_leaf:
                path.append(
                    {
                        "depth": node.depth,
                        "type": "leaf",
                        "value": node.value,
                        "n_samples": node.n_samples,
                        "proba": node.proba,
                        "impurity": node.impurity,
                    }
                )
                break
            assert node.feature is not None and node.threshold is not None
            condition = row[node.feature] <= node.threshold
            path.append(
                {
                    "depth": node.depth,
                    "type": "split",
                    "feature": self.feature_names_[node.feature],
                    "feature_value": float(row[node.feature]),
                    "threshold": node.threshold,
                    "operator": "<=" if condition else ">",
                    "n_samples": node.n_samples,
                    "impurity": node.impurity,
                    "gain": node.gain,
                }
            )
            node = node.left if condition else node.right
            assert node is not None
        return path

    def export_text(self) -> list[str]:
        if self.root_ is None:
            raise RuntimeError("Model belum di-fit.")
        lines: list[str] = []
        self._export_node(self.root_, prefix="", lines=lines, is_root=True)
        return lines

    def _export_node(self, node: Node, prefix: str, lines: list[str], is_root: bool) -> None:
        if node.is_leaf:
            proba_text = ", ".join(f"{label}: {value:.2f}" for label, value in node.proba.items())
            lines.append(
                f"{prefix}-> {node.value}  (n={node.n_samples}, impurity={node.impurity:.4f}, {proba_text})"
            )
            return
        assert node.feature is not None and node.threshold is not None
        feature = self.feature_names_[node.feature]
        lines.append(
            f"{prefix}[{feature} <= {node.threshold:.4g}]  "
            f"(n={node.n_samples}, impurity={node.impurity:.4f}, gain={node.gain:.4f})"
        )
        self._export_node(node.left, prefix + "   |-- Ya:  ", lines, False)  # type: ignore[arg-type]
        self._export_node(node.right, prefix + "   |-- Tidak: ", lines, False)  # type: ignore[arg-type]

    def root_split_report(self, top_n: int = 5) -> list[SplitCandidate]:
        """Kandidat split terbaik di akar, untuk memperlihatkan proses pemilihan."""
        if self._X is None or self._y_encoded is None:
            raise RuntimeError("Model belum di-fit.")
        parent_impurity = self._impurity_encoded(self._y_encoded)
        candidates: list[SplitCandidate] = []
        X, y = self._X, self._y_encoded
        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for threshold in (values[:-1] + values[1:]) / 2.0:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                if not left_mask.any() or not right_mask.any():
                    continue
                left_imp = self._impurity_encoded(y[left_mask])
                right_imp = self._impurity_encoded(y[right_mask])
                child_imp = (left_mask.sum() / len(y)) * left_imp + (right_mask.sum() / len(y)) * right_imp
                candidates.append(
                    SplitCandidate(
                        feature=feature,
                        feature_name=self.feature_names_[feature],
                        threshold=float(threshold),
                        gain=float(parent_impurity - child_imp),
                        left_size=int(left_mask.sum()),
                        right_size=int(right_mask.sum()),
                        left_impurity=float(left_imp),
                        right_impurity=float(right_imp),
                        weighted_child_impurity=float(child_imp),
                    )
                )
        candidates.sort(key=lambda candidate: candidate.gain, reverse=True)
        return candidates[:top_n]

    def leaf_count(self) -> int:
        def count(node: Node | None) -> int:
            if node is None:
                return 0
            if node.is_leaf:
                return 1
            return count(node.left) + count(node.right)

        return count(self.root_)

    def tree_depth(self) -> int:
        def depth(node: Node | None) -> int:
            if node is None:
                return 0
            if node.is_leaf:
                return node.depth
            return max(depth(node.left), depth(node.right))

        return depth(self.root_)


METHOD_ID = "decision_tree"
NAME = "Decision Tree"
SUMMARY = (
    "Memecah data dengan pertanyaan bertingkat sehingga setiap daun berisi "
    "kelompok yang semakin homogen, lalu menelusuri jalur keputusan untuk prediksi."
)

CONTENT = {
    "tagline": "Model yang keputusannya dapat dibaca sebagai rangkaian pertanyaan.",
    "definition": [
        "Decision Tree adalah model prediktif berbentuk pohon. Setiap simpul internal berisi "
        "pertanyaan tentang satu fitur (misalnya 'kehadiran <= 73,5?'), setiap cabang adalah hasil "
        "jawaban, dan setiap daun berisi prediksi kelas atau nilai.",
        "Pohon dibentuk secara greedy: pada setiap simpul, algoritma memilih split yang paling "
        "menurunkan ketidakmurnian (impurity) data anak. Proses diulang sampai simpul cukup murni "
        "atau batas kedalaman tercapai.",
    ],
    "intuition": [
        "Bayangkan dokter yang mendiagnosis pasien dengan serangkaian pertanyaan: demam tinggi? "
        "batuk kering? ada sesak napas? Setiap jawaban mempersempit kemungkinan. Pohon keputusan "
        "bekerja dengan cara yang mirip, tetapi pertanyaannya dipilih otomatis dari data.",
        "Karena setiap jalur dapat diterjemahkan menjadi aturan IF-THEN, pohon keputusan sering "
        "dipakai ketika pengguna perlu memahami alasan sebuah keputusan, bukan hanya hasilnya.",
    ],
    "problems": [
        "Klasifikasi dengan data tabular dan fitur yang dapat dibandingkan.",
        "Regresi sederhana (decision tree regressor) untuk memprediksi nilai kontinu.",
        "Seleksi fitur dan eksplorasi faktor yang paling berpengaruh.",
        "Membuat aturan keputusan yang dapat diaudit manusia.",
    ],
    "terms": [
        ("Root node", "Simpul paling atas; berisi split pertama untuk seluruh data."),
        ("Decision node", "Simpul internal yang menguji satu fitur dan meneruskan data ke cabang."),
        ("Leaf node", "Simpul akhir yang memberikan prediksi."),
        ("Split", "Pembagian data menjadi dua kelompok berdasarkan threshold."),
        ("Threshold", "Batas nilai fitur, misalnya kehadiran <= 73,5."),
        ("Gini Impurity", "Ukuran ketidakmurnian: 1 - jumlah(p_i²). Nilai 0 berarti murni."),
        ("Entropy", "Ukuran ketidakpastian: -jumlah(p_i log2 p_i). Nilai 0 berarti murni."),
        ("Information Gain", "Penurunan impurity sebelum dan sesudah split."),
        ("Pruning / max_depth", "Pembatasan pohon agar tidak terlalu kompleks dan overfitting."),
        ("Feature importance", "Kontribusi fitur terhadap penurunan impurity di seluruh pohon."),
    ],
    "steps": [
        ("1. Siapkan data", "Gunakan fitur numerik atau ubah kategori menjadi representasi yang dapat diuji."),
        ("2. Hitung impurity simpul", "Untuk klasifikasi, hitung Gini atau Entropy dari distribusi label saat ini."),
        ("3. Uji kandidat split", "Untuk setiap fitur, coba threshold di antara nilai unik yang berurutan."),
        ("4. Hitung information gain", "Kurangi impurity anak berbobot dari impurity induk. Pilih gain terbesar."),
        ("5. Pecah data", "Kirim baris dengan nilai <= threshold ke kiri dan sisanya ke kanan."),
        ("6. Ulangi rekursif", "Bentuk anak selama ada gain, data cukup banyak, dan kedalaman belum melewati batas."),
        ("7. Prediksi", "Telusuri pertanyaan dari akar sampai daun; daun memberikan kelas mayoritas atau probabilitas."),
        ("8. Interpretasi", "Baca jalur keputusan dan feature importance. Periksa apakah aturan masuk akal secara domain."),
    ],
    "example": {
        "scenario": "Memprediksi lulus dari kehadiran, jam belajar, dan nilai awal.",
        "input": "kehadiran = 68, jam belajar = 2,5, nilai awal = 55",
        "output": "prediksi tidak lulus, dengan probabilitas kelas 0 = 1,00",
        "walkthrough": [
            "Akar pohon: 'kehadiran <= 73,5?'. Nilai 68 <= 73,5, jadi data masuk cabang kiri.",
            "Simpul berikutnya: 'jam belajar <= 3?'. Nilai 2,5 <= 3, jadi masuk cabang kiri lagi.",
            "Simpul tersebut adalah daun dengan 8 data latih, semuanya tidak lulus. Prediksi: tidak lulus.",
            "Jalur lengkapnya dapat ditulis sebagai aturan: IF kehadiran <= 73,5 AND jam belajar <= 3 THEN tidak lulus.",
            "Untuk sampel dengan kehadiran 80 dan jam belajar 5, jalur akan berbelok ke kanan dan berakhir di daun lulus.",
        ],
    },
    "pros": [
        "Mudah dijelaskan dan divisualisasikan.",
        "Tidak memerlukan standardisasi fitur.",
        "Dapat menangkap interaksi dan hubungan non-linear.",
        "Berguna untuk seleksi fitur dan komunikasi dengan pakar domain.",
    ],
    "cons": [
        "Pohon dalam mudah overfitting pada data kecil.",
        "Sangat sensitif terhadap perubahan kecil pada data; struktur pohon bisa berubah.",
        "Split berbasis threshold kurang halus untuk hubungan linear.",
        "Pohon tunggal biasanya kurang akurat dibanding ensemble seperti random forest.",
    ],
    "when_fit": [
        "Pengguna perlu memahami alasan keputusan.",
        "Data tabular berukuran kecil sampai sedang.",
        "Ada fitur yang dapat diurutkan atau dibandingkan.",
        "Overfitting dapat dikendalikan dengan max_depth dan min_samples_leaf.",
    ],
    "when_not_fit": [
        "Data sangat bising dan pohon tunggal menjadi tidak stabil.",
        "Fitur berupa teks atau gambar mentah tanpa representasi yang sesuai.",
        "Hubungan antarfitur sangat halus dan linear; model linear mungkin lebih tepat.",
        "Ukuran data sangat besar dan dibutuhkan model dengan regularisasi kuat.",
    ],
    "internal": [
        "Gini untuk distribusi kelas p adalah G = 1 - sum(p_k^2). Jika satu kelas mendominasi, G mendekati 0; "
        "jika dua kelas seimbang, G = 0,5. Entropy memakai logaritma dan mencapai maksimum pada distribusi seragam.",
        "Information gain = impurity(induk) - [n_kiri/n * impurity(kiri) + n_kanan/n * impurity(kanan)]. "
        "Algoritma mencoba semua threshold kandidat dan memilih gain terbesar. Ini adalah pencarian greedy, "
        "bukan pencarian pohon global yang optimal.",
        "Pohon berhenti ketika simpul murni, jumlah sampel kurang dari min_samples_split, atau kedalaman "
        "maksimum tercapai. Tanpa batas, pohon dapat membuat satu daun untuk hampir setiap baris latih.",
        "Feature importance dihitung dari total penurunan impurity yang disebabkan fitur tersebut, "
        "ditimbang dengan proporsi sampel. Nilai ini menjelaskan peran pada pohon, bukan hubungan kausal.",
    ],
}


def run_demo(ui):
    from ..demonstrations.decision_tree_demo import run

    return run(ui)

