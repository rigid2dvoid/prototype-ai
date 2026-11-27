"""Implementasi dasar Supervised Learning dengan NumPy.

Model sengaja ditulis eksplisit (bukan pembungkus scikit-learn) agar proses
perhitungan gradien, loss, dan evaluasi dapat ditampilkan pada demonstrasi.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray


def sigmoid(z: Array) -> Array:
    """Fungsi logistik yang stabil secara numerik."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def train_test_split(
    X: Sequence[Sequence[float]],
    y: Sequence[float] | Sequence[str],
    test_size: float = 0.25,
    random_state: int = 42,
    shuffle: bool = True,
    stratify: Sequence[Any] | None = None,  # type: ignore[name-defined]
) -> tuple[Array, Array, Array, Array]:
    """Bagi data menjadi train/test.

    ``stratify`` menjaga proporsi kelas. Implementasi sengaja sederhana: data
    diacak per kelas lalu dipotong, bukan meniru seluruh opsi scikit-learn.
    """
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y)
    n_samples = len(X_array)
    if n_samples < 2:
        raise ValueError("Butuh minimal dua sampel untuk membagi data.")
    if not 0 < test_size < 1:
        raise ValueError("test_size harus berada di antara 0 dan 1.")

    rng = np.random.default_rng(random_state)
    n_test = max(1, int(round(n_samples * test_size)))
    n_test = min(n_test, n_samples - 1)

    if stratify is not None:
        strat = np.asarray(stratify)
        if len(strat) != n_samples:
            raise ValueError("Panjang stratify harus sama dengan jumlah sampel.")
        train_indices: list[int] = []
        test_indices: list[int] = []
        for label in np.unique(strat):
            class_indices = np.flatnonzero(strat == label)
            rng.shuffle(class_indices)
            class_test = max(1, int(round(len(class_indices) * test_size)))
            class_test = min(class_test, max(1, len(class_indices) - 1))
            test_indices.extend(class_indices[:class_test].tolist())
            train_indices.extend(class_indices[class_test:].tolist())
        # Jika pembulatan menghasilkan test terlalu banyak/sedikit, sesuaikan.
        if not train_indices:
            train_indices.append(test_indices.pop())
        if not test_indices:
            test_indices.append(train_indices.pop())
        train_indices = np.asarray(train_indices)
        test_indices = np.asarray(test_indices)
        rng.shuffle(train_indices)
        rng.shuffle(test_indices)
    else:
        indices = np.arange(n_samples)
        if shuffle:
            rng.shuffle(indices)
        test_indices = indices[:n_test]
        train_indices = indices[n_test:]

    return X_array[train_indices], X_array[test_indices], y_array[train_indices], y_array[test_indices]


class StandardScaler:
    """Standarisasi fitur: (x - mean) / std."""

    def __init__(self) -> None:
        self.mean_: Array | None = None
        self.std_: Array | None = None

    def fit(self, X: Sequence[Sequence[float]]) -> StandardScaler:
        X_array = np.asarray(X, dtype=float)
        self.mean_ = X_array.mean(axis=0)
        std = X_array.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X: Sequence[Sequence[float]]) -> Array:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler belum di-fit.")
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X: Sequence[Sequence[float]]) -> Array:
        return self.fit(X).transform(X)


class LogisticRegressionGD:
    """Regresi logistik biner dengan gradient descent batch penuh."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 500) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights_: Array | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> LogisticRegressionGD:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float).reshape(-1)
        if len(X_array) != len(y_array):
            raise ValueError("Jumlah baris X dan y harus sama.")
        if set(np.unique(y_array)) - {0.0, 1.0}:
            raise ValueError("LogisticRegressionGD hanya menerima label 0/1.")

        n_samples, n_features = X_array.shape
        self.weights_ = np.zeros(n_features)
        self.bias_ = 0.0
        self.loss_history_ = []

        for _ in range(self.epochs):
            # Forward: z = Xw + b, p = sigmoid(z)
            probabilities = sigmoid(X_array @ self.weights_ + self.bias_)
            # Gradien log-loss: dL/dw = X^T (p - y) / n
            error = probabilities - y_array
            gradient_w = X_array.T @ error / n_samples
            gradient_b = float(np.mean(error))
            self.weights_ -= self.learning_rate * gradient_w
            self.bias_ -= self.learning_rate * gradient_b
            self.loss_history_.append(float(log_loss(y_array, probabilities)))
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> Array:
        if self.weights_ is None:
            raise RuntimeError("Model belum di-fit.")
        return sigmoid(np.asarray(X, dtype=float) @ self.weights_ + self.bias_)

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> Array:
        return (self.predict_proba(X) >= threshold).astype(int)


class LinearRegressionGD:
    """Regresi linear dengan gradient descent dan standardisasi fitur internal."""

    def __init__(
        self,
        learning_rate: float = 0.05,
        epochs: int = 800,
        standardize: bool = True,
    ) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.standardize = standardize
        self.scaler_: StandardScaler | None = None
        self.weights_: Array | None = None
        self.bias_: float = 0.0
        self.loss_history_: list[float] = []

    def _prepare(self, X: Sequence[Sequence[float]]) -> Array:
        X_array = np.asarray(X, dtype=float)
        if self.standardize:
            if self.scaler_ is None:
                raise RuntimeError("Scaler belum di-fit.")
            return self.scaler_.transform(X_array)
        return X_array

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> LinearRegressionGD:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float).reshape(-1)
        if len(X_array) != len(y_array):
            raise ValueError("Jumlah baris X dan y harus sama.")
        if self.standardize:
            self.scaler_ = StandardScaler().fit(X_array)
            X_array = self.scaler_.transform(X_array)

        n_samples, n_features = X_array.shape
        self.weights_ = np.zeros(n_features)
        self.bias_ = float(np.mean(y_array))
        self.loss_history_ = []

        for _ in range(self.epochs):
            predictions = X_array @ self.weights_ + self.bias_
            errors = predictions - y_array
            # Gradien MSE: dL/dw = 2 X^T (pred - y) / n
            gradient_w = 2.0 * X_array.T @ errors / n_samples
            gradient_b = 2.0 * float(np.mean(errors))
            self.weights_ -= self.learning_rate * gradient_w
            self.bias_ -= self.learning_rate * gradient_b
            self.loss_history_.append(float(np.mean(errors**2)))
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> Array:
        if self.weights_ is None:
            raise RuntimeError("Model belum di-fit.")
        return self._prepare(X) @ self.weights_ + self.bias_


def log_loss(y_true: Sequence[float], probabilities: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:  # type: ignore[name-defined]
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) == 0:
        return 0.0
    return float(np.mean(y_t == y_p))


def confusion_matrix(
    y_true: Sequence[Any],  # type: ignore[name-defined]
    y_pred: Sequence[Any],  # type: ignore[name-defined]
    labels: Sequence[Any] | None = None,  # type: ignore[name-defined]
) -> tuple[list[Any], Array]:  # type: ignore[name-defined]
    """Matriks konfusi generik dengan urutan label yang dapat ditentukan."""
    y_t = list(y_true)
    y_p = list(y_pred)
    if labels is None:
        labels = sorted(set(y_t) | set(y_p), key=str)
    label_list = list(labels)
    index = {label: position for position, label in enumerate(label_list)}
    matrix = np.zeros((len(label_list), len(label_list)), dtype=int)
    for actual, predicted in zip(y_t, y_p):
        if actual in index and predicted in index:
            matrix[index[actual], index[predicted]] += 1
    return label_list, matrix


def precision_recall_f1(
    y_true: Sequence[Any],  # type: ignore[name-defined]
    y_pred: Sequence[Any],  # type: ignore[name-defined]
    positive: Any = 1,  # type: ignore[name-defined]
) -> dict[str, float]:
    """Presisi, recall, dan F1 untuk satu kelas positif."""
    true_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == positive and predicted == positive)
    false_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual != positive and predicted == positive)
    false_negative = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == positive and predicted != positive)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
    }


def mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    errors = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.mean(errors**2))


def root_mean_squared_error(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    total = float(np.sum((y - y.mean()) ** 2))
    if total == 0:
        return 0.0
    residual = float(np.sum((y - prediction) ** 2))
    return 1.0 - residual / total


@dataclass
class TrainingSummary:
    """Ringkasan kecil agar demo dapat menampilkan proses secara konsisten."""

    train_size: int
    test_size: int
    feature_names: list[str]
    loss_history: list[float] = field(default_factory=list)


METHOD_ID = "supervised"
NAME = "Supervised Learning"
SUMMARY = (
    "Belajar memetakan input ke output dari contoh berlabel, lalu mengukur "
    "seberapa baik model bekerja pada data yang belum pernah dilihat."
)

CONTENT = {
    "tagline": "Belajar dari contoh yang sudah memiliki jawaban.",
    "definition": [
        "Supervised learning adalah pendekatan machine learning yang mempelajari hubungan "
        "antara input (fitur) dan output (label) dari sekumpulan contoh yang sudah berlabel. "
        "Tujuannya adalah menghasilkan model yang dapat memprediksi label untuk data baru.",
        "Secara matematis, model mencari fungsi f sehingga f(X) sedekat mungkin dengan y. "
        "Proses mencari f disebut training, sedangkan pemakaian f pada data baru disebut prediction.",
    ],
    "intuition": [
        "Bayangkan seorang tutor yang sudah melihat ratusan contoh soal beserta jawabannya. "
        "Dari contoh itu, tutor menemukan pola: mahasiswa dengan kehadiran tinggi dan jam belajar "
        "cukup cenderung lulus. Pola tersebut kemudian dipakai untuk menebak status mahasiswa baru.",
        "Model tidak 'memahami' arti kehadiran seperti manusia. Model hanya menyesuaikan parameter "
        "agar kesalahan prediksi pada data latih mengecil. Karena itu, kualitas data dan pemilihan "
        "fitur sangat menentukan hasil.",
    ],
    "problems": [
        "Klasifikasi: memprediksi kategori diskret, misalnya lulus/tidak lulus, sentimen positif/negatif, atau jenis dokumen.",
        "Regresi: memprediksi nilai kontinu, misalnya nilai akhir, jumlah pengeluaran, atau skor fokus.",
        "Peringkat/penilaian: memperkirakan peluang suatu kejadian, misalnya peluang menjawab benar.",
        "Deteksi pola terlabel: mengenali apakah suatu transaksi termasuk kategori tertentu.",
    ],
    "terms": [
        ("Feature (fitur)", "Atribut input yang digunakan model, misalnya jam belajar dan kehadiran."),
        ("Label / target", "Output yang ingin diprediksi, misalnya status lulus (1/0)."),
        ("Training set", "Bagian data yang dipakai untuk menyesuaikan parameter model."),
        ("Test set", "Bagian data yang disisihkan dan hanya dipakai untuk evaluasi akhir."),
        ("Parameter", "Nilai yang dipelajari model, misalnya bobot dan bias pada regresi logistik."),
        ("Hyperparameter", "Nilai yang ditentukan sebelum training, misalnya learning rate dan jumlah epoch."),
        ("Loss function", "Ukuran kesalahan yang diminimalkan selama training."),
        ("Epoch", "Satu kali proses melihat seluruh data latih."),
        ("Overfitting", "Model terlalu hafal data latih sehingga buruk pada data baru."),
        ("Underfitting", "Model terlalu sederhana sehingga gagal menangkap pola bahkan pada data latih."),
        ("Confusion matrix", "Tabel jumlah prediksi benar/salah untuk setiap kelas."),
        ("Precision, recall, F1", "Ukuran kualitas klasifikasi, terutama saat kelas tidak seimbang."),
        ("MAE, MSE, RMSE, R²", "Ukuran kesalahan untuk masalah regresi."),
    ],
    "steps": [
        ("1. Rumuskan pertanyaan", "Tentukan apakah masalahnya klasifikasi atau regresi, apa labelnya, dan bagaimana keberhasilan diukur."),
        ("2. Kumpulkan dan periksa data", "Pastikan setiap baris memiliki fitur dan label. Periksa nilai hilang, duplikat, dan pencilan."),
        ("3. Preprocessing", "Ubah data kategorikal menjadi angka, tangani nilai hilang, dan standarkan skala fitur bila memakai model berbasis jarak/gradien."),
        ("4. Bagi data", "Pisahkan training dan testing, misalnya 75% dan 25%. Untuk keputusan model, gunakan validation set atau cross-validation."),
        ("5. Pilih model", "Mulai dari model sederhana yang mudah dijelaskan, seperti regresi logistik atau pohon keputusan."),
        ("6. Training", "Model menghitung prediksi, membandingkannya dengan label, lalu memperbarui parameter untuk menurunkan loss."),
        ("7. Evaluasi", "Hitung metrik pada test set. Bandingkan dengan baseline, misalnya selalu menebak kelas mayoritas."),
        ("8. Interpretasi dan pakai", "Periksa apakah performa merata di semua kelompok. Gunakan model untuk prediksi, tetapi tetap pantau kualitasnya."),
    ],
    "example": {
        "scenario": "Memprediksi status kelulusan dari jam belajar, kehadiran, dan nilai awal.",
        "input": "fitur x = [4.5 jam, 82%, 70]",
        "output": "peluang lulus = 0.87, sehingga prediksi = lulus (ambang 0.5)",
        "walkthrough": [
            "Model linear menghitung z = w1*x1 + w2*x2 + w3*x3 + b. Misalnya z = 0.8(4.5) + 0.03(82) + 0.05(70) - 7.5 = 2.01.",
            "Fungsi sigmoid mengubah z menjadi peluang: p = 1 / (1 + e^(-2.01)) = 0.882.",
            "Karena 0.882 >= 0.5, prediksi kelas adalah 1 (lulus).",
            "Pelatihan mengulang perhitungan ini untuk semua baris, menghitung log-loss, lalu menggeser bobot ke arah yang menurunkan loss.",
            "Setelah training, model diuji pada data test yang tidak dipakai saat belajar. Akurasi, precision, recall, dan F1 dilaporkan.",
        ],
    },
    "pros": [
        "Konsepnya jelas dan banyak masalah nyata memiliki data berlabel.",
        "Hasil prediksi mudah diukur dan dibandingkan secara objektif.",
        "Banyak model supervised yang sudah matang dan efisien.",
        "Dapat menangani klasifikasi maupun regresi.",
    ],
    "cons": [
        "Membutuhkan data berlabel yang cukup; pelabelan bisa mahal dan subjektif.",
        "Kualitas model sangat bergantung pada kualitas dan keterwakilan data.",
        "Rentan terhadap data bias, leakage, dan perubahan distribusi data.",
        "Tidak cocok bila label tidak tersedia atau tidak jelas definisinya.",
    ],
    "when_fit": [
        "Ada data historis dengan label yang dapat dipercaya.",
        "Tujuan prediksi jelas dan dapat diukur.",
        "Pola cenderung stabil antara data latih dan data baru.",
        "Keputusan membutuhkan probabilitas atau perbandingan performa model.",
    ],
    "when_not_fit": [
        "Tidak ada label dan pelabelan tidak realistis.",
        "Tujuan utama adalah menemukan struktur atau kelompok tanpa jawaban benar.",
        "Data berubah sangat cepat sehingga model cepat usang tanpa pemantauan.",
        "Keputusan harus sepenuhnya eksploratif dan tidak ada definisi output yang tetap.",
    ],
    "internal": [
        "Regresi logistik menghitung skor linear z = Xw + b, lalu mengubahnya menjadi peluang dengan sigmoid. "
        "Loss yang dipakai adalah binary cross-entropy: L = -(1/n) sum[y log(p) + (1-y) log(1-p)].",
        "Gradien loss terhadap bobot adalah X^T(p - y)/n. Gradient descent memperbarui w <- w - alpha * gradien. "
        "Learning rate terlalu kecil membuat training lambat; terlalu besar membuat loss melonjak atau tidak stabil.",
        "Standardisasi fitur membantu gradient descent karena semua fitur berada pada skala yang sebanding. "
        "Tanpa standardisasi, fitur dengan nilai ratusan mendominasi arah gradien.",
        "Akurasi saja dapat menyesatkan pada data tidak seimbang. Confusion matrix memecah kesalahan menjadi "
        "true positive, false positive, true negative, dan false negative; precision dan recall menjelaskan "
        "jenis kesalahan yang lebih penting bagi kasus tersebut.",
    ],
}


def run_demo(ui):
    from ..demonstrations.supervised_demo import run

    return run(ui)

