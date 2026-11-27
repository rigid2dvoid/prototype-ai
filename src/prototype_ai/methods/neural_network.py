"""Jaringan saraf feed-forward kecil dengan satu hidden layer.

Semua perhitungan forward dan backward ditulis manual memakai NumPy sehingga
nilai bobot, bias, aktivasi, dan loss dapat ditampilkan langkah demi langkah.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray


def sigmoid(z: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def relu(z: Array) -> Array:
    return np.maximum(0.0, z)


ACTIVATIONS = {
    "sigmoid": (sigmoid, lambda a: a * (1.0 - a)),
    "relu": (relu, lambda a: (a > 0).astype(float)),
}


@dataclass
class NeuronTrace:
    index: int
    weights: list[float]
    bias: float
    weighted_sum: float
    activation: float
    activation_name: str


@dataclass
class ForwardTrace:
    inputs: list[float]
    hidden: list[NeuronTrace]
    output: NeuronTrace
    output_value: float


@dataclass
class TrainingHistory:
    losses: list[float] = field(default_factory=list)

    def sampled(self, count: int = 10) -> list[tuple[int, float]]:
        if not self.losses:
            return []
        step = max(1, len(self.losses) // count)
        points = [(index + 1, self.losses[index]) for index in range(0, len(self.losses), step)]
        if points[-1][0] != len(self.losses):
            points.append((len(self.losses), self.losses[-1]))
        return points


class SimpleNeuralNetwork:
    """MLP 1 hidden layer untuk klasifikasi biner."""

    def __init__(
        self,
        n_inputs: int,
        n_hidden: int = 3,
        learning_rate: float = 0.5,
        random_state: int = 42,
        activation: str = "sigmoid",
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError("activation harus 'sigmoid' atau 'relu'.")
        if n_inputs < 1 or n_hidden < 1:
            raise ValueError("Jumlah input dan hidden neuron harus positif.")
        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.activation_name = activation
        self._activation, self._activation_derivative = ACTIVATIONS[activation]
        self.rng = np.random.default_rng(random_state)

        # Inisialisasi kecil; bobot tidak boleh semuanya nol agar simetri pecah.
        self.W1 = self.rng.normal(0.0, 1.0 / np.sqrt(n_inputs), size=(n_inputs, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = self.rng.normal(0.0, 1.0 / np.sqrt(n_hidden), size=(n_hidden, 1))
        self.b2 = np.zeros(1)
        self.history_ = TrainingHistory()

    # ------------------------------------------------------------------ forward
    def _forward(self, X: Array) -> tuple[Array, Array, Array]:
        z1 = X @ self.W1 + self.b1
        a1 = self._activation(z1)
        z2 = a1 @ self.W2 + self.b2
        output = sigmoid(z2)
        return z1, a1, output

    def forward(self, X: Sequence[Sequence[float]]) -> Array:
        _, _, output = self._forward(np.asarray(X, dtype=float))
        return output.reshape(-1)

    def forward_trace(self, x: Sequence[float]) -> ForwardTrace:
        x_array = np.asarray(x, dtype=float).reshape(1, -1)
        z1, a1, output = self._forward(x_array)
        hidden = [
            NeuronTrace(
                index=index + 1,
                weights=self.W1[:, index].tolist(),
                bias=float(self.b1[index]),
                weighted_sum=float(z1[0, index]),
                activation=float(a1[0, index]),
                activation_name=self.activation_name,
            )
            for index in range(self.n_hidden)
        ]
        output_neuron = NeuronTrace(
            index=1,
            weights=self.W2[:, 0].tolist(),
            bias=float(self.b2[0]),
            weighted_sum=float(z1[0] @ self.W2[:, 0] + self.b2[0]),
            activation=float(output[0, 0]),
            activation_name="sigmoid",
        )
        return ForwardTrace(
            inputs=[float(value) for value in x_array[0]],
            hidden=hidden,
            output=output_neuron,
            output_value=float(output[0, 0]),
        )

    # ---------------------------------------------------------------- training
    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[float],
        epochs: int = 2000,
        record_every: int = 1,
    ) -> SimpleNeuralNetwork:
        X_array = np.asarray(X, dtype=float)
        y_array = np.asarray(y, dtype=float).reshape(-1, 1)
        if len(X_array) != len(y_array):
            raise ValueError("Jumlah baris X dan y harus sama.")
        if X_array.shape[1] != self.n_inputs:
            raise ValueError("Jumlah fitur tidak sesuai dengan n_inputs.")
        n_samples = len(X_array)
        self.history_ = TrainingHistory()

        for epoch in range(1, epochs + 1):
            _, a1, output = self._forward(X_array)
            # Binary cross-entropy dengan clipping agar log tetap aman.
            clipped = np.clip(output, 1e-12, 1 - 1e-12)
            loss = float(
                -np.mean(y_array * np.log(clipped) + (1 - y_array) * np.log(1 - clipped))
            )

            # Backpropagation. Untuk output sigmoid + BCE, delta output = p - y.
            delta_output = output - y_array
            gradient_W2 = a1.T @ delta_output / n_samples
            gradient_b2 = np.mean(delta_output, axis=0)

            delta_hidden = (delta_output @ self.W2.T) * self._activation_derivative(a1)
            gradient_W1 = X_array.T @ delta_hidden / n_samples
            gradient_b1 = np.mean(delta_hidden, axis=0)

            self.W1 -= self.learning_rate * gradient_W1
            self.b1 -= self.learning_rate * gradient_b1
            self.W2 -= self.learning_rate * gradient_W2
            self.b2 -= self.learning_rate * gradient_b2

            if epoch % record_every == 0 or epoch == 1:
                self.history_.losses.append(loss)
        return self

    def predict_proba(self, X: Sequence[Sequence[float]]) -> Array:
        return self.forward(X)

    def predict(self, X: Sequence[Sequence[float]], threshold: float = 0.5) -> Array:
        return (self.predict_proba(X) >= threshold).astype(int)

    def accuracy(self, X: Sequence[Sequence[float]], y: Sequence[float]) -> float:
        predictions = self.predict(X)
        return float(np.mean(predictions == np.asarray(y)))

    def parameter_summary(self) -> dict[str, object]:
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
        }


METHOD_ID = "neural_network"
NAME = "Basic Neural Network"
SUMMARY = (
    "Menghitung output melalui lapisan neuron berbobot, lalu memperbaiki bobot "
    "dari kesalahan menggunakan backpropagation."
)

CONTENT = {
    "tagline": "Banyak unit sederhana yang bekerja bersama untuk pola non-linear.",
    "definition": [
        "Neural network adalah model yang tersusun dari neuron buatan. Setiap neuron menerima "
        "beberapa input, mengalikannya dengan bobot, menambahkan bias, lalu melewatkan hasilnya "
        "melalui fungsi aktivasi. Neuron-neuron disusun dalam lapisan yang saling terhubung.",
        "Jaringan dengan satu hidden layer sudah dapat mempelajari pola non-linear sederhana seperti XOR. "
        "Jaringan yang lebih dalam dapat mempelajari representasi yang lebih kompleks, tetapi juga "
        "membutuhkan lebih banyak data dan perhitungan.",
    ],
    "intuition": [
        "Satu neuron seperti timbangan: ia memberi bobot besar pada input yang dianggap penting dan "
        "bobot kecil pada input yang kurang relevan. Bias menggeser ambang kapan neuron aktif.",
        "Hidden layer memberi model kemampuan mengombinasikan fitur. Untuk XOR, satu garis lurus tidak "
        "cukup memisahkan kelas; hidden layer membentuk dua 'sisi' keputusan yang digabungkan oleh "
        "neuron output.",
    ],
    "problems": [
        "Klasifikasi biner atau multikelas, termasuk data non-linear.",
        "Regresi nilai kontinu dengan output linear.",
        "Ekstraksi pola dari data berdimensi tinggi seperti teks, gambar, dan sinyal.",
        "Fondasi untuk arsitektur yang lebih besar seperti CNN dan transformer.",
    ],
    "terms": [
        ("Neuron", "Unit yang menghitung z = sum(w_i x_i) + b lalu a = activation(z)."),
        ("Input layer", "Lapisan yang menerima fitur mentah."),
        ("Hidden layer", "Lapisan antara yang membentuk representasi baru."),
        ("Output layer", "Lapisan yang menghasilkan prediksi."),
        ("Weight", "Kekuatan pengaruh satu koneksi; dipelajari saat training."),
        ("Bias", "Nilai tambahan yang menggeser aktivasi."),
        ("Activation function", "Fungsi non-linear seperti sigmoid atau ReLU."),
        ("Forward propagation", "Alur perhitungan dari input menuju output."),
        ("Loss", "Ukuran kesalahan output terhadap target."),
        ("Backpropagation", "Perhitungan gradien loss terhadap setiap bobot dengan aturan rantai."),
        ("Learning rate", "Ukuran langkah pembaruan bobot."),
        ("Epoch", "Satu putaran penuh melalui data latih."),
    ],
    "steps": [
        ("1. Tentukan arsitektur", "Pilih jumlah input, hidden neuron, dan output sesuai bentuk masalah."),
        ("2. Inisialisasi bobot", "Bobot kecil acak; jika semua nol, neuron simetris dan tidak belajar."),
        ("3. Forward propagation", "Hitung z dan aktivasi lapisan demi lapisan hingga output."),
        ("4. Hitung loss", "Bandingkan output dengan target, misalnya binary cross-entropy."),
        ("5. Backpropagation", "Hitung gradien dari output kembali ke input menggunakan aturan rantai."),
        ("6. Update bobot", "Kurangi bobot dengan learning rate dikali gradien."),
        ("7. Ulangi", "Lakukan selama beberapa epoch, pantau loss dan performa validasi."),
        ("8. Prediksi", "Gunakan forward propagation pada data baru tanpa update bobot."),
    ],
    "example": {
        "scenario": "Belajar fungsi XOR: output 1 hanya jika kedua input berbeda.",
        "input": "x1 = 1, x2 = 0",
        "output": "peluang kelas 1 mendekati 1 (target XOR = 1)",
        "walkthrough": [
            "Neuron hidden 1: z1 = w11*x1 + w12*x2 + b1. Misalnya z1 = 2,0 dan sigmoid(z1) = 0,88.",
            "Neuron hidden 2: z2 = w21*x1 + w22*x2 + b2. Misalnya z2 = 1,5 dan sigmoid(z2) = 0,82.",
            "Neuron output: z3 = v1*a1 + v2*a2 + b3. Misalnya z3 = 1,2 dan sigmoid(z3) = 0,77.",
            "Target adalah 1, sehingga loss = -log(0,77) = 0,26. Backpropagation menghitung seberapa besar "
            "setiap bobot berkontribusi pada loss.",
            "Setelah banyak epoch, bobot berubah sehingga output untuk (0,0), (0,1), (1,0), (1,1) "
            "mendekati 0, 1, 1, 0.",
        ],
    },
    "pros": [
        "Dapat memodelkan hubungan non-linear yang kompleks.",
        "Fleksibel untuk berbagai bentuk input dan output.",
        "Menjadi dasar banyak teknik modern.",
        "Forward propagation mudah dihitung dan divisualisasikan untuk jaringan kecil.",
    ],
    "cons": [
        "Membutuhkan lebih banyak data dan perhitungan dibanding model sederhana.",
        "Sulit diinterpretasikan; bobot tidak langsung bermakna bagi manusia.",
        "Sensitif terhadap inisialisasi, learning rate, dan arsitektur.",
        "Mudah overfitting tanpa regularisasi dan validasi.",
    ],
    "when_fit": [
        "Pola non-linear dan interaksi antarfitur penting.",
        "Data cukup banyak dan tersedia daya komputasi memadai.",
        "Tersedia data validasi untuk memantau overfitting.",
        "Tujuan utamanya prediksi, bukan penjelasan aturan per fitur.",
    ],
    "when_not_fit": [
        "Dataset sangat kecil; model sederhana biasanya lebih stabil.",
        "Pengguna membutuhkan interpretasi aturan yang jelas.",
        "Hubungan antarfitur mendekati linear dan cukup dijelaskan regresi.",
        "Tidak ada cara memantau dan menyetel hyperparameter.",
    ],
    "internal": [
        "Forward propagation adalah operasi matriks: Z1 = XW1 + b1, A1 = activation(Z1), "
        "Z2 = A1W2 + b2, output = sigmoid(Z2). Untuk n sampel, semua sampel dihitung sekaligus.",
        "Untuk output sigmoid dan binary cross-entropy, gradien output adalah delta2 = output - y. "
        "Gradien bobot output adalah A1^T delta2 / n. Gradien hidden adalah "
        "delta1 = (delta2 W2^T) * activation'(A1), lalu gradien W1 = X^T delta1 / n.",
        "Bobot diperbarui berlawanan arah gradien: W <- W - alpha * dW. Learning rate terlalu besar "
        "dapat membuat loss osilasi; terlalu kecil membuat konvergensi lambat.",
        "Satu neuron tanpa hidden layer hanya dapat membuat satu batas linear. XOR tidak dapat dipisahkan "
        "oleh satu garis, sehingga hidden layer diperlukan untuk membentuk representasi perantara.",
    ],
}


def run_demo(ui):
    from ..demonstrations.neural_network_demo import run

    return run(ui)

