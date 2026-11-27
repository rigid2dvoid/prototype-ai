"""Demonstrasi interaktif Basic Neural Network."""

from __future__ import annotations

import numpy as np

from ..methods.neural_network import SimpleNeuralNetwork
from .common import show_dataset


def _parameter_rows(network: SimpleNeuralNetwork) -> list[list[str]]:
    rows: list[list[str]] = []
    for neuron in range(network.n_hidden):
        rows.append(
            [
                f"hidden {neuron + 1}",
                f"w1={network.W1[0, neuron]:+.3f}",
                f"w2={network.W1[1, neuron]:+.3f}",
                f"b={network.b1[neuron]:+.3f}",
            ]
        )
    rows.append(
        [
            "output",
            f"w1={network.W2[0, 0]:+.3f}",
            f"w2={network.W2[1, 0]:+.3f}",
            f"b={network.b2[0]:+.3f}",
        ]
    )
    return rows


def _show_trace(ui, network: SimpleNeuralNetwork, sample: list[float]) -> None:
    trace = network.forward_trace(sample)
    ui.text(
        f"Forward propagation untuk input x = [{sample[0]}, {sample[1]}] "
        f"(aktivasi hidden: {network.activation_name}):"
    )
    rows = []
    for neuron in trace.hidden:
        calculation = (
            f"{neuron.weights[0]:+.2f}*{sample[0]:g} + "
            f"{neuron.weights[1]:+.2f}*{sample[1]:g} + {neuron.bias:+.2f}"
        )
        rows.append(
            [
                f"hidden {neuron.index}",
                calculation,
                f"{neuron.weighted_sum:+.3f}",
                f"{neuron.activation:.3f}",
            ]
        )
    output = trace.output
    calculation = " + ".join(
        f"{weight:+.2f}*{activation:.3f}"
        for weight, activation in zip(output.weights, [item.activation for item in trace.hidden])
    ) + f" + {output.bias:+.2f}"
    rows.append(["output", calculation, f"{output.weighted_sum:+.3f}", f"{output.activation:.3f}"])
    ui.table(["Neuron", "Perhitungan z", "z", "aktivasi"], rows)
    ui.text(
        "Hidden neuron memakai fungsi aktivasi; neuron output memakai sigmoid agar hasilnya "
        "dapat dibaca sebagai peluang kelas 1."
    )


def run(ui) -> None:
    ui.title("Demo: Basic Neural Network", "Forward propagation dan backpropagation")
    rows = show_dataset(
        ui,
        "methods/neural_network_xor.csv",
        title="Dataset XOR",
        limit=4,
        columns=["x1", "x2", "label"],
    )
    ui.text(
        "XOR tidak dapat dipisahkan oleh satu garis lurus. Satu hidden layer diperlukan "
        "untuk membentuk representasi yang membuat kelas dapat dipisahkan."
    )
    hidden = ui.ask_int("Jumlah hidden neuron (2-5)", 2, 5, 3)
    learning_rate = ui.ask_float("Learning rate (0,05-2,0)", 0.05, 2.0, 0.5)
    epochs = ui.ask_int("Jumlah epoch (500-5000)", 500, 5000, 2500)
    sample = [
        ui.ask_int("Input x1 (0 atau 1)", 0, 1, 1),
        ui.ask_int("Input x2 (0 atau 1)", 0, 1, 0),
    ]

    network = SimpleNeuralNetwork(
        n_inputs=2,
        n_hidden=hidden,
        learning_rate=learning_rate,
        random_state=42,
        activation="sigmoid",
    )
    X = [[float(row["x1"]), float(row["x2"])] for row in rows]
    y = [float(row["label"]) for row in rows]
    before_predictions = network.predict(X)
    before_output = network.forward_trace(sample).output_value

    ui.section("Bobot dan bias sebelum training")
    ui.table(["Neuron", "w input 1", "w input 2", "bias"], _parameter_rows(network))
    ui.blank()
    _show_trace(ui, network, sample)
    ui.kv([("Output sebelum training", f"{before_output:.4f}")])

    ui.section("Training")
    ui.text(
        "Setiap epoch: forward propagation -> hitung loss -> backpropagation -> perbarui bobot. "
        "Gradien output adalah (prediksi - target); gradien hidden dihitung dengan aturan rantai."
    )
    network.fit(X, y, epochs=epochs, record_every=max(1, epochs // 20))
    ui.table(
        ["Epoch (sampel)", "Loss"],
        [[epoch, f"{loss:.4f}"] for epoch, loss in network.history_.sampled(8)],
    )

    ui.section("Perbandingan sebelum dan sesudah training")
    after_predictions = network.predict(X)
    table_rows = []
    for index, row in enumerate(rows):
        table_rows.append(
            [
                f"({row['x1']}, {row['x2']})",
                int(float(row["label"])),
                int(before_predictions[index]),
                int(after_predictions[index]),
                f"{network.forward(X[index : index + 1])[0]:.3f}",
            ]
        )
    ui.table(
        ["Input", "Target XOR", "Prediksi awal", "Prediksi akhir", "Output akhir"],
        table_rows,
    )
    ui.kv(
        [
            ("Akurasi sebelum", f"{np.mean(before_predictions == np.asarray(y)):.3f}"),
            ("Akurasi sesudah", f"{network.accuracy(X, y):.3f}"),
            ("Loss awal", f"{network.history_.losses[0]:.4f}" if network.history_.losses else "-"),
            ("Loss akhir", f"{network.history_.losses[-1]:.4f}" if network.history_.losses else "-"),
        ]
    )
    ui.text(
        "Jika akurasi belum 1,0, coba tambah epoch, ubah hidden neuron, atau sesuaikan learning rate. "
        "Inisialisasi acak juga memengaruhi hasil."
    )

    ui.section("Bobot setelah training")
    ui.table(["Neuron", "w input 1", "w input 2", "bias"], _parameter_rows(network))
    ui.blank()
    _show_trace(ui, network, sample)

    ui.section("Sensitivitas: mengubah satu bobot")
    ui.text(
        "Output bergantung pada bobot. Untuk memperlihatkan efeknya, kita ubah sementara bobot "
        "hidden pertama -> output, lalu hitung ulang output tanpa training."
    )
    delta = ui.ask_float("Perubahan bobot (contoh 0,5 atau -0,5)", -3.0, 3.0, 0.5)
    old_weight = float(network.W2[0, 0])
    old_output = network.forward_trace(sample).output_value
    network.W2[0, 0] = old_weight + delta
    new_output = network.forward_trace(sample).output_value
    network.W2[0, 0] = old_weight
    ui.kv(
        [
            ("Bobot lama", f"{old_weight:+.4f}"),
            ("Bobot baru (sementara)", f"{old_weight + delta:+.4f}"),
            ("Output lama", f"{old_output:.4f}"),
            ("Output baru", f"{new_output:.4f}"),
            ("Perubahan output", f"{new_output - old_output:+.4f}"),
        ]
    )
    ui.text(
        "Perubahan output tidak linier karena melewati sigmoid. Inilah sebabnya pembelajaran "
        "jaringan saraf memerlukan turunan (gradien) untuk mengetahui arah perubahan yang tepat."
    )

    if ui.ask_yes_no("Ulangi demonstrasi neural network?", False):
        run(ui)
