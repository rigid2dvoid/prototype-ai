"""Helper bersama untuk demonstrasi metode dan proyek.

Tujuannya bukan menyembunyikan algoritma, melainkan menyatukan format tampilan
agar setiap demo tetap fokus pada penjelasan proses.
"""

from __future__ import annotations

import numpy as np

from ..data.loader import dataset_path, load_csv
from ..methods.clustering import KMeans, silhouette_score
from ..methods.decision_tree import DecisionTreeClassifier
from ..methods.fuzzy_logic import FuzzyResult, FuzzySystem
from ..methods.nlp import (
    NaiveBayesClassifier,
    cosine_similarity,
    preprocess,
    tfidf_matrix,
)
from ..methods.supervised_learning import (
    LinearRegressionGD,
    LogisticRegressionGD,
    StandardScaler,
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
    train_test_split,
)

PLOT_MARKERS = "123456789"


def fmt(value: float, digits: int = 2) -> str:
    if abs(value - round(value)) < 1e-12:
        return f"{value:.0f}"
    return f"{value:.{digits}f}"


def truncate(text: str, length: int = 46) -> str:
    text = str(text)
    return text if len(text) <= length else text[: length - 3] + "..."


def show_dataset(
    ui,
    relative_path: str,
    title: str | None = None,
    limit: int = 8,
    columns: list[str] | None = None,
) -> list[dict[str, str]]:
    rows = load_csv(relative_path)
    if title:
        ui.section(title)
    ui.kv(
        [
            ("Dataset", f"datasets/{relative_path}"),
            ("Jumlah baris", str(len(rows))),
            ("Lokasi", str(dataset_path(relative_path))),
        ]
    )
    if not rows:
        ui.warning("Dataset kosong.")
        return rows
    selected = columns or list(rows[0].keys())
    table_rows = [
        [truncate(row.get(column, ""), 28) for column in selected]
        for row in rows[:limit]
    ]
    ui.blank()
    ui.table(selected, table_rows)
    if len(rows) > limit:
        ui.info(f"Menampilkan {limit} dari {len(rows)} baris. Dataset lengkap ada di folder datasets/.")
    return rows


def show_confusion(ui, y_true, y_pred, labels, label_names: dict | None = None) -> None:
    label_list, matrix = confusion_matrix(y_true, y_pred, labels=labels)
    names = label_names or {label: str(label) for label in label_list}
    header = ["Aktual \\ Prediksi"] + [names[label] for label in label_list]
    rows = []
    for index, label in enumerate(label_list):
        rows.append([names[label]] + [int(value) for value in matrix[index]])
    ui.table(header, rows, title="Confusion Matrix")


def show_classification_metrics(
    ui, y_true, y_pred, labels, label_names: dict | None = None
) -> None:
    show_confusion(ui, y_true, y_pred, labels, label_names)
    accuracy = accuracy_score(y_true, y_pred)
    ui.kv(
        [
            ("Akurasi", f"{accuracy:.3f} ({accuracy * 100:.1f}%)"),
            ("Jumlah data uji", str(len(y_true))),
        ]
    )


def show_regression_metrics(ui, y_true, y_pred) -> None:
    mse = mean_squared_error(y_true, y_pred)
    ui.kv(
        [
            ("MSE", f"{mse:.3f}"),
            ("RMSE", f"{root_mean_squared_error(y_true, y_pred):.3f}"),
            ("R2", f"{r2_score(y_true, y_pred):.3f}"),
        ]
    )


def mini_logistic(
    ui,
    rows: list[dict[str, str]],
    features: list[str],
    target: str,
    sample: list[float],
    label_names: dict | None = None,
    title: str = "Supervised Learning: regresi logistik",
) -> dict[str, object]:
    X = [[float(row[name]) for name in features] for row in rows]
    y = [int(float(row[target])) for row in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegressionGD(learning_rate=0.3, epochs=1200).fit(
        scaler.transform(X_train), y_train
    )
    predictions = model.predict(scaler.transform(X_test))
    probability = float(model.predict_proba(scaler.transform([sample]))[0])

    ui.section(title)
    ui.text(
        "Model mempelajari hubungan fitur dengan label dari data historis, lalu "
        "memperkirakan peluang untuk sampel yang dimasukkan."
    )
    ui.kv(
        [
            ("Fitur", ", ".join(features)),
            ("Target", target),
            ("Data latih / uji", f"{len(X_train)} / {len(X_test)}"),
        ]
    )
    show_classification_metrics(ui, y_test, predictions, [0, 1], label_names)
    sample_text = ", ".join(f"{name}={fmt(value)}" for name, value in zip(features, sample))
    ui.success(f"Sampel [{sample_text}] -> peluang kelas 1 = {probability:.3f}")
    return {"model": model, "scaler": scaler, "probability": probability}


def mini_tree(
    ui,
    rows: list[dict[str, str]],
    features: list[str],
    target: str,
    sample: list[float],
    title: str = "Decision Tree: aturan yang dapat dibaca",
    max_depth: int = 3,
    criterion: str = "gini",
    show_tree: bool = True,
) -> dict[str, object]:
    X = [[float(row[name]) for name in features] for row in rows]
    y = [row[target] for row in rows]
    model = DecisionTreeClassifier(
        max_depth=max_depth, criterion=criterion, min_samples_leaf=1
    ).fit(X, y, features)
    prediction = model.predict([sample])[0]
    path = model.decision_path(sample)

    ui.section(title)
    if show_tree:
        ui.text(
            f"Pohon dibentuk dengan {criterion}. Setiap simpul memilih split yang paling "
            "menurunkan impurity; daun berisi prediksi."
        )
        for line in model.export_text():
            ui.code(line)
    ui.blank()
    ui.text("Jalur keputusan untuk sampel:")
    for step in path:
        if step["type"] == "leaf":
            ui.bullet(
                [
                    f"Daun: prediksi {step['value']} "
                    f"(n={step['n_samples']}, impurity={step['impurity']:.3f})"
                ]
            )
        else:
            ui.bullet(
                [
                    f"{step['feature']} = {fmt(step['feature_value'])}, "
                    f"uji {step['operator']} {fmt(step['threshold'])} -> "
                    f"gain {step['gain']:.3f}"
                ]
            )
    ui.success(
        f"Prediksi sampel [{', '.join(fmt(value) for value in sample)}] = {prediction} "
        f"(akurasi data latih {model.score(X, y):.3f})"
    )
    return {"model": model, "prediction": prediction, "path": path}


def mini_linear(
    ui,
    rows: list[dict[str, str]],
    features: list[str],
    target: str,
    sample: list[float],
    title: str = "Supervised Learning: regresi linear",
) -> dict[str, object]:
    X = [[float(row[name]) for name in features] for row in rows]
    y = [float(row[target]) for row in rows]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    model = LinearRegressionGD(learning_rate=0.05, epochs=1500).fit(X_train, y_train)
    predictions = model.predict(X_test)
    sample_prediction = float(model.predict([sample])[0])

    ui.section(title)
    ui.text(
        "Regresi linear mencari garis (atau bidang) yang paling dekat dengan data. "
        "Loss MSE memberi hukuman lebih besar pada kesalahan besar."
    )
    ui.kv(
        [
            ("Fitur", ", ".join(features)),
            ("Target", target),
            ("Data latih / uji", f"{len(X_train)} / {len(X_test)}"),
            ("Loss awal -> akhir", f"{model.loss_history_[0]:.2f} -> {model.loss_history_[-1]:.2f}"),
        ]
    )
    show_regression_metrics(ui, y_test, predictions)
    sample_text = ", ".join(f"{name}={fmt(value)}" for name, value in zip(features, sample))
    ui.success(f"Sampel [{sample_text}] -> prediksi {target} = {sample_prediction:.2f}")
    return {"model": model, "prediction": sample_prediction}


def mini_kmeans(
    ui,
    points: list[list[float]],
    feature_names: list[str],
    sample: list[float] | None = None,
    k: int = 3,
    title: str = "Clustering: K-Means",
) -> dict[str, object]:
    model = KMeans(n_clusters=k, random_state=42).fit(points)
    profiles = model.cluster_profiles(points, feature_names)
    silhouette = silhouette_score(points, model.labels_)

    ui.section(title)
    ui.text(
        "K-Means menetapkan setiap titik ke centroid terdekat, lalu memindahkan centroid "
        "ke rata-rata anggotanya. Proses diulang sampai stabil."
    )
    ui.kv(
        [
            ("Jumlah cluster", str(k)),
            ("Iterasi", str(model.n_iter_)),
            ("Inertia", f"{model.inertia_:.2f}"),
            ("Silhouette", f"{silhouette:.3f}"),
        ]
    )
    table_rows = []
    for profile in profiles:
        means = ", ".join(
            f"{name}={fmt(value)}" for name, value in profile["means"].items()
        )
        table_rows.append([profile["cluster"] + 1, profile["size"], means])
    ui.table(["Cluster", "Jumlah", "Rata-rata fitur"], table_rows)
    if sample is not None:
        distances = model.distances([sample])[0]
        nearest = int(np.argmin(distances))
        distance_text = ", ".join(
            f"C{index + 1}={distance:.2f}" for index, distance in enumerate(distances)
        )
        ui.success(
            f"Sampel [{', '.join(fmt(value) for value in sample)}] masuk cluster "
            f"{nearest + 1}. Jarak: {distance_text}"
        )
        return {"model": model, "cluster": nearest, "distances": distances}
    return {"model": model, "profiles": profiles, "silhouette": silhouette}


def mini_fuzzy(
    ui,
    system: FuzzySystem,
    inputs: dict[str, float],
    title: str = "Fuzzy Logic: inferensi Mamdani",
) -> FuzzyResult:
    result = system.evaluate(inputs)
    ui.section(title)
    ui.text(
        "Setiap input diubah menjadi derajat keanggotaan. Aturan yang aktif memotong "
        "himpunan output, lalu semua potongan digabung dan dihitung titik pusatnya."
    )
    ui.text("Fuzzifikasi:")
    fuzzy_rows = []
    for variable_name, memberships in result.memberships.items():
        for set_name, degree in memberships.items():
            fuzzy_rows.append(
                [
                    variable_name,
                    fmt(inputs[variable_name]),
                    set_name,
                    f"{degree:.3f}",
                ]
            )
    ui.table(["Variabel", "Nilai", "Himpunan", "Derajat"], fuzzy_rows)
    active = result.active_rules()
    ui.text(f"Aturan aktif: {len(active)} dari {len(result.activations)}")
    if active:
        ui.table(
            ["Kekuatan", "Aturan"],
            [[f"{activation.strength:.3f}", activation.description] for activation in active],
        )
    ui.kv(
        [
            (f"Nilai {result.output_name}", f"{result.crisp_value:.2f}"),
            ("Kategori", result.category()),
        ]
    )
    return result


def mini_nb(
    ui,
    texts: list[str],
    labels: list[str],
    sample: str,
    title: str = "Supervised Learning + NLP: Naive Bayes",
) -> dict[str, object]:
    model = NaiveBayesClassifier().fit(texts, labels)
    probabilities = model.predict_proba(sample)
    explanation = model.explain(sample)
    ui.section(title)
    ui.text(
        "Teks diubah menjadi token, lalu Naive Bayes menghitung peluang kata pada setiap "
        "kelas. Prediksi diambil dari skor posterior tertinggi."
    )
    ui.kv(
        [
            ("Jumlah dokumen latih", str(len(texts))),
            ("Jumlah kelas", str(len(model.classes_))),
            ("Akurasi data latih", f"{model.accuracy(texts, labels):.3f}"),
        ]
    )
    ui.table(
        ["Kelas", "Peluang"],
        [[label, f"{probability:.3f}"] for label, probability in sorted(probabilities.items(), key=lambda item: -item[1])],
    )
    if explanation.top_tokens:
        ui.table(
            ["Token pendukung", "Kontribusi log"],
            [[token, f"{score:+.3f}"] for token, score in explanation.top_tokens],
        )
    ui.success(f"Prediksi: {explanation.label}")
    return {
        "model": model,
        "probabilities": probabilities,
        "label": explanation.label,
        "explanation": explanation,
    }


def mini_tfidf_clusters(
    ui,
    documents: list[str],
    labels: list[str],
    k: int = 3,
    title: str = "Clustering teks: TF-IDF + K-Means",
) -> dict[str, object]:
    tokenized = [preprocess(document)["processed"] for document in documents]
    matrix, vocabulary, _ = tfidf_matrix(tokenized)  # type: ignore[arg-type]
    model = KMeans(n_clusters=k, random_state=42).fit(matrix)
    ui.section(title)
    ui.text(
        "Setiap dokumen menjadi vektor TF-IDF. K-Means mengelompokkan vektor yang arahnya "
        "mirip; kata dengan bobot tinggi membantu menamai cluster."
    )
    rows = []
    for cluster in range(k):
        members = [labels[index] for index, label in enumerate(model.labels_) if label == cluster]
        member_indices = [index for index, label in enumerate(model.labels_) if label == cluster]
        if not member_indices:
            continue
        mean_vector = matrix[member_indices].mean(axis=0)
        top_indices = np.argsort(mean_vector)[::-1][:5]
        top_terms = [vocabulary[index] for index in top_indices if mean_vector[index] > 0]
        rows.append([cluster + 1, len(members), ", ".join(members), ", ".join(top_terms)])
    ui.table(["Cluster", "Jumlah", "Anggota", "Kata dominan"], rows)
    return {"model": model, "matrix": matrix, "vocabulary": vocabulary}


def assign_text_cluster(
    ui,
    prepared: dict[str, object],
    text: str,
) -> tuple[int, float]:
    model: KMeans = prepared["model"]  # type: ignore[assignment]
    matrix: np.ndarray = prepared["matrix"]  # type: ignore[assignment]
    vocabulary: list[str] = prepared["vocabulary"]  # type: ignore[assignment]
    processed = preprocess(text)["processed"]
    sample_matrix, _, _ = tfidf_matrix([processed], vocabulary)  # type: ignore[arg-type]
    similarities = [
        cosine_similarity(sample_matrix[0], row) for row in matrix
    ]
    # Cluster dengan kemiripan rata-rata tertinggi terhadap anggotanya.
    best_cluster = 0
    best_similarity = -1.0
    labels = model.labels_
    for cluster in range(model.n_clusters):
        member_similarities = [
            similarities[index] for index, label in enumerate(labels) if label == cluster
        ]
        if not member_similarities:
            continue
        mean_similarity = float(np.mean(member_similarities))
        if mean_similarity > best_similarity:
            best_similarity = mean_similarity
            best_cluster = cluster
    ui.success(
        f"Teks baru paling mirip dengan cluster {best_cluster + 1} "
        f"(kemiripan rata-rata {best_similarity:.3f})."
    )
    return best_cluster, best_similarity


def ascii_cluster_plot(
    ui,
    points: list[list[float]],
    labels: list[int] | None = None,
    centroids: list[list[float]] | None = None,
    title: str = "Sebaran data (sumbu-x = fitur 1, sumbu-y = fitur 2)",
) -> None:
    """Plot ASCII sederhana untuk data dua dimensi pada terminal."""
    if not points:
        return
    X = np.asarray(points, dtype=float)
    x_min, x_max = float(X[:, 0].min()), float(X[:, 0].max())
    y_min, y_max = float(X[:, 1].min()), float(X[:, 1].max())
    x_pad = max(0.5, (x_max - x_min) * 0.08)
    y_pad = max(0.5, (y_max - y_min) * 0.08)
    x_min, x_max = x_min - x_pad, x_max + x_pad
    y_min, y_max = y_min - y_pad, y_max + y_pad
    width, height = 50, 14
    grid = [[" " for _ in range(width)] for _ in range(height)]

    def locate(x: float, y: float) -> tuple[int, int]:
        col = int(round((x - x_min) / (x_max - x_min) * (width - 1)))
        row = int(round((y_max - y) / (y_max - y_min) * (height - 1)))
        return max(0, min(height - 1, row)), max(0, min(width - 1, col))

    for index, (x, y) in enumerate(X):
        row, col = locate(float(x), float(y))
        grid[row][col] = PLOT_MARKERS[(labels[index] if labels else index) % len(PLOT_MARKERS)]
    if centroids:
        for cluster, (x, y) in enumerate(centroids):
            row, col = locate(float(x), float(y))
            grid[row][col] = "C"
    ui.section(title)
    ui._print(f"  y={y_max:6.1f} +" + "-" * width)
    for row in grid:
        ui._print("          |" + "".join(row))
    ui._print(f"  y={y_min:6.1f} +" + "-" * width)
    ui._print(f"            x={x_min:.1f}" + " " * (width - 18) + f"x={x_max:.1f}")
    if labels:
        ui.info("Angka pada plot adalah nomor cluster; C adalah centroid.")


class ContextualBandit:
    """Q-Learning satu langkah untuk state diskret dan beberapa action.

    Bentuk ini sering disebut contextual bandit. Tidak ada transisi state
    berurutan, sehingga pembaruan Q cukup Q(s,a) <- Q(s,a) + alpha(r - Q(s,a)).
    """

    def __init__(
        self,
        states: list[str],
        actions: list[str],
        reward_fn,
        learning_rate: float = 0.2,
        epsilon: float = 0.25,
        random_state: int = 42,
    ) -> None:
        self.states = states
        self.actions = actions
        self.reward_fn = reward_fn
        self.alpha = learning_rate
        self.epsilon = epsilon
        self.rng = np.random.default_rng(random_state)
        self.q = {state: {action: 0.0 for action in actions} for state in states}
        self.history: list[float] = []

    def train(self, episodes: int = 400) -> ContextualBandit:
        for _ in range(episodes):
            state = self.states[int(self.rng.integers(0, len(self.states)))]
            if self.rng.random() < self.epsilon:
                action = self.actions[int(self.rng.integers(0, len(self.actions)))]
            else:
                action = max(self.q[state], key=self.q[state].get)
            reward = float(self.reward_fn(state, action))
            self.q[state][action] += self.alpha * (reward - self.q[state][action])
            self.history.append(reward)
        return self

    def policy(self) -> dict[str, str]:
        return {state: max(values, key=values.get) for state, values in self.q.items()}

    def show(self, ui, title: str) -> None:
        ui.section(title)
        ui.text(
            "Karena keputusan hanya satu langkah, agen menyimpan nilai Q(state, action) "
            "dan memperbaruinya dari reward. Kebijakan akhir memilih action dengan Q tertinggi."
        )
        rows = []
        for state in self.states:
            best_action = max(self.q[state], key=self.q[state].get)
            values = ", ".join(
                f"{action}={self.q[state][action]:+.2f}" for action in self.actions
            )
            rows.append([state, best_action, values])
        ui.table(["State", "Action terbaik", "Nilai Q"], rows)
        ui.kv(
            [
                ("Episode", str(len(self.history))),
                ("Reward rata-rata terakhir", f"{np.mean(self.history[-100:]):+.3f}" if self.history else "0"),
            ]
        )
