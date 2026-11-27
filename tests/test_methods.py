"""Pengujian fungsi algoritma inti."""

from __future__ import annotations

import numpy as np
import pytest

from prototype_ai.data.loader import load_csv, load_json
from prototype_ai.methods.clustering import KMeans, silhouette_score
from prototype_ai.methods.decision_tree import (
    DecisionTreeClassifier,
    entropy,
    gini_impurity,
    information_gain,
)
from prototype_ai.methods.fuzzy_logic import (
    TriangularMF,
    build_priority_system,
    build_quality_system,
)
from prototype_ai.methods.neural_network import SimpleNeuralNetwork, sigmoid
from prototype_ai.methods.nlp import (
    NaiveBayesClassifier,
    bag_of_words,
    case_fold,
    cosine_similarity,
    lexicon_sentiment,
    preprocess,
    stem_word,
    tfidf_matrix,
    tokenize,
)
from prototype_ai.methods.q_learning import GridWorld, QLearningAgent
from prototype_ai.methods.supervised_learning import (
    LinearRegressionGD,
    LogisticRegressionGD,
    StandardScaler,
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    precision_recall_f1,
    r2_score,
    train_test_split,
)


# --------------------------------------------------------------- supervised
def test_train_test_split_is_deterministic_and_stratified():
    X = [[index] for index in range(20)]
    y = [0] * 10 + [1] * 10
    first = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    second = train_test_split(X, y, test_size=0.2, random_state=7, stratify=y)
    assert np.array_equal(first[1], second[1])
    assert len(first[1]) == 4
    assert set(first[3]) == {0, 1}
    with pytest.raises(ValueError):
        train_test_split(X, y, test_size=1.5)


def test_logistic_regression_learns_separable_data():
    X = [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]
    y = [0, 0, 0, 1, 1, 1]
    scaler = StandardScaler().fit(X)
    model = LogisticRegressionGD(learning_rate=0.5, epochs=1000).fit(
        scaler.transform(X), y
    )
    predictions = model.predict(scaler.transform(X))
    assert accuracy_score(y, predictions) == 1.0
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert 0.0 <= float(model.predict_proba(scaler.transform([[4.5]]))[0]) <= 1.0


def test_classification_metrics_are_consistent():
    labels, matrix = confusion_matrix([1, 0, 1, 1], [1, 0, 0, 1], labels=[0, 1])
    assert labels == [0, 1]
    assert matrix.tolist() == [[1, 0], [1, 2]]
    metrics = precision_recall_f1([1, 0, 1, 1], [1, 0, 0, 1], positive=1)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(2 / 3)


def test_linear_regression_approximates_simple_line():
    X = [[0.0], [1.0], [2.0], [3.0], [4.0]]
    y = [1.0, 3.0, 5.0, 7.0, 9.0]
    model = LinearRegressionGD(learning_rate=0.1, epochs=3000).fit(X, y)
    predictions = model.predict(X)
    assert mean_squared_error(y, predictions) < 0.05
    assert r2_score(y, predictions) > 0.98


# -------------------------------------------------------------- decision tree
def test_impurity_functions_on_known_cases():
    assert gini_impurity(["a", "a", "a"]) == 0.0
    assert gini_impurity(["a", "b"]) == pytest.approx(0.5)
    assert entropy(["a", "a"]) == 0.0
    assert entropy(["a", "b"]) == pytest.approx(1.0)
    assert information_gain(["a", "a", "b", "b"], ["a", "a"], ["b", "b"]) > 0


def test_decision_tree_fits_and_explains_path():
    rows = load_csv("methods/decision_tree_sample.csv")
    features = ["study_hours", "attendance"]
    X = [[float(row[name]) for name in features] for row in rows]
    y = [row["passed"] for row in rows]
    model = DecisionTreeClassifier(max_depth=2, criterion="gini").fit(X, y, features)
    assert model.score(X, y) == 1.0
    assert model.root_ is not None
    assert model.leaf_count() >= 2
    assert model.feature_importances_.sum() == pytest.approx(1.0)
    path = model.decision_path([2.0, 60.0])
    assert path[-1]["type"] == "leaf"
    assert path[-1]["value"] in {"0", "1", 0, 1}
    text = "\n".join(model.export_text())
    assert "study_hours" in text or "attendance" in text


# ------------------------------------------------------------- neural network
def test_neural_network_trains_xor():
    network = SimpleNeuralNetwork(
        n_inputs=2, n_hidden=3, learning_rate=0.5, random_state=42
    ).fit([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0], epochs=4000)
    predictions = network.predict([[0, 0], [0, 1], [1, 0], [1, 1]])
    assert predictions.tolist() == [0, 1, 1, 0]
    assert network.history_.losses[-1] < network.history_.losses[0]


def test_forward_propagation_trace_matches_manual_calculation():
    network = SimpleNeuralNetwork(2, 2, random_state=1)
    trace = network.forward_trace([1.0, 0.0])
    hidden = trace.hidden[0]
    expected_z = hidden.weights[0] * 1.0 + hidden.weights[1] * 0.0 + hidden.bias
    assert hidden.weighted_sum == pytest.approx(expected_z)
    assert hidden.activation == pytest.approx(float(sigmoid(expected_z)))
    assert 0.0 < trace.output_value < 1.0


# ------------------------------------------------------------------- clustering
def test_kmeans_groups_three_clouds():
    points = [
        [0.0, 0.0], [0.2, 0.1], [-0.1, 0.2],
        [5.0, 5.0], [5.2, 4.9], [4.8, 5.1],
        [10.0, 0.0], [10.1, 0.2], [9.9, -0.1],
    ]
    model = KMeans(n_clusters=3, random_state=42).fit(points)
    assert len(set(model.labels_.tolist())) == 3
    assert model.inertia_ < 1.0
    assert silhouette_score(points, model.labels_) > 0.8
    assert model.n_iter_ >= 1
    assert len(model.history_) >= 1
    assert model.history_[0].centroids.shape == (3, 2)


def test_kmeans_validation_and_prediction():
    with pytest.raises(ValueError):
        KMeans(n_clusters=5).fit([[0, 0], [1, 1]])
    model = KMeans(n_clusters=2, random_state=0).fit([[0, 0], [0, 1], [9, 9], [9, 8]])
    assert model.predict([[0.1, 0.1]])[0] == model.predict([[0, 1]])[0]
    assert model.predict([[9, 9]])[0] != model.predict([[0, 0]])[0]


# ------------------------------------------------------------------ q-learning
def test_q_learning_finds_goal_and_updates_q_table():
    config = load_json("methods/q_learning_grid.json")
    env = GridWorld.from_config(config)
    agent = QLearningAgent(env, learning_rate=0.15, discount_factor=0.9, epsilon=0.2).train(
        episodes=300, epsilon_decay=0.99
    )
    path, reached = agent.greedy_path()
    assert reached is True
    assert path[0] == env.start
    assert path[-1] == env.goal
    assert agent.q_table.shape == (5, 5, 4)
    assert max(agent.q_values(env.start)) > 0
    assert len(agent.episode_returns) == 300


def test_q_learning_validation_and_walls():
    env = GridWorld(rows=3, cols=3, start=(2, 0), goal=(0, 2), obstacles={(1, 1)})
    result = env.step((0, 0), 0)
    assert result.next_state == (0, 0)
    assert "dinding" in result.event
    with pytest.raises(ValueError):
        env.step((0, 0), 9)
    with pytest.raises(ValueError):
        QLearningAgent(env, learning_rate=2.0)


# ----------------------------------------------------------------------- fuzzy
def test_membership_function_values():
    triangle = TriangularMF(0, 5, 10)
    assert triangle(0) == 0.0
    assert triangle(5) == 1.0
    assert triangle(2.5) == pytest.approx(0.5)
    assert triangle(10) == 0.0
    assert triangle(-1) == 0.0


def test_fuzzy_priority_increases_with_urgency():
    system = build_priority_system()
    low = system.evaluate({"urgensi": 1, "usaha": 1, "tenggat": 12})
    high = system.evaluate({"urgensi": 9, "usaha": 6, "tenggat": 2})
    assert 0 <= low.crisp_value <= 100
    assert high.crisp_value > low.crisp_value
    assert high.crisp_value > 65
    assert high.active_rules()
    assert high.category() == "tinggi"


def test_fuzzy_quality_has_active_rules_for_default_case():
    result = build_quality_system().evaluate({"fokus": 4, "interupsi": 2, "tidur": 7})
    assert result.active_rules()
    assert 0 <= result.crisp_value <= 100


# ------------------------------------------------------------------------- NLP
def test_preprocessing_stages():
    assert case_fold("  Dosen   MENJELASKAN  ") == "dosen menjelaskan"
    assert tokenize("Materi dosen, sangat jelas!") == ["materi", "dosen", "sangat", "jelas"]
    result = preprocess("Dosen menjelaskan materi dengan sangat jelas dan mudah dipahami.")
    assert result["tokens"][0] == "dosen"
    assert "dengan" not in result["without_stopwords"]
    assert "sangat" not in result["without_stopwords"]
    assert "paham" in result["stemmed"]
    assert stem_word("pembelajaran") == "ajar"
    assert stem_word("perkuliahan") == "kuliah"


def test_naive_bayes_classifies_feedback():
    rows = load_csv("education/student_feedback.csv")
    texts = [row["text"] for row in rows]
    labels = [row["sentiment"] for row in rows]
    model = NaiveBayesClassifier().fit(texts, labels)
    assert model.accuracy(texts, labels) == 1.0
    probabilities = model.predict_proba("Materi dosen sangat jelas dan membantu")
    assert probabilities["positif"] > probabilities["negatif"]
    assert abs(sum(probabilities.values()) - 1.0) < 1e-9


def test_tfidf_and_cosine_similarity():
    documents = [
        ["belajar", "mesin", "data"],
        ["belajar", "mesin", "algoritma"],
        ["makan", "siang", "enak"],
    ]
    matrix, vocabulary, idf = tfidf_matrix(documents)
    assert matrix.shape == (3, len(vocabulary))
    assert len(idf) == len(vocabulary)
    assert cosine_similarity(matrix[0], matrix[0]) == pytest.approx(1.0)
    assert cosine_similarity(matrix[0], matrix[2]) < cosine_similarity(matrix[0], matrix[1])
    assert bag_of_words(["belajar", "mesin"], vocabulary).sum() == 2


def test_sentiment_lexicon():
    assert lexicon_sentiment("Materi sangat jelas dan mudah")["label"] == "positif"
    assert lexicon_sentiment("Sistem lambat dan sering terputus")["label"] == "negatif"
    assert lexicon_sentiment("Jadwal kuliah hari Senin")["label"] == "netral"
