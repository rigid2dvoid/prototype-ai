"""Logika fuzzy Mamdani: fuzzifikasi, inferensi, dan defuzzifikasi.

Sistem ini generik (variabel, himpunan, aturan) dan dipakai oleh demonstrasi
penentuan prioritas tugas serta beberapa proyek produktivitas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


class MembershipFunction:
    def __call__(self, x: float) -> float:  # pragma: no cover - antarmuka
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - antarmuka
        raise NotImplementedError


@dataclass(frozen=True)
class TriangularMF(MembershipFunction):
    """Fungsi keanggotaan segitiga dengan puncak di b."""

    a: float
    b: float
    c: float

    def __post_init__(self) -> None:
        if not (self.a <= self.b <= self.c):
            raise ValueError("TriangularMF membutuhkan a <= b <= c.")

    def __call__(self, x: float) -> float:
        if x < self.a or x > self.c:
            return 0.0
        if x == self.b:
            return 1.0
        if x < self.b:
            return 0.0 if self.b == self.a else (x - self.a) / (self.b - self.a)
        return 0.0 if self.c == self.b else (self.c - x) / (self.c - self.b)

    def describe(self) -> str:
        return f"segitiga({self.a:g}, {self.b:g}, {self.c:g})"


@dataclass(frozen=True)
class TrapezoidalMF(MembershipFunction):
    """Fungsi keanggotaan trapesium: naik, datar, lalu turun."""

    a: float
    b: float
    c: float
    d: float

    def __post_init__(self) -> None:
        if not (self.a <= self.b <= self.c <= self.d):
            raise ValueError("TrapezoidalMF membutuhkan a <= b <= c <= d.")

    def __call__(self, x: float) -> float:
        if x < self.a or x > self.d:
            return 0.0
        if self.b <= x <= self.c:
            return 1.0
        if x < self.b:
            return 0.0 if self.b == self.a else (x - self.a) / (self.b - self.a)
        return 0.0 if self.d == self.c else (self.d - x) / (self.d - self.c)

    def describe(self) -> str:
        return f"trapesium({self.a:g}, {self.b:g}, {self.c:g}, {self.d:g})"


@dataclass
class FuzzySet:
    name: str
    membership: MembershipFunction
    description: str = ""

    def degree(self, x: float) -> float:
        return float(max(0.0, min(1.0, self.membership(x))))


@dataclass
class FuzzyVariable:
    name: str
    minimum: float
    maximum: float
    sets: dict[str, FuzzySet]
    unit: str = ""

    def fuzzify(self, value: float) -> dict[str, float]:
        if value < self.minimum or value > self.maximum:
            raise ValueError(
                f"Nilai {self.name} harus di antara {self.minimum:g} dan {self.maximum:g}."
            )
        return {set_name: fuzzy_set.degree(value) for set_name, fuzzy_set in self.sets.items()}

    def labels(self) -> list[str]:
        return list(self.sets)


@dataclass
class FuzzyRule:
    antecedents: tuple[tuple[str, str], ...]
    consequent: str
    note: str = ""

    def strength(self, memberships: dict[str, dict[str, float]]) -> float:
        """Operator AND memakai minimum (Mamdani)."""
        degrees = [memberships[var].get(label, 0.0) for var, label in self.antecedents]
        return float(min(degrees)) if degrees else 0.0

    def describe(self, output_name: str = "output") -> str:
        conditions = " AND ".join(f"{var} IS {label}" for var, label in self.antecedents)
        return f"IF {conditions} THEN {output_name} IS {self.consequent}"


@dataclass
class RuleActivation:
    rule: FuzzyRule
    strength: float
    description: str


@dataclass
class FuzzyResult:
    inputs: dict[str, float]
    memberships: dict[str, dict[str, float]]
    activations: list[RuleActivation]
    aggregated: dict[str, Array]
    output_memberships: dict[str, float]
    crisp_value: float
    universe: Array
    output_name: str

    def active_rules(self) -> list[RuleActivation]:
        return [activation for activation in self.activations if activation.strength > 1e-12]

    def category(self, low: float = 35.0, high: float = 65.0) -> str:
        if self.crisp_value < low:
            return "rendah"
        if self.crisp_value < high:
            return "sedang"
        return "tinggi"


class FuzzySystem:
    """Sistem inferensi Mamdani dengan agregasi max dan defuzzifikasi centroid."""

    def __init__(
        self,
        variables: dict[str, FuzzyVariable],
        output_variable: FuzzyVariable,
        rules: Sequence[FuzzyRule],
        resolution: float = 0.5,
    ) -> None:
        self.variables = variables
        self.output_variable = output_variable
        self.rules = list(rules)
        self.resolution = resolution
        if resolution <= 0:
            raise ValueError("resolution harus positif.")
        for rule in self.rules:
            for variable_name, label in rule.antecedents:
                if variable_name not in self.variables:
                    raise ValueError(f"Variabel tidak dikenal pada aturan: {variable_name}")
                if label not in self.variables[variable_name].sets:
                    raise ValueError(f"Himpunan tidak dikenal: {variable_name}.{label}")
            if rule.consequent not in self.output_variable.sets:
                raise ValueError(f"Konsekuen tidak dikenal: {rule.consequent}")

    def fuzzify(self, inputs: dict[str, float]) -> dict[str, dict[str, float]]:
        missing = set(self.variables) - set(inputs)
        if missing:
            raise ValueError(f"Input belum lengkap: {', '.join(sorted(missing))}")
        return {
            name: variable.fuzzify(float(inputs[name]))
            for name, variable in self.variables.items()
        }

    def infer(self, memberships: dict[str, dict[str, float]]) -> list[RuleActivation]:
        activations = []
        for rule in self.rules:
            strength = rule.strength(memberships)
            activations.append(
                RuleActivation(
                    rule=rule,
                    strength=strength,
                    description=rule.describe(self.output_variable.name),
                )
            )
        return activations

    def aggregate(
        self, activations: Sequence[RuleActivation]
    ) -> tuple[Array, dict[str, Array]]:
        universe = np.arange(
            self.output_variable.minimum,
            self.output_variable.maximum + self.resolution,
            self.resolution,
        )
        curves = {
            set_name: np.zeros_like(universe)
            for set_name in self.output_variable.sets
        }
        for activation in activations:
            strength = activation.strength
            if strength <= 0:
                continue
            consequent = activation.rule.consequent
            membership_values = np.asarray(
                [self.output_variable.sets[consequent].degree(float(x)) for x in universe]
            )
            # Implikasi Mamdani: clipping (min) antara kekuatan aturan dan kurva.
            clipped = np.minimum(strength, membership_values)
            # Agregasi antaraturan: max.
            curves[consequent] = np.maximum(curves[consequent], clipped)
        aggregated = np.zeros_like(universe)
        for curve in curves.values():
            aggregated = np.maximum(aggregated, curve)
        return universe, curves

    @staticmethod
    def defuzzify(universe: Array, aggregated: Array) -> float:
        total = float(np.sum(aggregated))
        if total <= 1e-12:
            # Tidak ada aturan aktif: kembalikan titik tengah semesta pembicaraan.
            return float((universe[0] + universe[-1]) / 2.0)
        return float(np.sum(universe * aggregated) / total)

    def evaluate(self, inputs: dict[str, float]) -> FuzzyResult:
        memberships = self.fuzzify(inputs)
        activations = self.infer(memberships)
        universe, curves = self.aggregate(activations)
        aggregated = np.zeros_like(universe)
        for curve in curves.values():
            aggregated = np.maximum(aggregated, curve)
        crisp_value = self.defuzzify(universe, aggregated)
        output_memberships = {
            name: fuzzy_set.degree(crisp_value)
            for name, fuzzy_set in self.output_variable.sets.items()
        }
        return FuzzyResult(
            inputs=dict(inputs),
            memberships=memberships,
            activations=activations,
            aggregated=curves,
            output_memberships=output_memberships,
            crisp_value=crisp_value,
            universe=universe,
            output_name=self.output_variable.name,
        )


def build_priority_system() -> FuzzySystem:
    """Sistem fuzzy untuk prioritas tugas: urgensi, usaha, dan tenggat."""
    urgency = FuzzyVariable(
        "urgensi",
        0,
        10,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 4), "tidak mendesak"),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8), "cukup mendesak"),
            "tinggi": FuzzySet("tinggi", TriangularMF(6, 10, 10), "sangat mendesak"),
        },
    )
    effort = FuzzyVariable(
        "usaha",
        0,
        10,
        {
            "kecil": FuzzySet("kecil", TriangularMF(0, 0, 4), "cepat dikerjakan"),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8), "usaha sedang"),
            "besar": FuzzySet("besar", TriangularMF(6, 10, 10), "butuh banyak usaha"),
        },
    )
    deadline = FuzzyVariable(
        "tenggat",
        0,
        14,
        {
            "dekat": FuzzySet("dekat", TriangularMF(0, 0, 5), "<= 5 hari"),
            "sedang": FuzzySet("sedang", TriangularMF(3, 8, 12), "6-9 hari"),
            "jauh": FuzzySet("jauh", TriangularMF(8, 14, 14), ">= 10 hari"),
        },
        unit="hari",
    )
    output = FuzzyVariable(
        "prioritas",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 40), "kerjakan nanti"),
            "sedang": FuzzySet("sedang", TriangularMF(30, 50, 70), "jadwalkan"),
            "tinggi": FuzzySet("tinggi", TriangularMF(60, 100, 100), "kerjakan segera"),
        },
    )
    rules = [
        FuzzyRule((("urgensi", "tinggi"), ("tenggat", "dekat")), "tinggi"),
        FuzzyRule((("urgensi", "tinggi"), ("usaha", "besar")), "tinggi"),
        FuzzyRule((("urgensi", "tinggi"), ("tenggat", "sedang")), "tinggi"),
        FuzzyRule((("urgensi", "sedang"), ("tenggat", "dekat")), "tinggi"),
        FuzzyRule((("urgensi", "sedang"), ("usaha", "kecil")), "sedang"),
        FuzzyRule((("urgensi", "sedang"), ("tenggat", "jauh")), "sedang"),
        FuzzyRule((("urgensi", "rendah"), ("usaha", "besar")), "sedang"),
        FuzzyRule((("urgensi", "rendah"), ("tenggat", "jauh")), "rendah"),
        FuzzyRule((("urgensi", "rendah"), ("usaha", "kecil")), "rendah"),
        FuzzyRule((("urgensi", "sedang"), ("usaha", "besar")), "sedang"),
        FuzzyRule((("urgensi", "tinggi"),), "tinggi"),
        FuzzyRule((("tenggat", "dekat"), ("usaha", "kecil")), "tinggi"),
    ]
    return FuzzySystem(
        variables={"urgensi": urgency, "usaha": effort, "tenggat": deadline},
        output_variable=output,
        rules=rules,
    )


def build_quality_system() -> FuzzySystem:
    """Sistem fuzzy sederhana untuk menilai kualitas hari produktif (0-100)."""
    deep_work = FuzzyVariable(
        "fokus",
        0,
        8,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 3)),
            "sedang": FuzzySet("sedang", TriangularMF(2, 4, 6)),
            "tinggi": FuzzySet("tinggi", TriangularMF(5, 8, 8)),
        },
        unit="jam",
    )
    interruptions = FuzzyVariable(
        "interupsi",
        0,
        10,
        {
            "sedikit": FuzzySet("sedikit", TriangularMF(0, 0, 3)),
            "sedang": FuzzySet("sedang", TriangularMF(2, 5, 8)),
            "banyak": FuzzySet("banyak", TriangularMF(6, 10, 10)),
        },
    )
    sleep = FuzzyVariable(
        "tidur",
        0,
        10,
        {
            "kurang": FuzzySet("kurang", TriangularMF(0, 0, 6)),
            "cukup": FuzzySet("cukup", TriangularMF(5, 7, 9)),
            "berlebih": FuzzySet("berlebih", TriangularMF(8, 10, 10)),
        },
        unit="jam",
    )
    output = FuzzyVariable(
        "kualitas",
        0,
        100,
        {
            "buruk": FuzzySet("buruk", TriangularMF(0, 0, 40)),
            "cukup": FuzzySet("cukup", TriangularMF(30, 55, 75)),
            "baik": FuzzySet("baik", TriangularMF(65, 100, 100)),
        },
    )
    rules = [
        FuzzyRule((("fokus", "tinggi"), ("interupsi", "sedikit")), "baik"),
        FuzzyRule((("fokus", "tinggi"), ("tidur", "cukup")), "baik"),
        FuzzyRule((("fokus", "rendah"), ("interupsi", "banyak")), "buruk"),
        FuzzyRule((("tidur", "kurang"), ("interupsi", "banyak")), "buruk"),
        FuzzyRule((("fokus", "sedang"), ("interupsi", "sedang")), "cukup"),
        FuzzyRule((("tidur", "kurang"), ("fokus", "sedang")), "cukup"),
        FuzzyRule((("fokus", "rendah"), ("interupsi", "sedikit")), "cukup"),
        FuzzyRule((("fokus", "tinggi"), ("interupsi", "sedang")), "cukup"),
        FuzzyRule((("fokus", "sedang"),), "cukup"),
        FuzzyRule((("fokus", "rendah"),), "buruk"),
        FuzzyRule((("fokus", "tinggi"),), "baik"),
        FuzzyRule((("tidur", "cukup"), ("interupsi", "sedikit")), "baik"),
    ]
    return FuzzySystem(
        variables={"fokus": deep_work, "interupsi": interruptions, "tidur": sleep},
        output_variable=output,
        rules=rules,
    )


def build_budget_system() -> FuzzySystem:
    """Sistem fuzzy status anggaran berdasarkan pemakaian dan sisa hari."""
    usage = FuzzyVariable(
        "pemakaian",
        0,
        100,
        {
            "rendah": FuzzySet("rendah", TriangularMF(0, 0, 55)),
            "sedang": FuzzySet("sedang", TriangularMF(40, 65, 90)),
            "tinggi": FuzzySet("tinggi", TriangularMF(75, 100, 100)),
        },
        unit="%",
    )
    remaining_days = FuzzyVariable(
        "sisa_hari",
        0,
        31,
        {
            "sedikit": FuzzySet("sedikit", TriangularMF(0, 0, 8)),
            "sedang": FuzzySet("sedang", TriangularMF(5, 15, 25)),
            "banyak": FuzzySet("banyak", TriangularMF(20, 31, 31)),
        },
        unit="hari",
    )
    output = FuzzyVariable(
        "status",
        0,
        100,
        {
            "aman": FuzzySet("aman", TriangularMF(0, 0, 40)),
            "waspada": FuzzySet("waspada", TriangularMF(30, 55, 75)),
            "kritis": FuzzySet("kritis", TriangularMF(65, 100, 100)),
        },
    )
    rules = [
        FuzzyRule((("pemakaian", "tinggi"), ("sisa_hari", "sedikit")), "kritis"),
        FuzzyRule((("pemakaian", "tinggi"),), "kritis"),
        FuzzyRule((("pemakaian", "sedang"), ("sisa_hari", "sedikit")), "waspada"),
        FuzzyRule((("pemakaian", "sedang"), ("sisa_hari", "banyak")), "waspada"),
        FuzzyRule((("pemakaian", "rendah"), ("sisa_hari", "banyak")), "aman"),
        FuzzyRule((("pemakaian", "rendah"), ("sisa_hari", "sedang")), "aman"),
        FuzzyRule((("pemakaian", "rendah"), ("sisa_hari", "sedikit")), "waspada"),
    ]
    return FuzzySystem(
        variables={"pemakaian": usage, "sisa_hari": remaining_days},
        output_variable=output,
        rules=rules,
    )


METHOD_ID = "fuzzy"
NAME = "Fuzzy Logic"
SUMMARY = (
    "Merepresentasikan konsep samar seperti 'mendesak' dengan derajat keanggotaan, "
    "lalu mengambil keputusan melalui aturan IF-THEN."
)

CONTENT = {
    "tagline": "Menggantikan batas kaku dengan derajat keanggotaan.",
    "definition": [
        "Logika fuzzy adalah pendekatan untuk menangani konsep yang tidak memiliki batas tegas, "
        "seperti 'tinggi', 'mendesak', atau 'cukup'. Berbeda dengan logika klasik yang hanya mengenal "
        "benar (1) dan salah (0), logika fuzzy memberi derajat keanggotaan antara 0 dan 1.",
        "Sistem fuzzy Mamdani mengubah nilai crisp menjadi fuzzy (fuzzifikasi), mengevaluasi aturan "
        "IF-THEN, menggabungkan hasil aturan, lalu mengubah kembali menjadi nilai crisp (defuzzifikasi).",
    ],
    "intuition": [
        "Pertanyaan 'apakah tugas ini mendesak?' sulit dijawab dengan ya/tidak. Tugas dengan tenggat "
        "2 hari lebih mendesak daripada 5 hari, tetapi keduanya bisa sama-sama dianggap 'dekat'. "
        "Logika fuzzy menangkap gradasi ini dengan fungsi keanggotaan.",
        "Aturan fuzzy meniru penalaran sehari-hari: 'JIKA urgensi tinggi DAN tenggat dekat MAKA "
        "prioritas tinggi'. Beberapa aturan dapat aktif sekaligus dengan kekuatan berbeda, lalu "
        "hasilnya digabungkan menjadi satu nilai prioritas.",
    ],
    "problems": [
        "Penentuan prioritas tugas dengan kriteria subjektif.",
        "Penilaian kualitas hari, kelayakan jadwal, atau status anggaran.",
        "Kontrol sederhana yang membutuhkan transisi halus, bukan saklar on/off.",
        "Sistem rekomendasi berbasis ambang yang tidak pasti.",
    ],
    "terms": [
        ("Crisp value", "Nilai tegas, misalnya urgensi = 8 dari skala 0-10."),
        ("Fuzzy value", "Derajat keanggotaan, misalnya urgensi 'tinggi' = 0,75."),
        ("Linguistic variable", "Variabel dengan nilai berupa kata, misalnya urgensi: rendah/sedang/tinggi."),
        ("Fuzzy set", "Himpunan dengan keanggotaan bertingkat, bukan hanya anggota/bukan anggota."),
        ("Membership function", "Fungsi yang memetakan nilai crisp ke derajat 0-1 (segitiga, trapesium, dll.)."),
        ("Fuzzification", "Proses mengubah crisp value menjadi derajat keanggotaan."),
        ("Rule base", "Kumpulan aturan IF-THEN."),
        ("Inference", "Evaluasi aturan dan penggabungan hasilnya."),
        ("Defuzzification", "Mengubah hasil fuzzy menjadi satu nilai crisp."),
        ("Centroid method", "Defuzzifikasi dengan titik pusat area hasil agregasi."),
    ],
    "steps": [
        ("1. Tentukan variabel", "Pilih input dan output, serta rentang nilainya."),
        ("2. Definisikan himpunan fuzzy", "Buat label seperti rendah/sedang/tinggi beserta fungsi keanggotaan."),
        ("3. Susun rule base", "Tulis aturan IF-THEN berdasarkan pengetahuan domain."),
        ("4. Fuzzifikasi", "Hitung derajat keanggotaan setiap input pada setiap himpunan."),
        ("5. Inferensi", "Untuk setiap aturan, ambil minimum derajat anteceden (AND), lalu potong (clip) himpunan output."),
        ("6. Agregasi", "Gabungkan semua himpunan output yang aktif dengan operator max."),
        ("7. Defuzzifikasi", "Hitung centroid area hasil agregasi untuk memperoleh nilai crisp."),
        ("8. Interpretasi", "Terjemahkan nilai crisp menjadi keputusan dan periksa aturan yang paling berpengaruh."),
    ],
    "example": {
        "scenario": "Menentukan prioritas tugas dari urgensi, usaha, dan sisa tenggat.",
        "input": "urgensi = 9, usaha = 6 jam, tenggat = 2 hari",
        "output": "skor prioritas sekitar 86 dari 100, kategori tinggi",
        "walkthrough": [
            "Fuzzifikasi urgensi 9: rendah = 0, sedang = 0, tinggi = 0,75.",
            "Fuzzifikasi usaha 6: kecil = 0, sedang = 0,67, besar = 0,50.",
            "Fuzzifikasi tenggat 2: dekat = 0,60, sedang = 0, jauh = 0.",
            "Aturan 'IF urgensi tinggi AND tenggat dekat THEN prioritas tinggi' aktif dengan kekuatan min(0,75; 0,60) = 0,60.",
            "Aturan 'IF urgensi tinggi THEN prioritas tinggi' aktif dengan kekuatan 0,75. Himpunan output 'tinggi' dipotong pada 0,75.",
            "Semua potongan output digabung dengan max, lalu centroid dihitung. Hasilnya sekitar 86, sehingga prioritas tinggi.",
        ],
    },
    "pros": [
        "Menangani ambang yang samar dan transisi halus.",
        "Aturan mudah dibaca dan disesuaikan oleh pakar domain.",
        "Tidak membutuhkan data latih yang besar.",
        "Dapat menggabungkan beberapa kriteria dengan cara yang intuitif.",
    ],
    "cons": [
        "Rule base dapat tumbuh cepat jika variabel dan himpunan banyak.",
        "Fungsi keanggotaan dan aturan sering harus ditentukan manual.",
        "Hasil bergantung pada desain himpunan, operator, dan metode defuzzifikasi.",
        "Tidak otomatis belajar dari data seperti model machine learning.",
    ],
    "when_fit": [
        "Pengetahuan domain tersedia dalam bentuk aturan.",
        "Kriteria keputusan bersifat gradasi, bukan batas kaku.",
        "Data latih terbatas atau mahal.",
        "Pengguna perlu memahami alasan keputusan.",
    ],
    "when_not_fit": [
        "Tersedia data berlabel besar dan pola kompleks yang lebih baik dipelajari model.",
        "Jumlah variabel dan aturan sangat besar sehingga pemeliharaan sulit.",
        "Keputusan membutuhkan presisi tinggi yang tidak dapat ditangkap aturan kasar.",
        "Tidak ada pakar yang dapat memvalidasi aturan.",
    ],
    "internal": [
        "Fungsi keanggotaan segitiga (a,b,c) bernilai 0 di luar [a,c], naik linear dari a ke b, dan turun linear "
        "dari b ke c. Derajat dihitung dari posisi relatif nilai input terhadap titik-titik tersebut.",
        "Implikasi Mamdani memotong (min) fungsi output dengan kekuatan aturan. Agregasi memakai max antaraturan. "
        "Dengan demikian, beberapa aturan dapat berkontribusi pada area output yang sama.",
        "Defuzzifikasi centroid menghitung sum(x * μ(x)) / sum(μ(x)) dengan x diskret pada semesta pembicaraan. "
        "Semakin halus resolusi, semakin stabil nilai, tetapi semakin banyak perhitungan.",
        "Operator AND biasanya minimum, sedangkan OR maksimum. Pilihan operator dan bentuk fungsi keanggotaan "
        "mempengaruhi hasil; karena itu validasi dengan kasus nyata tetap diperlukan.",
    ],
}


def run_demo(ui):
    from ..demonstrations.fuzzy_logic_demo import run

    return run(ui)

