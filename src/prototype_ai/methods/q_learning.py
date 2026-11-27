"""Lingkungan grid world dan agen Q-Learning tabular.

Agen belajar nilai Q(s, a) dari pengalaman. Demonstrasi menampilkan Q-Table,
reward per episode, kebijakan greedy, dan jalur yang ditempuh agen.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

Array = np.ndarray

ACTION_NAMES = ["atas", "bawah", "kiri", "kanan"]
ACTION_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]
POLICY_ARROWS = ["^", "v", "<", ">"]


@dataclass
class StepResult:
    next_state: tuple[int, int]
    reward: float
    done: bool
    event: str = "bergerak"


@dataclass
class GridWorld:
    """Grid world dengan start, goal, rintangan, dan jebakan."""

    rows: int = 5
    cols: int = 5
    start: tuple[int, int] = (4, 0)
    goal: tuple[int, int] = (0, 4)
    obstacles: set[tuple[int, int]] = field(default_factory=set)
    traps: set[tuple[int, int]] = field(default_factory=set)
    step_reward: float = -0.04
    goal_reward: float = 1.0
    trap_reward: float = -1.0
    max_steps: int = 60

    def __post_init__(self) -> None:
        self.obstacles = {tuple(cell) for cell in self.obstacles}  # type: ignore[misc]
        self.traps = {tuple(cell) for cell in self.traps}  # type: ignore[misc]
        for cell in [self.start, self.goal, *self.obstacles, *self.traps]:
            row, col = cell
            if not (0 <= row < self.rows and 0 <= col < self.cols):
                raise ValueError(f"Sel {cell} berada di luar grid.")
        if self.start == self.goal:
            raise ValueError("Posisi start dan goal tidak boleh sama.")
        if self.start in self.obstacles or self.goal in self.obstacles:
            raise ValueError("Start/goal tidak boleh berada di rintangan.")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GridWorld:
        return cls(
            rows=int(config.get("rows", 5)),
            cols=int(config.get("cols", 5)),
            start=tuple(config.get("start", (4, 0))),
            goal=tuple(config.get("goal", (0, 4))),
            obstacles={tuple(cell) for cell in config.get("obstacles", [])},
            traps={tuple(cell) for cell in config.get("traps", [])},
            step_reward=float(config.get("step_reward", -0.04)),
            goal_reward=float(config.get("goal_reward", 1.0)),
            trap_reward=float(config.get("trap_reward", -1.0)),
            max_steps=int(config.get("max_steps", 60)),
        )

    def reset(self) -> tuple[int, int]:
        return self.start

    def step(self, state: tuple[int, int], action: int) -> StepResult:
        if not 0 <= action < 4:
            raise ValueError("Aksi harus 0..3.")
        delta_row, delta_col = ACTION_DELTAS[action]
        candidate = (state[0] + delta_row, state[1] + delta_col)

        # Dinding dan rintangan: agen tetap di tempat, tetap mendapat step reward.
        if not (0 <= candidate[0] < self.rows and 0 <= candidate[1] < self.cols):
            return StepResult(state, self.step_reward, False, "menabrak dinding")
        if candidate in self.obstacles:
            return StepResult(state, self.step_reward, False, "menabrak rintangan")
        if candidate in self.traps:
            return StepResult(candidate, self.trap_reward, True, "jebakan")
        if candidate == self.goal:
            return StepResult(candidate, self.goal_reward, True, "goal")
        return StepResult(candidate, self.step_reward, False, "bergerak")

    def render(
        self,
        agent: tuple[int, int] | None = None,
        policy: dict[tuple[int, int], int] | None = None,
        path: Sequence[tuple[int, int]] | None = None,
    ) -> list[str]:
        path_cells = set(path or [])
        lines: list[str] = []
        for row in range(self.rows):
            cells: list[str] = []
            for col in range(self.cols):
                cell = (row, col)
                if agent == cell:
                    symbol = "A"
                elif cell == self.goal:
                    symbol = "G"
                elif cell == self.start:
                    symbol = "S"
                elif cell in self.obstacles:
                    symbol = "#"
                elif cell in self.traps:
                    symbol = "T"
                elif cell in path_cells:
                    symbol = "*"
                elif policy is not None and cell in policy:
                    symbol = POLICY_ARROWS[policy[cell]]
                else:
                    symbol = "."
                cells.append(symbol)
            lines.append("  " + " ".join(cells))
        return lines


class QLearningAgent:
    """Agen tabular dengan pembaruan Bellman dan eksplorasi epsilon-greedy."""

    def __init__(
        self,
        environment: GridWorld,
        learning_rate: float = 0.15,
        discount_factor: float = 0.9,
        epsilon: float = 0.2,
        random_state: int = 42,
    ) -> None:
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate harus di antara 0 dan 1.")
        if not 0 <= discount_factor <= 1:
            raise ValueError("discount_factor harus di antara 0 dan 1.")
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon harus di antara 0 dan 1.")
        self.environment = environment
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.rng = np.random.default_rng(random_state)
        self.q_table = np.zeros((environment.rows, environment.cols, 4))
        self.episode_returns: list[float] = []
        self.episode_steps: list[int] = []
        self.visit_counts = np.zeros((environment.rows, environment.cols), dtype=int)

    def _epsilon_greedy(self, state: tuple[int, int], epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, 4))
        return self.best_action(state)

    def best_action(self, state: tuple[int, int]) -> int:
        values = self.q_table[state[0], state[1]]
        # np.argmax memilih aksi pertama saat semua nilai sama (0.0).
        return int(np.argmax(values))

    def update(
        self,
        state: tuple[int, int],
        action: int,
        reward: float,
        next_state: tuple[int, int],
        done: bool,
    ) -> float:
        """Q(s,a) <- Q(s,a) + alpha * [r + gamma * max Q(s',a') - Q(s,a)]."""
        best_next = 0.0 if done else float(np.max(self.q_table[next_state[0], next_state[1]]))
        target = reward + self.gamma * best_next
        current = float(self.q_table[state[0], state[1], action])
        updated = current + self.alpha * (target - current)
        self.q_table[state[0], state[1], action] = updated
        return updated

    def train(
        self,
        episodes: int = 200,
        epsilon_decay: float = 1.0,
        min_epsilon: float = 0.02,
        max_steps: int | None = None,
    ) -> QLearningAgent:
        if episodes < 0:
            raise ValueError("Jumlah episode tidak boleh negatif.")
        env = self.environment
        limit = max_steps or env.max_steps
        epsilon = self.epsilon
        for _ in range(episodes):
            state = env.reset()
            total_reward = 0.0
            steps = 0
            for _ in range(limit):
                action = self._epsilon_greedy(state, epsilon)
                result = env.step(state, action)
                self.update(state, action, result.reward, result.next_state, result.done)
                self.visit_counts[state[0], state[1]] += 1
                state = result.next_state
                total_reward += result.reward
                steps += 1
                if result.done:
                    break
            self.episode_returns.append(total_reward)
            self.episode_steps.append(steps)
            epsilon = max(min_epsilon, epsilon * epsilon_decay)
        return self

    def policy(self, include_terminal: bool = False) -> dict[tuple[int, int], int]:
        env = self.environment
        policy: dict[tuple[int, int], int] = {}
        for row in range(env.rows):
            for col in range(env.cols):
                state = (row, col)
                if state in env.obstacles:
                    continue
                if not include_terminal and (state == env.goal or state in env.traps):
                    continue
                policy[state] = self.best_action(state)
        return policy

    def greedy_path(self, max_steps: int | None = None) -> tuple[list[tuple[int, int]], bool]:
        env = self.environment
        state = env.reset()
        path = [state]
        limit = max_steps or env.max_steps
        for _ in range(limit):
            if state == env.goal:
                return path, True
            action = self.best_action(state)
            result = env.step(state, action)
            if result.next_state == state:
                # Menabrak dinding/rintangan: hindari loop tak terbatas.
                break
            state = result.next_state
            path.append(state)
            if result.done:
                return path, state == env.goal
        return path, state == env.goal

    def state_values(self) -> Array:
        return np.max(self.q_table, axis=2)

    def q_values(self, state: tuple[int, int]) -> list[float]:
        return [float(value) for value in self.q_table[state[0], state[1]]]

    def summary(self) -> dict[str, Any]:
        returns = self.episode_returns
        return {
            "episodes": len(returns),
            "last_50_average": float(np.mean(returns[-50:])) if returns else 0.0,
            "best_return": float(np.max(returns)) if returns else 0.0,
            "average_steps": float(np.mean(self.episode_steps)) if self.episode_steps else 0.0,
        }


METHOD_ID = "q_learning"
NAME = "Reinforcement Learning / Q-Learning"
SUMMARY = (
    "Agen belajar memilih tindakan dari reward dan pengalaman, lalu menyimpan "
    "nilai tindakan dalam Q-Table."
)

CONTENT = {
    "tagline": "Belajar dari konsekuensi tindakan, bukan dari contoh berlabel.",
    "definition": [
        "Reinforcement learning (RL) adalah kerangka pembelajaran di mana agen berinteraksi dengan "
        "lingkungan. Pada setiap langkah, agen mengamati state, memilih action, menerima reward, dan "
        "berpindah ke state berikutnya. Tujuannya adalah memaksimalkan total reward jangka panjang.",
        "Q-Learning adalah metode RL tabular yang mempelajari nilai Q(s, a): perkiraan total reward "
        "masa depan jika agen berada di state s, mengambil action a, lalu mengikuti kebijakan terbaik.",
    ],
    "intuition": [
        "Bayangkan robot di labirin. Ia tidak diberi peta jawaban, tetapi mencoba berjalan. Menabrak "
        "dinding memberi hukuman kecil, mencapai tujuan memberi hadiah besar, dan jebakan memberi "
        "hukuman besar. Dari pengalaman berulang, robot belajar arah mana yang membawa hasil terbaik.",
        "Q-Table seperti buku catatan: untuk setiap posisi dan arah, agen mencatat 'seberapa menjanjikan "
        "arah ini'. Pengalaman baru memperbarui catatan lama, sehingga agen perlahan memperbaiki strateginya.",
    ],
    "problems": [
        "Navigasi dan pencarian jalur dalam grid atau lingkungan diskret.",
        "Pemilihan strategi belajar, waktu review, atau jadwal berdasarkan reward.",
        "Permainan sederhana dan simulasi keputusan berurutan.",
        "Adaptasi kebijakan ketika respons pengguna berubah.",
    ],
    "terms": [
        ("Agent", "Pihak yang mengambil keputusan."),
        ("Environment", "Dunia tempat agen berinteraksi."),
        ("State (s)", "Kondisi saat ini, misalnya posisi agen di grid."),
        ("Action (a)", "Tindakan yang dapat dipilih agen."),
        ("Reward (r)", "Sinyal numerik yang diterima setelah action."),
        ("Policy (π)", "Aturan yang memetakan state ke action."),
        ("Return", "Total reward yang dikumpulkan dari suatu titik hingga akhir episode."),
        ("Q-Table", "Tabel nilai Q(s, a) untuk setiap pasangan state-action."),
        ("Learning rate (α)", "Seberapa besar nilai lama diperbarui oleh pengalaman baru."),
        ("Discount factor (γ)", "Seberapa besar reward masa depan dihargai relatif terhadap reward sekarang."),
        ("Epsilon (ε)", "Peluang memilih action acak untuk eksplorasi."),
        ("Exploration vs exploitation", "Dilema antara mencoba hal baru dan memakai tindakan yang sudah diketahui baik."),
        ("Episode", "Satu perjalanan dari state awal sampai terminal atau batas langkah."),
    ],
    "steps": [
        ("1. Definisikan environment", "Tentukan state, action, aturan transisi, reward, dan kondisi terminal."),
        ("2. Inisialisasi Q-Table", "Biasanya semua nilai 0, dengan ukuran jumlah state x jumlah action."),
        ("3. Mulai episode", "Letakkan agen pada state awal."),
        ("4. Pilih action", "Gunakan epsilon-greedy: eksplorasi acak dengan peluang ε, selain itu pilih Q tertinggi."),
        ("5. Terima reward dan state baru", "Jalankan transisi environment dan catat hasilnya."),
        ("6. Perbarui Q", "Q(s,a) <- Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]."),
        ("7. Ulangi", "Lanjutkan langkah sampai terminal, lalu ulangi banyak episode."),
        ("8. Evaluasi kebijakan", "Tampilkan policy greedy dan jalur yang ditempuh tanpa eksplorasi."),
    ],
    "example": {
        "scenario": "Grid 5x5 dengan start di kiri bawah, goal di kanan atas, rintangan, dan satu jebakan.",
        "input": "300 episode, alpha = 0,15, gamma = 0,9, epsilon awal = 0,2",
        "output": "Q-Table yang memberi jalur aman dari start ke goal",
        "walkthrough": [
            "Awalnya semua Q = 0, sehingga agen banyak bergerak acak dan sering menabrak rintangan.",
            "Misalnya agen berada di (3,0), memilih 'atas', pindah ke (2,0) dengan reward -0,04. "
            "Target Q = -0,04 + 0,9 * max Q(2,0). Jika semua Q masih 0, Q(3,0,atas) menjadi -0,006.",
            "Ketika suatu episode mencapai goal, reward +1 membuat nilai aksi terakhir naik. Nilai itu "
            "menyebar ke belakang melalui pembaruan Q pada episode-episode berikutnya.",
            "Setelah cukup banyak episode, aksi menuju goal memiliki Q lebih tinggi daripada aksi yang "
            "menabrak dinding atau masuk jebakan.",
            "Policy greedy menggambarkan panah di setiap sel. Jalur greedy dari start seharusnya mencapai goal "
            "dengan sekitar 8 langkah pada grid ini.",
        ],
    },
    "pros": [
        "Tidak membutuhkan data berlabel; belajar dari interaksi.",
        "Dapat menangani keputusan berurutan dan trade-off jangka panjang.",
        "Q-Table mudah diperiksa dan dijelaskan untuk state kecil.",
        "Dapat beradaptasi bila reward atau lingkungan berubah.",
    ],
    "cons": [
        "Membutuhkan banyak episode dan eksplorasi.",
        "Q-Table membengkak untuk state kontinu atau sangat banyak.",
        "Sensitif terhadap desain reward; reward yang salah menghasilkan perilaku salah.",
        "Konvergensi tabular membutuhkan asumsi kunjungan state-action yang cukup dan lingkungan stasioner.",
    ],
    "when_fit": [
        "State dan action berjumlah kecil dan diskret.",
        "Ada simulator atau lingkungan aman untuk mencoba banyak episode.",
        "Reward dapat dirancang dengan jelas.",
        "Keputusan bersifat berurutan dan konsekuensi jangka panjang penting.",
    ],
    "when_not_fit": [
        "State kontinu berdimensi tinggi; perlu fungsi aproksimasi atau deep RL.",
        "Data interaksi sangat mahal atau berisiko.",
        "Keputusan satu langkah dan tidak ada konsekuensi berurutan; supervised/rule-based lebih sederhana.",
        "Reward sulit didefinisikan secara adil.",
    ],
    "internal": [
        "Pembaruan Q-Learning memakai selisih temporal (TD error): δ = r + γ max_a' Q(s',a') - Q(s,a). "
        "Nilai Q lama digeser sebesar αδ. Jika α = 1, nilai langsung diganti target; jika α kecil, perubahan halus.",
        "Discount factor γ menentukan horizon. γ = 0 hanya peduli reward langsung; γ mendekati 1 peduli reward "
        "masa depan. Reward goal yang jauh akan menyebar ke belakang seiring episode.",
        "Epsilon-greedy menjaga eksplorasi. Tanpa eksplorasi, agen bisa terjebak pada kebijakan awal yang buruk. "
        "Menurunkan epsilon perlahan mengurangi eksplorasi setelah Q-Table cukup terisi.",
        "Q-Learning adalah off-policy: ia memperbarui nilai berdasarkan aksi terbaik berikutnya, meskipun aksi "
        "yang diambil saat eksplorasi berbeda. Pada lingkungan deterministik dan kunjungan cukup, Q-Table "
        "konvergen ke nilai optimal.",
    ],
}


def run_demo(ui):
    from ..demonstrations.q_learning_demo import run

    return run(ui)

