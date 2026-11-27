"""Demonstrasi interaktif Q-Learning pada grid world."""

from __future__ import annotations

import numpy as np

from ..data.loader import load_json
from ..methods.q_learning import ACTION_NAMES, GridWorld, QLearningAgent


def _show_grid(ui, env: GridWorld, agent=None, policy=None, path=None, title: str | None = None) -> None:
    if title:
        ui.section(title)
    for line in env.render(agent=agent, policy=policy, path=path):
        ui.code(line)
    ui.info("S=start, G=goal, #=rintangan, T=jebakan, A=posisi agen, *=jalur, panah=kebijakan greedy.")


def _learning_blocks(agent: QLearningAgent, blocks: int = 5) -> list[list[str]]:
    returns = agent.episode_returns
    steps = agent.episode_steps
    if not returns:
        return []
    size = max(1, len(returns) // blocks)
    rows = []
    for start in range(0, len(returns), size):
        end = min(len(returns), start + size)
        if start >= len(returns):
            break
        rows.append(
            [
                f"{start + 1}-{end}",
                f"{np.mean(returns[start:end]):+.3f}",
                f"{np.mean(steps[start:end]):.1f}",
            ]
        )
    return rows


def run(ui) -> None:
    ui.title("Demo: Reinforcement Learning / Q-Learning", "Agen belajar dari reward")
    config = load_json("methods/q_learning_grid.json")
    env = GridWorld.from_config(config)
    _show_grid(ui, env, title="Lingkungan grid 5x5")
    ui.text(
        "Agen mulai dari S dan ingin mencapai G. Setiap langkah mendapat reward kecil negatif, "
        "goal memberi +1, jebakan memberi -1. Agen tidak diberi tahu jalur yang benar."
    )

    episodes = ui.ask_int("Jumlah episode (0-2000)", 0, 2000, 250)
    alpha = ui.ask_float("Learning rate alpha (0,01-1,0)", 0.01, 1.0, 0.15)
    gamma = ui.ask_float("Discount factor gamma (0-1)", 0.0, 1.0, 0.9)
    epsilon = ui.ask_float("Epsilon eksplorasi (0-1)", 0.0, 1.0, 0.2)
    decay = ui.ask_yes_no("Kurangi epsilon selama training (epsilon decay)?", True)

    agent = QLearningAgent(
        env, learning_rate=alpha, discount_factor=gamma, epsilon=epsilon, random_state=42
    )
    ui.section("Q-Table awal")
    initial = agent.q_values(env.start)
    ui.table(
        ["State awal", "Action", "Q awal"],
        [[str(env.start), name, f"{value:.3f}"] for name, value in zip(ACTION_NAMES, initial)],
    )

    agent.train(
        episodes=episodes,
        epsilon_decay=0.99 if decay else 1.0,
        min_epsilon=0.02,
        max_steps=env.max_steps,
    )
    summary = agent.summary()
    ui.section("Perubahan Q-Table pada state awal")
    final_start = agent.q_values(env.start)
    ui.table(
        ["Action", "Q awal", "Q akhir", "Perubahan"],
        [
            [name, f"{before:+.4f}", f"{after:+.4f}", f"{after - before:+.4f}"]
            for name, before, after in zip(ACTION_NAMES, initial, final_start)
        ],
        title=f"Q({env.start[0]},{env.start[1]}, action) sebelum vs sesudah training",
    )
    ui.section("Perkembangan pembelajaran")
    if episodes == 0:
        ui.warning("Tidak ada episode, jadi Q-Table masih nol dan kebijakan belum berarti.")
    else:
        ui.table(
            ["Episode", "Rata-rata return", "Rata-rata langkah"],
            _learning_blocks(agent),
            title="Return per blok episode",
        )
        ui.kv(
            [
                ("Total episode", str(summary["episodes"])),
                ("Rata-rata 50 episode terakhir", f"{summary['last_50_average']:+.3f}"),
                ("Return terbaik", f"{summary['best_return']:+.3f}"),
                ("Rata-rata langkah", f"{summary['average_steps']:.1f}"),
            ]
        )
        ui.text(
            "Return awal biasanya rendah karena agen banyak menabrak dinding atau masuk jebakan. "
            "Return meningkat ketika nilai Q menyebar dari goal ke aksi-aksi sebelumnya."
        )

    ui.section("Q-Table untuk state pilihan")
    row = ui.ask_int("Baris state (0-4)", 0, env.rows - 1, env.start[0])
    col = ui.ask_int("Kolom state (0-4)", 0, env.cols - 1, env.start[1])
    if (row, col) in env.obstacles:
        ui.warning("State tersebut adalah rintangan; tidak ada action yang valid.")
    else:
        q_values = agent.q_values((row, col))
        best = int(np.argmax(q_values))
        ui.table(
            ["Action", "Q", "Keterangan"],
            [
                [name, f"{value:+.4f}", "terbaik" if index == best else ""]
                for index, (name, value) in enumerate(zip(ACTION_NAMES, q_values))
            ],
            title=f"Q({row},{col}, action)",
        )
        ui.text(
            "Nilai Q adalah perkiraan return masa depan jika action dipilih dari state ini. "
            "Aksi dengan Q tertinggi menjadi pilihan greedy."
        )

    policy = agent.policy()
    _show_grid(ui, env, agent=env.start, policy=policy, title="Kebijakan greedy (tanpa eksplorasi)")

    path, reached = agent.greedy_path()
    if reached:
        ui.success(f"Jalur greedy mencapai goal dalam {len(path) - 1} langkah: {path}")
    else:
        ui.warning(
            "Jalur greedy belum mencapai goal. Ini dapat terjadi jika episode terlalu sedikit "
            "atau eksplorasi belum cukup. Coba tambah episode atau ubah epsilon."
        )
    if len(path) > 1:
        trace_rows = []
        for index in range(len(path) - 1):
            state = path[index]
            action = agent.best_action(state)
            result = env.step(state, action)
            trace_rows.append(
                [
                    index + 1,
                    str(state),
                    ACTION_NAMES[action],
                    str(result.next_state),
                    f"{result.reward:+.2f}",
                    result.event,
                ]
            )
        ui.table(
            ["Langkah", "State", "Action", "State baru", "Reward", "Kejadian"],
            trace_rows,
            title="Jejak eksekusi kebijakan greedy",
        )

    ui.section("Ringkasan mekanisme")
    ui.bullet(
        [
            "Q(s,a) menyimpan perkiraan nilai memilih aksi a di state s.",
            "Pembaruan: Q <- Q + alpha * (reward + gamma * max Q(s') - Q).",
            "Epsilon-greedy menyeimbangkan eksplorasi dan eksploitasi.",
            "Reward adalah sinyal desain; mengubah reward akan mengubah perilaku agen.",
        ]
    )

    if ui.ask_yes_no("Ulangi demonstrasi Q-Learning?", False):
        run(ui)
