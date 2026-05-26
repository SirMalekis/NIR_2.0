"""
visualization.py — Визуализация результатов экспериментов.

Функции:
  plot_topology_comparison()   — столбчатый график LCC + Eff по топологиям
  plot_parameter_sweep()       — 4 графика однофакторного анализа (2×2)
  plot_strategy_comparison()   — сравнение FIFO vs Triage (Этап 2/3)
  plot_attack_vector_analysis()— сравнение стратегий атак (Этап 3)
  plot_time_series()           — временные ряды метрик одной симуляции
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Палитра топологий (единая для всех графиков)
TOPO_COLORS = {
    "star":      "#e74c3c",  # красный
    "full_mesh": "#3498db",  # синий
    "ring":      "#2ecc71",  # зелёный
    "bus":       "#f39c12",  # оранжевый
}

plt.rcParams.update({
    "font.family":  "DejaVu Sans",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
})


# ---------------------------------------------------------------------------
# 1. Сравнение топологий (итог одной серии экспериментов)
# ---------------------------------------------------------------------------
def plot_topology_comparison(
    results: dict,         # {topo: run_monte_carlo output}
    title: str = "Сравнение топологий",
    save_path: str | None = "topology_comparison.png",
) -> plt.Figure:
    topologies = list(results.keys())
    x = np.arange(len(topologies))
    width = 0.28

    lcc    = [results[t]["lcc_mean"]   for t in topologies]
    eff    = [results[t]["eff_mean"]   for t in topologies]
    w_surv = [results[t]["weighted_surv_mean"] for t in topologies]

    lcc_e    = [results[t]["lcc_std"]   for t in topologies]
    eff_e    = [results[t]["eff_std"]   for t in topologies]
    w_surv_e = [results[t]["weighted_surv_std"] for t in topologies]

    fig, ax = plt.subplots(figsize=(13, 6))

    r1 = ax.bar(x - width, lcc,    width, label="LCC Ratio φ",
                color=[TOPO_COLORS.get(t, "grey") for t in topologies],
                yerr=lcc_e, capsize=4, alpha=0.85)
    r2 = ax.bar(x,          eff,   width, label="Норм. Эффективность E/E₀",
                color=[TOPO_COLORS.get(t, "grey") for t in topologies],
                yerr=eff_e, capsize=4, alpha=0.55, hatch="//")
    r3 = ax.bar(x + width,  w_surv, width, label="Взвеш. Живучесть φ_w",
                color=[TOPO_COLORS.get(t, "grey") for t in topologies],
                yerr=w_surv_e, capsize=4, alpha=0.35, hatch="xx")

    ax.set_xticks(x)
    ax.set_xticklabels([t.upper() for t in topologies], fontsize=11)
    ax.set_ylabel("Значение метрики (0 – 1)")
    ax.set_ylim(0, 1.15)
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.4)

    for rect in list(r1) + list(r2) + list(r3):
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3), textcoords="offset points",
            ha="center", va="bottom", fontsize=7.5,
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Сохранено: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 2. Однофакторный параметрический анализ (4 субплота)
# ---------------------------------------------------------------------------
def plot_parameter_sweep(
    sweep_data: dict,
    # {param_name: {topology: (means, stds, eff_means, eff_stds)}}
    x_ranges: dict,
    # {param_name: np.ndarray значений}
    x_labels: dict | None = None,
    save_path: str | None = "parameter_sweep.png",
) -> plt.Figure:
    param_titles = {
        "lambda":    "1. Влияние интенсивности атак (λ)",
        "resources": "2. Влияние запаса ресурсов (R_total)",
        "mu":        "3. Влияние скорости восстановления (μ)",
        "P_attack":  "4. Влияние уязвимости узлов (P_attack)",
    }
    default_xlabels = {
        "lambda":    "Интенсивность атак λ",
        "resources": "Глобальные ресурсы R_total (ед.)",
        "mu":        "Скорость восстановления μ",
        "P_attack":  "Вероятность успеха атаки P_attack",
    }
    if x_labels is None:
        x_labels = default_xlabels

    params = list(sweep_data.keys())
    n = len(params)
    cols = 2
    rows = (n + 1) // cols

    fig, axs = plt.subplots(rows, cols, figsize=(16, 5 * rows))
    fig.suptitle("Комплексный однофакторный анализ устойчивости", fontsize=14)
    axs_flat = axs.flatten() if n > 1 else [axs]

    for idx, param in enumerate(params):
        ax = axs_flat[idx]
        x_vals = x_ranges[param]

        for topo, (lcc_m, lcc_s, _, _) in sweep_data[param].items():
            color = TOPO_COLORS.get(topo, "grey")
            ax.plot(x_vals, lcc_m, "o-", label=topo.upper(),
                    color=color, linewidth=1.8)
            ax.fill_between(x_vals, lcc_m - lcc_s, lcc_m + lcc_s,
                            color=color, alpha=0.12)

        ax.set_title(param_titles.get(param, param))
        ax.set_xlabel(x_labels.get(param, param))
        ax.set_ylabel("Живучесть φ (LCC Ratio)")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.35)

    # Скрываем лишние субплоты
    for idx in range(n, len(axs_flat)):
        axs_flat[idx].set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Сохранено: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 3. Сравнение стратегий Gatekeeper (Этап 2 / Этап 3)
# ---------------------------------------------------------------------------
def plot_strategy_comparison(
    results: dict,         # {topo: {gk: {r_level: mc_result}}}
    resource_levels: list,
    metric: str = "lcc_mean",
    save_path: str | None = "strategy_comparison.png",
) -> plt.Figure:
    topologies = list(results.keys())
    n_topo = len(topologies)

    fig, axs = plt.subplots(1, n_topo, figsize=(6 * n_topo, 5), sharey=True)
    if n_topo == 1:
        axs = [axs]

    fig.suptitle(
        f"FIFO vs Triage Gatekeeper — метрика: {metric.replace('_mean','').upper()}",
        fontsize=13,
    )

    gk_styles = {
        "fifo":   {"ls": "--", "marker": "s", "label": "FIFO (базовый)"},
        "triage": {"ls": "-",  "marker": "o", "label": "Triage (умный)"},
    }

    for ax, topo in zip(axs, topologies):
        for gk, style in gk_styles.items():
            vals = [results[topo][gk][r][metric] for r in resource_levels]
            stds = [results[topo][gk][r][metric.replace("mean", "std")]
                    for r in resource_levels]
            ax.plot(resource_levels, vals, linestyle=style["ls"],
                    marker=style["marker"], label=style["label"],
                    color="#2c3e50" if gk == "triage" else "#7f8c8d",
                    linewidth=2.0)
            ax.fill_between(
                resource_levels,
                np.array(vals) - np.array(stds),
                np.array(vals) + np.array(stds),
                alpha=0.1,
                color="#2c3e50" if gk == "triage" else "#7f8c8d",
            )

        ax.set_title(f"Топология: {topo.upper()}")
        ax.set_xlabel("Глобальные ресурсы R_total")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.35)
        ax.legend()

    axs[0].set_ylabel("Значение метрики (0 – 1)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Сохранено: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 4. Сравнение векторов атак (Этап 3)
# ---------------------------------------------------------------------------
def plot_attack_vector_analysis(
    results_by_strategy: dict,
    # {attack_strategy: {topology: mc_result}}
    metric: str = "lcc_mean",
    save_path: str | None = "attack_vector_analysis.png",
) -> plt.Figure:
    strategies = list(results_by_strategy.keys())
    topologies = list(next(iter(results_by_strategy.values())).keys())

    x = np.arange(len(topologies))
    width = 0.8 / len(strategies)

    atk_colors = {
        "targeted":  "#e74c3c",
        "random":    "#3498db",
        "cascading": "#8e44ad",
    }
    atk_labels = {
        "targeted":  "Целенаправленная (хаб)",
        "random":    "Случайная",
        "cascading": "Каскадная (эпидемическая)",
    }

    fig, ax = plt.subplots(figsize=(13, 6))
    for i, strat in enumerate(strategies):
        vals = [results_by_strategy[strat][t][metric] for t in topologies]
        stds = [results_by_strategy[strat][t][metric.replace("mean", "std")]
                for t in topologies]
        offset = (i - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width * 0.9,
               label=atk_labels.get(strat, strat),
               color=atk_colors.get(strat, "grey"),
               yerr=stds, capsize=3, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([t.upper() for t in topologies], fontsize=11)
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.15)
    ax.set_title("Анализ динамики деградации при разных векторах атак")
    ax.legend()
    ax.grid(axis="y", alpha=0.35)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Сохранено: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 5. Временные ряды одной симуляции (для качественного анализа)
# ---------------------------------------------------------------------------
def plot_time_series(
    sim_result: dict,
    title: str = "Динамика деградации сети",
    save_path: str | None = "time_series.png",
) -> plt.Figure:
    t = sim_result["time_points"]
    lcc = sim_result["lcc_history"]
    eff = sim_result["eff_norm_history"]
    wsurv = sim_result["weighted_surv_history"]

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(t, lcc,   label="LCC Ratio φ",           color="#e74c3c", lw=2)
    ax.plot(t, eff,   label="Норм. Эффективность E/E₀", color="#3498db", lw=2, ls="--")
    ax.plot(t, wsurv, label="Взвеш. живучесть φ_w",  color="#2ecc71", lw=2, ls="-.")

    t_fail = sim_result.get("first_failure_time")
    if t_fail and t_fail < max(t):
        ax.axvline(t_fail, color="grey", ls=":", lw=1.5,
                   label=f"Первый отказ (t={t_fail:.1f})")

    ax.set_xlabel("Модельное время t")
    ax.set_ylabel("Метрика (0 – 1)")
    ax.set_ylim(-0.05, 1.1)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.35)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Сохранено: {save_path}")
    return fig
