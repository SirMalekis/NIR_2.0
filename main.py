"""
main.py — Точка входа. Управление сценариями экспериментов.

Запуск:
  python main.py --scenario topology     # Этап 1: сравнение топологий
  python main.py --scenario sweep        # Этап 1: однофакторный анализ
  python main.py --scenario strategy     # Этап 2/3: FIFO vs Triage
  python main.py --scenario attack       # Этап 3: векторы атак
  python main.py --scenario timeseries   # Временные ряды (отладка)
  python main.py --scenario all          # Все сценарии последовательно

Параметры:
  --nodes N       Количество узлов (по умолчанию: 30)
  --sims  M       Количество симуляций MC (по умолчанию: 30)
  --hetero        Включить гетерогенный режим (Этап 2)
  --out   DIR     Директория для сохранения графиков
"""

import argparse
import os
import numpy as np

from topology import create_network_topology
from engine import run_detailed_simulation
from experiments import (
    run_topology_comparison,
    run_parameter_sweep,
    run_strategy_comparison,
    run_monte_carlo,
)
from visualization import (
    plot_topology_comparison,
    plot_parameter_sweep,
    plot_strategy_comparison,
    plot_attack_vector_analysis,
    plot_time_series,
)


# =============================================================================
# Глобальные настройки эксперимента
# =============================================================================
TOPOLOGIES     = ["star", "full_mesh", "ring", "bus"]
T              = 150.0
FIXED_LAMBDA   = 0.2
FIXED_RESOURCES = 50.0


def make_topo_kwargs(heterogeneous: bool) -> dict:
    return {
        "base_P_attack":   0.60,
        "base_P_recovery": 0.80,
        "base_mu":         0.20,
        "heterogeneous":   heterogeneous,
    }


# =============================================================================
# Сценарий 1: Сравнение топологий
# =============================================================================
def scenario_topology(num_nodes, n_sims, heterogeneous, out_dir):
    print("\n" + "=" * 65)
    print("СЦЕНАРИЙ 1: Сравнение топологий")
    print("=" * 65)

    topo_kwargs = make_topo_kwargs(heterogeneous)

    output = run_topology_comparison(
        topologies=TOPOLOGIES,
        num_nodes=num_nodes,
        topo_kwargs=topo_kwargs,
        T=T,
        attack_lambda=FIXED_LAMBDA,
        global_resources=FIXED_RESOURCES,
        n_sims=n_sims,
    )
    results = output["results"]
    sig = output["significance"]

    _print_topology_report(results)
    _print_significance_matrix(sig)

    plot_topology_comparison(
        results,
        title=(
            f"Сравнение топологий  |  λ={FIXED_LAMBDA}  "
            f"R={FIXED_RESOURCES}  {'(гетерогенные узлы)' if heterogeneous else ''}"
        ),
        save_path=os.path.join(out_dir, "topology_comparison.png"),
    )


# =============================================================================
# Сценарий 2: Однофакторный параметрический анализ
# =============================================================================
def scenario_sweep(num_nodes, n_sims, heterogeneous, out_dir):
    print("\n" + "=" * 65)
    print("СЦЕНАРИЙ 2: Параметрический анализ (sweep)")
    print("=" * 65)

    topo_kwargs_base = make_topo_kwargs(heterogeneous)

    defaults = {
        "lambda":       FIXED_LAMBDA,
        "resources":    FIXED_RESOURCES,
        "mu":           0.20,
        "P_attack":     0.60,
        "P_recovery":   0.80,
        "heterogeneous": heterogeneous,
    }

    param_ranges = {
        "lambda":    np.linspace(0.05, 0.60, 10),
        "resources": np.linspace(0,  400,    10),
        "mu":        np.linspace(0.01, 0.50, 10),
        "P_attack":  np.linspace(0.10, 0.95, 10),
    }

    sweep_data = {}
    for param, x_vals in param_ranges.items():
        sweep_data[param] = {}
        for topo in TOPOLOGIES:
            print(f"   sweep: {param} / {topo.upper()}")
            lcc_m, lcc_s, eff_m, eff_s = run_parameter_sweep(
                param_name=param,
                param_values=x_vals,
                fixed_params=defaults,
                topology=topo,
                num_nodes=num_nodes,
                n_sims=n_sims,
                T=T,
            )
            sweep_data[param][topo] = (lcc_m, lcc_s, eff_m, eff_s)

    plot_parameter_sweep(
        sweep_data=sweep_data,
        x_ranges=param_ranges,
        save_path=os.path.join(out_dir, "parameter_sweep.png"),
    )


# =============================================================================
# Сценарий 3: Сравнение стратегий восстановления FIFO vs Triage (Этап 2/3)
# =============================================================================
def scenario_strategy(num_nodes, n_sims, heterogeneous, out_dir):
    print("\n" + "=" * 65)
    print("СЦЕНАРИЙ 3: FIFO vs Triage Gatekeeper")
    print("=" * 65)

    # При сравнении стратегий узлы ДОЛЖНЫ быть гетерогенными —
    # иначе Triage идентичен FIFO (все узлы одинакового веса)
    topo_kwargs = make_topo_kwargs(heterogeneous=True)

    resource_levels = [10, 25, 50, 100, 200, 400]

    results = run_strategy_comparison(
        topologies=TOPOLOGIES,
        num_nodes=num_nodes,
        topo_kwargs=topo_kwargs,
        T=T,
        attack_lambda=FIXED_LAMBDA,
        resource_levels=resource_levels,
        n_sims=n_sims,
    )

    _print_strategy_report(results, resource_levels)

    for metric in ("lcc_mean", "weighted_surv_mean"):
        plot_strategy_comparison(
            results=results,
            resource_levels=resource_levels,
            metric=metric,
            save_path=os.path.join(
                out_dir,
                f"strategy_comparison_{metric.replace('_mean','')}.png",
            ),
        )


# =============================================================================
# Сценарий 4: Анализ векторов атак (Этап 3)
# =============================================================================
def scenario_attack_vectors(num_nodes, n_sims, heterogeneous, out_dir):
    print("\n" + "=" * 65)
    print("СЦЕНАРИЙ 4: Анализ векторов атак")
    print("=" * 65)

    topo_kwargs = make_topo_kwargs(heterogeneous)
    attack_strategies = ["targeted", "random", "cascading"]

    results_by_strategy = {}
    for atk_strat in attack_strategies:
        print(f"\n  Стратегия атаки: {atk_strat.upper()}")
        _out = run_topology_comparison(
            topologies=TOPOLOGIES,
            num_nodes=num_nodes,
            topo_kwargs=topo_kwargs,
            T=T,
            attack_lambda=FIXED_LAMBDA,
            global_resources=FIXED_RESOURCES,
            attack_strategy=atk_strat,
            n_sims=n_sims,
        )
        results_by_strategy[atk_strat] = _out["results"]

    _print_attack_report(results_by_strategy)

    plot_attack_vector_analysis(
        results_by_strategy=results_by_strategy,
        metric="lcc_mean",
        save_path=os.path.join(out_dir, "attack_vector_analysis.png"),
    )


# =============================================================================
# Сценарий 5: Временные ряды одной симуляции (отладка / анализ)
# =============================================================================
def scenario_timeseries(num_nodes, heterogeneous, out_dir):
    print("\n" + "=" * 65)
    print("СЦЕНАРИЙ 5: Временные ряды")
    print("=" * 65)

    topo_kwargs = make_topo_kwargs(heterogeneous)

    for topo in TOPOLOGIES:
        G = create_network_topology(topo, num_nodes, **topo_kwargs, seed=42)
        res = run_detailed_simulation(
            G, T, FIXED_LAMBDA, FIXED_RESOURCES,
            attack_strategy="targeted",
            gatekeeper="fifo",
            sample_points=300,
            rng_seed=42,
        )
        plot_time_series(
            sim_result=res,
            title=f"Временные ряды — {topo.upper()}  |  λ={FIXED_LAMBDA}  R={FIXED_RESOURCES}",
            save_path=os.path.join(out_dir, f"timeseries_{topo}.png"),
        )


# =============================================================================
# Вспомогательные функции вывода отчётов
# =============================================================================


def _print_topology_report(results: dict):
    header = f"{'Топология':12s} {'LCC mean':>10s} {'±95% CI':>9s} {'std':>7s} {'Eff/E₀':>8s} {'φ_w':>8s}"
    print(f"\n{'─'*len(header)}")
    print(header)
    print(f"{'─'*len(header)}")
    for topo, r in results.items():
        print(
            f"{topo.upper():12s} "
            f"{r['lcc_mean']:>10.4f} "
            f"±{r['lcc_ci']:>7.4f} "
            f"{r['lcc_std']:>7.4f} "
            f"{r['eff_mean']:>8.4f} "
            f"{r['weighted_surv_mean']:>8.4f}"
        )
    print(f"{'─'*len(header)}")
    print("  * CI = t(0.025, n-1) · s/√n  — интервальная оценка средней (не σ)")


def _print_significance_matrix(sig: dict):
    print(f"\n  Матрица значимости (критерий Манна-Уитни + поправка Холма, α=0.05):")
    print(f"  {'Пара':24s} {'p_raw':>8s} {'p_holm':>8s} {'Итог':>5s}  Направление")
    print(f"  {'─'*65}")
    for (a, b), s in sig.items():
        marker = "**" if s["significant"] else "ns"
        print(
            f"  {a.upper()+' vs '+b.upper():24s} "
            f"{s['p_raw']:>8.4f} {s['p_holm']:>8.4f} {marker:>5s}  {s['direction']}"
        )
    print()


def _print_strategy_report(results, resource_levels):
    for topo in results:
        print("\n  [" + topo.upper() + "]")
        print("  {:>5}  {:>9} {:>8}  {:>9} {:>8}  {:>7}  {:>6}  {}".format(
              "R", "FIFO", "+-CI", "Triage", "+-CI", "delta", "p", "sig"))
        for r in resource_levels:
            f = results[topo]["fifo"][r]
            t = results[topo]["triage"][r]
            s = results[topo]["significance"][r]
            marker = "**" if s["significant"] else "ns"
            delta = t["lcc_mean"] - f["lcc_mean"]
            print("  {:>5.0f}  {:>9.4f} {:>8.4f}  {:>9.4f} {:>8.4f}  {:>+7.4f}  {:>6.4f}  {}".format(
                  r, f["lcc_mean"], f["lcc_ci"], t["lcc_mean"], t["lcc_ci"], delta, s["p"], marker))


def _print_attack_report(results_by_strategy: dict):
    strategies = list(results_by_strategy.keys())
    topologies = list(next(iter(results_by_strategy.values())).keys())

    print(f"\n  {'Топология':12s}", end="")
    for s in strategies:
        print(f"  {s.upper():>10s}", end="")
    print()

    for topo in topologies:
        print(f"  {topo.upper():12s}", end="")
        for s in strategies:
            v = results_by_strategy[s][topo]["lcc_mean"]
            print(f"  {v:>10.4f}", end="")
        print()


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Имитационная модель функциональной устойчивости ИИ v2.0"
    )
    parser.add_argument(
        "--scenario",
        choices=["topology", "sweep", "strategy", "attack", "timeseries", "all"],
        default="topology",
        help="Сценарий эксперимента",
    )
    parser.add_argument("--nodes",  type=int,  default=30,    help="Количество узлов")
    parser.add_argument("--sims",   type=int,  default=30,    help="Симуляций MC")
    parser.add_argument("--hetero", action="store_true",      help="Гетерогенные узлы")
    parser.add_argument("--out",    type=str,  default=".",   help="Папка для графиков")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  Модель функциональной устойчивости ИИ v2.0")
    print(f"  Узлов: {args.nodes}  |  Симуляций: {args.sims}  "
          f"|  Режим: {'гетерогенный' if args.hetero else 'гомогенный'}")
    print(f"{'='*65}")

    if args.scenario in ("topology", "all"):
        scenario_topology(args.nodes, args.sims, args.hetero, args.out)

    if args.scenario in ("sweep", "all"):
        scenario_sweep(args.nodes, args.sims, args.hetero, args.out)

    if args.scenario in ("strategy", "all"):
        scenario_strategy(args.nodes, args.sims, args.hetero, args.out)

    if args.scenario in ("attack", "all"):
        scenario_attack_vectors(args.nodes, args.sims, args.hetero, args.out)

    if args.scenario in ("timeseries", "all"):
        scenario_timeseries(args.nodes, args.hetero, args.out)

    print("\n✓ Готово. Все графики сохранены в:", args.out)


if __name__ == "__main__":
    main()
