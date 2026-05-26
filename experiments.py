"""
experiments.py — Менеджер экспериментов: Монте-Карло и параметрические развёртки.

Статистическая методология
---------------------------
Каждый прогон Монте-Карло даёт выборку X = {x_1, ..., x_n} значений метрики.

Доверительный интервал для генеральной средней (уровень 1-α = 0.95):

    CI = x̄  ±  t(α/2, n-1)  ·  s / √n

где t — квантиль распределения Стьюдента (scipy.stats.t).
Это в √n раз уже, чем ±σ, которое является лишь мерой разброса,
но НЕ интервальной оценкой средней.

Для сравнения двух условий используется:
  - критерий Манна-Уитни (непараметрический, не требует нормальности)
  - поправка Холма на множественные сравнения

Функции:
  confidence_interval()    — полуширина 95% ДИ по выборке
  pairwise_significance()  — попарные тесты Манна-Уитни с поправкой Холма
  run_monte_carlo()        — MC-прогон; возвращает статистику + сырые выборки
  run_topology_comparison()— сравнение топологий с матрицей p-значений
  run_parameter_sweep()    — однофакторный анализ
  run_strategy_comparison()— сравнение Gatekeeper-стратегий
"""

import time
import numpy as np
from scipy import stats
from itertools import combinations

from topology import create_network_topology
from engine import run_detailed_simulation


# ---------------------------------------------------------------------------
# Утилита: доверительный интервал по выборке
# ---------------------------------------------------------------------------
def confidence_interval(
    samples: np.ndarray,
    alpha: float = 0.05,
) -> tuple:
    """
    Возвращает (half_width, se).

    half_width — полуширина 95% ДИ: t(α/2, n-1) · s/√n
    se         — стандартная ошибка среднего: s/√n

    Если n < 2 — возвращает (nan, nan).
    """
    n = len(samples)
    if n < 2:
        return float("nan"), float("nan")

    se = float(np.std(samples, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1 - alpha / 2, df=n - 1))
    return t_crit * se, se


# ---------------------------------------------------------------------------
# Утилита: попарные тесты Манна-Уитни с поправкой Холма
# ---------------------------------------------------------------------------
def pairwise_significance(
    raw_samples: dict,
    alpha: float = 0.05,
) -> dict:
    """
    Выполняет все попарные тесты Манна-Уитни и применяет поправку Холма.

    raw_samples: {label: np.ndarray выборки}

    Возвращает:
      {(label_a, label_b): {"U", "p_raw", "p_holm", "significant", "direction"}}

    direction: "A > B" / "B > A" / "~" (статистически неотличимы)
    """
    labels = list(raw_samples.keys())
    pairs = list(combinations(labels, 2))
    n_tests = len(pairs)

    raw_p = []
    U_vals = []
    for a, b in pairs:
        U, p = stats.mannwhitneyu(
            raw_samples[a], raw_samples[b], alternative="two-sided"
        )
        U_vals.append(float(U))
        raw_p.append(float(p))

    # Поправка Холма: сортируем по возрастанию p,
    # умножаем на (n_tests - rank), монотонизируем
    order = np.argsort(raw_p)
    p_holm = np.array(raw_p, dtype=float)
    for rank, idx in enumerate(order):
        p_holm[idx] = min(raw_p[idx] * (n_tests - rank), 1.0)
    for rank in range(1, n_tests):
        i_prev, i_curr = order[rank - 1], order[rank]
        p_holm[i_curr] = max(p_holm[i_curr], p_holm[i_prev])

    output = {}
    for k, (a, b) in enumerate(pairs):
        sig = bool(p_holm[k] < alpha)
        if sig:
            direction = (f"{a} > {b}" if np.mean(raw_samples[a]) > np.mean(raw_samples[b])
                         else f"{b} > {a}")
        else:
            direction = "~"
        output[(a, b)] = {
            "U": U_vals[k],
            "p_raw": raw_p[k],
            "p_holm": float(p_holm[k]),
            "significant": sig,
            "direction": direction,
        }
    return output


# ---------------------------------------------------------------------------
# Базовый Monte-Carlo
# ---------------------------------------------------------------------------
def run_monte_carlo(
    topology: str,
    num_nodes: int,
    topo_kwargs: dict,
    T: float,
    attack_lambda: float,
    global_resources: float,
    attack_strategy: str = "targeted",
    gatekeeper: str = "fifo",
    n_sims: int = 30,
    ci_alpha: float = 0.05,
) -> dict:
    """
    Запускает n_sims независимых прогонов симуляции.

    Возвращаемые ключи (на примере метрики lcc):
      lcc_mean     — выборочное среднее
      lcc_std      — выборочное станд. отклонение (мера разброса выборки)
      lcc_ci       — полуширина 95% ДИ = t * s/√n  ← ПРАВИЛЬНЫЙ интервал
      lcc_se       — стандартная ошибка s/√n
      lcc_samples  — сырая выборка (для тестов значимости)

    То же самое для: eff, weighted_surv, first_fail, resources.
    exhaustion_rate — доля прогонов с истощением пула ресурсов.
    """
    batch = {
        "lcc": [], "eff": [], "weighted_surv": [],
        "first_fail": [], "resources": [], "exhausted": [],
    }

    for i in range(n_sims):
        seed = (int(time.time() * 1000) % (2**31)) + i
        G = create_network_topology(topology, num_nodes, **topo_kwargs, seed=seed)
        res = run_detailed_simulation(
            G, T, attack_lambda, global_resources,
            attack_strategy=attack_strategy,
            gatekeeper=gatekeeper,
            rng_seed=seed,
        )
        batch["lcc"].append(np.mean(res["lcc_history"]))
        batch["eff"].append(np.mean(res["eff_norm_history"]))
        batch["weighted_surv"].append(np.mean(res["weighted_surv_history"]))
        batch["first_fail"].append(res["first_failure_time"])
        batch["resources"].append(res["resources_consumed"])
        batch["exhausted"].append(int(res["global_resource_exhausted"]))

    out = {}
    for key in ("lcc", "eff", "weighted_surv", "first_fail", "resources"):
        arr = np.array(batch[key])
        ci_hw, se = confidence_interval(arr, alpha=ci_alpha)
        out[f"{key}_mean"]    = float(np.mean(arr))
        out[f"{key}_std"]     = float(np.std(arr, ddof=1))
        out[f"{key}_ci"]      = ci_hw
        out[f"{key}_se"]      = se
        out[f"{key}_samples"] = arr

    out["exhaustion_rate"] = float(np.mean(batch["exhausted"]))
    return out


# ---------------------------------------------------------------------------
# Сравнение топологий
# ---------------------------------------------------------------------------
def run_topology_comparison(
    topologies: list,
    num_nodes: int,
    topo_kwargs: dict,
    T: float,
    attack_lambda: float,
    global_resources: float,
    attack_strategy: str = "targeted",
    gatekeeper: str = "fifo",
    n_sims: int = 30,
) -> dict:
    """
    Прогоняет MC для каждой топологии и добавляет матрицу значимости.

    Возвращает:
      "results"      : {topo: run_monte_carlo output}
      "significance" : {(topo_a, topo_b): pairwise_significance output}
    """
    results = {}
    for topo in topologies:
        print(f"   [{topo.upper():10s}] запуск {n_sims} симуляций...", flush=True)
        results[topo] = run_monte_carlo(
            topology=topo, num_nodes=num_nodes, topo_kwargs=topo_kwargs,
            T=T, attack_lambda=attack_lambda, global_resources=global_resources,
            attack_strategy=attack_strategy, gatekeeper=gatekeeper, n_sims=n_sims,
        )

    # Попарная значимость по LCC
    lcc_samples = {t: results[t]["lcc_samples"] for t in topologies}
    sig = pairwise_significance(lcc_samples)

    return {"results": results, "significance": sig}


# ---------------------------------------------------------------------------
# Однофакторный параметрический анализ
# ---------------------------------------------------------------------------
def run_parameter_sweep(
    param_name: str,
    param_values: np.ndarray,
    fixed_params: dict,
    topology: str,
    num_nodes: int,
    attack_strategy: str = "targeted",
    gatekeeper: str = "fifo",
    n_sims: int = 20,
    T: float = 150.0,
) -> tuple:
    """
    Прогоняет MC, меняя один параметр по диапазону.

    Возвращает: (lcc_means, lcc_ci, eff_means, eff_ci)
    где *_ci — полуширины 95% ДИ (не σ!).
    """
    lcc_means, lcc_ci = [], []
    eff_means, eff_ci = [], []

    for val in param_values:
        sim_lambda    = fixed_params["lambda"]
        sim_resources = fixed_params["resources"]
        heterogeneous = fixed_params.get("heterogeneous", False)

        topo_args = {
            "base_P_attack":   fixed_params["P_attack"],
            "base_P_recovery": fixed_params.get("P_recovery", 0.8),
            "base_mu":         fixed_params["mu"],
            "heterogeneous":   heterogeneous,
        }

        if param_name == "lambda":
            sim_lambda = val
        elif param_name == "resources":
            sim_resources = val
        elif param_name == "mu":
            topo_args["base_mu"] = val
        elif param_name == "P_attack":
            topo_args["base_P_attack"] = val
        else:
            raise ValueError(f"Неизвестный параметр: '{param_name}'")

        res = run_monte_carlo(
            topology=topology, num_nodes=num_nodes, topo_kwargs=topo_args,
            T=T, attack_lambda=sim_lambda, global_resources=sim_resources,
            attack_strategy=attack_strategy, gatekeeper=gatekeeper, n_sims=n_sims,
        )
        lcc_means.append(res["lcc_mean"])
        lcc_ci.append(res["lcc_ci"])
        eff_means.append(res["eff_mean"])
        eff_ci.append(res["eff_ci"])

    return (
        np.array(lcc_means), np.array(lcc_ci),
        np.array(eff_means),  np.array(eff_ci),
    )


# ---------------------------------------------------------------------------
# Сравнение стратегий Gatekeeper (Этап 2 / Этап 3)
# ---------------------------------------------------------------------------
def run_strategy_comparison(
    topologies: list,
    num_nodes: int,
    topo_kwargs: dict,
    T: float,
    attack_lambda: float,
    resource_levels: list,
    attack_strategy: str = "targeted",
    n_sims: int = 30,
) -> dict:
    """
    Сравнивает FIFO и Triage при разных уровнях ресурсов.
    Для каждой пары (topo, R) добавляет тест значимости FIFO vs Triage.

    Возвращает:
      {topo: {"fifo": {R: mc_result}, "triage": {R: mc_result},
              "significance": {R: {"significant", "p_holm", "direction"}}}}
    """
    output = {}
    for topo in topologies:
        output[topo] = {"fifo": {}, "triage": {}, "significance": {}}
        for gk in ("fifo", "triage"):
            for r in resource_levels:
                print(f"   [{topo.upper():10s}] gk={gk:6s} R={r:5.0f} → {n_sims} сим.",
                      flush=True)
                output[topo][gk][r] = run_monte_carlo(
                    topology=topo, num_nodes=num_nodes, topo_kwargs=topo_kwargs,
                    T=T, attack_lambda=attack_lambda, global_resources=r,
                    attack_strategy=attack_strategy, gatekeeper=gk, n_sims=n_sims,
                )

        # Тест значимости FIFO vs Triage при каждом уровне ресурсов
        for r in resource_levels:
            samples = {
                "fifo":   output[topo]["fifo"][r]["lcc_samples"],
                "triage": output[topo]["triage"][r]["lcc_samples"],
            }
            U, p = stats.mannwhitneyu(
                samples["fifo"], samples["triage"], alternative="two-sided"
            )
            sig = bool(p < 0.05)
            m_f = np.mean(samples["fifo"])
            m_t = np.mean(samples["triage"])
            output[topo]["significance"][r] = {
                "U": float(U),
                "p": float(p),
                "significant": sig,
                "direction": ("triage > fifo" if (sig and m_t > m_f)
                              else "fifo > triage" if (sig and m_f > m_t)
                              else "~"),
            }

    return output
