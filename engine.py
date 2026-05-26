"""
engine.py — Ядро имитационного моделирования.

Реализует единый движок run_detailed_simulation(), поддерживающий:

  Этап 1 (реализован):
    - Пуассоновский поток атак
    - Стратегии: targeted (хаб), random, cascading (Этап 1.2)
    - Модель глобального пула ресурсов с поглощающим состоянием

  Этап 2 (реализован):
    - Базовый Gatekeeper: FIFO (первым пришёл — первым обслужен)
    - Умный Gatekeeper (Triage): приоритет по весу критичности узла

  Метрики (все в одном прогоне):
    - LCC Ratio
    - Нормированная Global Efficiency
    - Взвешенная живучесть φ_w (Этап 2)
    - Потреблённые ресурсы, время первого отказа, признак истощения ресурсов
"""

import networkx as nx
import numpy as np

from metrics import (
    compute_lcc_ratio,
    compute_normalized_efficiency,
    compute_weighted_survivability,
    compute_initial_efficiency,
)


# ---------------------------------------------------------------------------
# Вспомогательная функция: выбор цели атаки
# ---------------------------------------------------------------------------
def _select_attack_target(
    G_sim: nx.Graph,
    active_nodes: list,
    strategy: str,
    rng: np.random.Generator,
) -> int | None:
    """
    Возвращает индекс целевого узла в соответствии со стратегией атаки.

    Стратегии:
      "targeted"  — атака на хаб (узел с максимальной степенью в
                    текущем подграфе активных узлов)
      "random"    — равновероятный случайный выбор
      "cascading" — атака предпочтительно выбирает соседей уже
                    отказавших узлов (модель эпидемического распространения,
                    Этап 1.2); если таких нет — случайный выбор
    """
    if not active_nodes:
        return None

    if strategy == "targeted":
        # Степени узлов в *полном* графе (не только среди активных),
        # чтобы корректно оценивать связность хабов
        degs = {n: G_sim.degree(n) for n in active_nodes}
        max_d = max(degs.values())
        candidates = [n for n, d in degs.items() if d == max_d]
        return int(rng.choice(candidates))

    elif strategy == "random":
        return int(rng.choice(active_nodes))

    elif strategy == "cascading":
        # Определяем «уязвимых» соседей отказавших узлов
        failed_nodes = [n for n in G_sim.nodes if G_sim.nodes[n]["state"] == 0]
        exposed = set()
        for fn in failed_nodes:
            for nb in G_sim.neighbors(fn):
                if G_sim.nodes[nb]["state"] == 1:
                    exposed.add(nb)

        if exposed:
            # Из «экспонированных» выбираем случайно
            return int(rng.choice(list(exposed)))
        else:
            # Нет соседей отказавших — случайная атака
            return int(rng.choice(active_nodes))

    else:
        raise ValueError(
            f"Неизвестная стратегия атаки: '{strategy}'. "
            f"Допустимые: targeted, random, cascading."
        )


# ---------------------------------------------------------------------------
# Вспомогательная функция: выбор узла для восстановления (Gatekeeper)
# ---------------------------------------------------------------------------
def _select_repair_candidate(
    repair_queue: list,
    G_sim: nx.Graph,
    gatekeeper: str,
    t: float,
) -> list:
    """
    Возвращает отсортированный список узлов, готовых к восстановлению
    в момент t.

    Режимы Gatekeeper:
      "fifo"   — базовый: обслуживаем всех, кто готов (порядок не важен)
      "triage" — умный (Этап 2): сортируем по убыванию веса критичности,
                 чтобы при дефиците ресурсов сначала восстанавливались
                 критичные узлы (серверы > коммутаторы > хосты)
    """
    ready = [
        n for n in repair_queue
        if G_sim.nodes[n].get("recovery_end_time", -1) not in (-1, float("inf"))
        and G_sim.nodes[n]["recovery_end_time"] <= t
        and G_sim.nodes[n]["state"] == 0
    ]

    if gatekeeper == "triage" and ready:
        # Сортировка по убыванию веса критичности
        ready.sort(key=lambda n: G_sim.nodes[n].get("weight", 1.0), reverse=True)

    return ready


# ---------------------------------------------------------------------------
# Основной движок симуляции
# ---------------------------------------------------------------------------
def run_detailed_simulation(
    G: nx.Graph,
    T: float,
    attack_lambda: float,
    total_global_resources: float,
    # Стратегия атаки
    attack_strategy: str = "targeted",
    # Gatekeeper (Этап 2)
    gatekeeper: str = "fifo",
    # Дискретизация времени
    sample_points: int = 200,
    # Воспроизводимость
    rng_seed: int | None = None,
) -> dict:
    """
    Запускает одну реализацию имитационной модели.

    Возвращает словарь:
      lcc_history          : list[float] — φ_LCC в каждой точке времени
      eff_norm_history     : list[float] — нормированная E_glob(t)/E_glob(0)
      weighted_surv_history: list[float] — φ_weighted(t) (Этап 2)
      time_points          : np.ndarray  — ось времени
      first_failure_time   : float       — момент первого отказа
      resources_consumed   : float       — суммарно потрачено ресурсов
      global_resource_exhausted: bool    — был ли исчерпан пул
      recoveries_success   : int         — количество успешных восстановлений
      recoveries_failed    : int         — количество неудачных попыток
    """
    G_sim = G.copy()
    rng = np.random.default_rng(rng_seed)

    N = G_sim.number_of_nodes()
    current_resources = float(total_global_resources)

    # E_glob(t=0) — рассчитывается один раз для нормировки
    E0 = compute_initial_efficiency(G_sim)

    # --- Статистика ---
    stats = {
        "lcc_history": [],
        "eff_norm_history": [],
        "weighted_surv_history": [],
        "time_points": None,
        "first_failure_time": T,       # Если атак не было — T
        "resources_consumed": 0.0,
        "global_resource_exhausted": False,
        "recoveries_success": 0,
        "recoveries_failed": 0,
    }

    # --- Генерация потока атак (метод обратной функции распределения) ---
    # τ_attack ~ Exp(λ), моменты генерируются заранее для эффективности
    attack_times = []
    if attack_lambda > 0:
        t_curr = rng.exponential(1.0 / attack_lambda)
        while t_curr <= T:
            attack_times.append(t_curr)
            t_curr += rng.exponential(1.0 / attack_lambda)
    attack_times = np.array(attack_times)
    attack_idx = 0
    failure_occurred = False

    time_points = np.linspace(0, T, sample_points)
    stats["time_points"] = time_points

    # --- Основной цикл (дискретное время) ---
    for t in time_points:

        # ================================================================
        # ШАГ A: Обработка атак
        # (атаки обрабатываются ПЕРЕД восстановлением на данном шаге,
        #  чтобы восстановление могло реагировать на новые отказы)
        # ================================================================
        while attack_idx < len(attack_times) and attack_times[attack_idx] <= t:
            curr_attack_time = attack_times[attack_idx]

            active_nodes = [n for n in G_sim.nodes if G_sim.nodes[n]["state"] == 1]
            if active_nodes:
                target = _select_attack_target(
                    G_sim, active_nodes, attack_strategy, rng
                )

                if target is not None:
                    p_atk = G_sim.nodes[target]["P_attack"]
                    if rng.random() < p_atk:
                        # Успешная атака
                        G_sim.nodes[target]["state"] = 0

                        if not failure_occurred:
                            stats["first_failure_time"] = curr_attack_time
                            failure_occurred = True

                        # Планируем момент готовности к ремонту
                        # T_rec ~ Exp(μ) — время обслуживания
                        mu = max(G_sim.nodes[target]["mu"], 1e-9)
                        wait = rng.exponential(1.0 / mu)
                        G_sim.nodes[target]["recovery_end_time"] = (
                            curr_attack_time + wait
                        )

            attack_idx += 1

        # ================================================================
        # ШАГ B: Процесс восстановления (Gatekeeper Logic)
        # ================================================================
        # Формируем очередь узлов, ожидающих ремонта
        repair_queue = [
            n for n in G_sim.nodes
            if G_sim.nodes[n]["state"] == 0
            and G_sim.nodes[n].get("recovery_end_time", -1) != float("inf")
            and G_sim.nodes[n].get("recovery_end_time", -1) != -1
        ]

        # Выбираем кандидатов, отсортированных по политике Gatekeeper
        candidates = _select_repair_candidate(repair_queue, G_sim, gatekeeper, t)

        for node in candidates:
            data = G_sim.nodes[node]
            cost = data["C_repair"]

            if current_resources >= cost:
                # --- Консервативная модель предоплаты ---
                # Ресурс резервируется при начале попытки восстановления
                # (соответствует разделу 2.2.3 работы, сценарий А)
                current_resources -= cost
                stats["resources_consumed"] += cost

                if rng.random() < data["P_recovery"]:
                    # Успешное восстановление
                    data["state"] = 1
                    data["recovery_end_time"] = -1
                    stats["recoveries_success"] += 1
                else:
                    # Неудача: ресурс потрачен, планируем следующую попытку
                    stats["recoveries_failed"] += 1
                    mu = max(data["mu"], 1e-9)
                    wait = rng.exponential(1.0 / mu)
                    data["recovery_end_time"] = t + wait
            else:
                # --- Сценарий Б: дефицит ресурсов ---
                # Узел переходит в поглощающее состояние (невосполнимая потеря)
                stats["global_resource_exhausted"] = True
                data["recovery_end_time"] = float("inf")

        # ================================================================
        # ШАГ C: Расчёт метрик в текущий момент времени
        # ================================================================
        stats["lcc_history"].append(compute_lcc_ratio(G_sim, N))
        stats["eff_norm_history"].append(
            compute_normalized_efficiency(G_sim, E0)
        )
        stats["weighted_surv_history"].append(
            compute_weighted_survivability(G_sim)
        )

    return stats
