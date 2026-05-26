"""
metrics.py — Метрики оценки функциональной устойчивости сети.

Реализует:
  - LCC Ratio (коэффициент структурной связности)
  - Нормированная Global Efficiency (относительно начального состояния)
  - Взвешенная живучесть φ_weighted (Этап 2)
  - Resource Exhaustion Indicator
"""

import networkx as nx
import numpy as np


def compute_lcc_ratio(G_sim: nx.Graph, N_total: int) -> float:
    """
    Коэффициент структурной связности (LCC Ratio).

    φ_LCC = |V(LCC_t)| / N

    где LCC_t — наибольшая связная компонента подграфа
    активных (state=1) узлов.
    """
    active = [n for n in G_sim.nodes if G_sim.nodes[n]["state"] == 1]
    if not active:
        return 0.0

    H = G_sim.subgraph(active)
    if len(H) == 0:
        return 0.0

    largest_cc = max(nx.connected_components(H), key=len)
    return len(largest_cc) / N_total


def compute_global_efficiency(G_sim: nx.Graph) -> float:
    """
    Абсолютная Global Efficiency подграфа активных узлов.

    E_glob = 1 / (n*(n-1)) * Σ_{i≠j} 1/d_ij

    Если путь между i и j отсутствует — 1/d_ij = 0.
    """
    active = [n for n in G_sim.nodes if G_sim.nodes[n]["state"] == 1]
    if len(active) < 2:
        return 0.0

    H = G_sim.subgraph(active)
    return nx.global_efficiency(H)


def compute_normalized_efficiency(G_sim: nx.Graph, E0: float) -> float:
    """
    Нормированная Global Efficiency: E_glob(t) / E_glob(t=0).

    Показывает деградацию производительности относительно
    начального (неповрежденного) состояния сети.

    E0 — эффективность графа в момент t=0 (рассчитывается один раз
    до запуска симуляции и передаётся как аргумент).
    """
    if E0 <= 0:
        return 0.0
    return compute_global_efficiency(G_sim) / E0


def compute_weighted_survivability(G_sim: nx.Graph) -> float:
    """
    Взвешенная живучесть (Этап 2).

    φ_w = Σ(w_i * z_i(t)) / Σ(w_i)

    Учитывает критичность узлов: потеря сервера штрафуется
    сильнее, чем потеря рядового хоста.
    """
    total_weight = 0.0
    active_weight = 0.0

    for n, data in G_sim.nodes(data=True):
        w = data.get("weight", 1.0)
        total_weight += w
        if data["state"] == 1:
            active_weight += w

    if total_weight == 0:
        return 0.0
    return active_weight / total_weight


def compute_initial_efficiency(G: nx.Graph) -> float:
    """
    Рассчитывает E_glob(t=0) для нормировки.
    Вызывается один раз перед запуском симуляции.
    """
    return nx.global_efficiency(G)
