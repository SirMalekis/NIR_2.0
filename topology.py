"""
topology.py — Генерация сетевых топологий информационной инфраструктуры.

Поддерживает:
  - Базовые топологии: star, ring, bus, full_mesh
  - Гетерогенные узлы с весами критичности (Этап 2)
  - Расширяемые типы узлов: server, switch, host (Этап 4)
"""

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Типы узлов (Этап 2 / Этап 4)
# ---------------------------------------------------------------------------
NODE_PROFILES = {
    "server": {
        "P_attack":   0.55,   # Серверы более защищены
        "P_recovery": 0.85,
        "mu":         0.15,
        "C_repair":   3,      # Стоимость восстановления выше
        "weight":     3.0,    # Критичность для взвешенной метрики
    },
    "switch": {
        "P_attack":   0.65,   # Коммутаторы — частая цель
        "P_recovery": 0.90,
        "mu":         0.30,   # Восстанавливаются быстрее
        "C_repair":   2,
        "weight":     2.0,
    },
    "host": {
        "P_attack":   0.70,   # Рядовые хосты наименее защищены
        "P_recovery": 0.75,
        "mu":         0.20,
        "C_repair":   1,
        "weight":     1.0,
    },
}

# Доля узлов каждого типа в гетерогенной сети
DEFAULT_NODE_MIX = {
    "server": 0.15,  # 15% — серверы
    "switch": 0.20,  # 20% — коммутаторы
    "host":   0.65,  # 65% — рядовые хосты
}


def create_network_topology(
    topology_type: str,
    num_nodes: int,
    # Базовые параметры (гомогенный режим)
    base_P_attack: float = 0.6,
    base_P_recovery: float = 0.8,
    base_mu: float = 0.2,
    base_C_repair: int = 2,
    base_weight: float = 1.0,
    # Режим гетерогенности (Этап 2)
    heterogeneous: bool = False,
    node_mix: dict | None = None,
    # Воспроизводимость
    seed: int | None = None,
) -> nx.Graph:
    """
    Создаёт граф информационной инфраструктуры.

    Параметры узла:
        state        : 1 = работоспособен, 0 = отказ
        P_attack     : вероятность успешной атаки на узел
        P_recovery   : вероятность успеха одной попытки восстановления
        mu           : интенсивность восстановления (1/E[T_rec])
        C_repair     : стоимость восстановления из глобального пула ресурсов
        weight       : коэффициент критичности (для взвешенной метрики, Этап 2)
        node_type    : "server" | "switch" | "host" (Этап 4)
        recovery_end_time : момент завершения ремонта (-1 = не в ремонте,
                            inf = поглощающее состояние — ресурсов нет)
    """
    rng = np.random.default_rng(seed)

    if node_mix is None:
        node_mix = DEFAULT_NODE_MIX

    G = nx.Graph()
    G.graph["topology"] = topology_type
    G.graph["num_nodes"] = num_nodes

    # --- Назначение атрибутов узлам ---
    for i in range(num_nodes):
        if heterogeneous:
            # Выбираем тип узла по заданным долям
            types = list(node_mix.keys())
            probs = [node_mix[t] for t in types]
            node_type = rng.choice(types, p=probs)
            prof = NODE_PROFILES[node_type]

            jitter = lambda base, spread: float(
                np.clip(base + rng.uniform(-spread, spread), 0.01, 0.99)
            )

            G.add_node(
                i,
                state=1,
                node_type=node_type,
                P_attack=jitter(prof["P_attack"], 0.05),
                P_recovery=jitter(prof["P_recovery"], 0.05),
                mu=float(np.clip(prof["mu"] + rng.uniform(-0.02, 0.02), 0.01, 1.0)),
                C_repair=prof["C_repair"],
                weight=prof["weight"],
                recovery_end_time=-1,
            )
        else:
            # Гомогенный режим: все узлы одного класса с лёгким разбросом
            G.add_node(
                i,
                state=1,
                node_type="host",
                P_attack=float(
                    np.clip(base_P_attack + rng.uniform(-0.05, 0.05), 0.01, 0.99)
                ),
                P_recovery=float(
                    np.clip(base_P_recovery + rng.uniform(-0.05, 0.05), 0.01, 0.99)
                ),
                mu=float(
                    np.clip(base_mu + rng.uniform(-0.01, 0.01), 0.01, 1.0)
                ),
                C_repair=base_C_repair,
                weight=base_weight,
                recovery_end_time=-1,
            )

    # --- Построение рёбер ---
    if topology_type == "star":
        hub = 0
        for i in range(1, num_nodes):
            G.add_edge(hub, i)

    elif topology_type == "full_mesh":
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                G.add_edge(i, j)

    elif topology_type == "ring":
        for i in range(num_nodes):
            G.add_edge(i, (i + 1) % num_nodes)

    elif topology_type == "bus":
        for i in range(num_nodes - 1):
            G.add_edge(i, i + 1)

    else:
        raise ValueError(
            f"Неизвестная топология: '{topology_type}'. "
            f"Допустимые: star, full_mesh, ring, bus."
        )

    return G
