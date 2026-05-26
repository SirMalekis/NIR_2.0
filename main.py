"""
main.py — Интерактивное меню управления симуляцией.

Запуск:
    python main.py            # интерактивное меню
    python main.py --quick    # быстрый запуск с последними сохранёнными настройками
"""

import os
import sys
import json
import argparse
import textwrap
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Файл для сохранения последних использованных настроек
# ─────────────────────────────────────────────────────────────────────────────
SETTINGS_FILE = os.path.join(os.path.dirname(__file__), ".last_settings.json")


# ═════════════════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ВВОДА
# ═════════════════════════════════════════════════════════════════════════════

def _hr(char="─", width=65):
    print(char * width)

def _header(title: str):
    _hr("═")
    pad = (65 - len(title) - 2) // 2
    print("║" + " " * pad + title + " " * (65 - pad - len(title) - 2) + "║")
    _hr("═")

def _section(title: str):
    print(f"\n  ┌─ {title}")

def _hint(text: str):
    """Серая подсказка с переносом строк."""
    for line in textwrap.wrap(text, width=61):
        print(f"  │  \033[90m{line}\033[0m")

def _ok(val):
    return f"\033[92m{val}\033[0m"   # зелёный

def _warn(val):
    return f"\033[93m{val}\033[0m"   # жёлтый

def _err(val):
    return f"\033[91m{val}\033[0m"   # красный

def _bold(val):
    return f"\033[1m{val}\033[0m"


def ask_int(prompt: str, lo: int, hi: int, default: int) -> int:
    """
    Запрашивает целое число в диапазоне [lo, hi].
    Подсказка содержит тип, диапазон и значение по умолчанию.
    """
    hint = f"int  [{lo} … {hi}]  по умолчанию: {default}"
    while True:
        print(f"  │  {_bold(prompt)}")
        _hint(hint)
        raw = input(f"  │  > ").strip()
        if raw == "":
            print(f"  │  {_ok(f'Принято: {default}')}")
            return default
        try:
            val = int(raw)
            if lo <= val <= hi:
                print(f"  │  {_ok(f'Принято: {val}')}")
                return val
            else:
                print(f"  │  {_err(f'Ошибка: число должно быть от {lo} до {hi}.')}")
        except ValueError:
            print(f"  │  {_err('Ошибка: введите целое число.')}")


def ask_float(prompt: str, lo: float, hi: float, default: float,
              decimals: int = 2) -> float:
    """
    Запрашивает вещественное число в диапазоне [lo, hi].
    """
    hint = f"float  [{lo} … {hi}]  по умолчанию: {default}"
    while True:
        print(f"  │  {_bold(prompt)}")
        _hint(hint)
        raw = input(f"  │  > ").strip()
        if raw == "":
            print(f"  │  {_ok(f'Принято: {default}')}")
            return default
        try:
            val = float(raw)
            if lo <= val <= hi:
                print(f"  │  {_ok(f'Принято: {round(val, decimals)}')}")
                return round(val, decimals)
            else:
                print(f"  │  {_err(f'Ошибка: значение должно быть от {lo} до {hi}.')}")
        except ValueError:
            print(f"  │  {_err('Ошибка: введите число (например, 0.2 или 0,2).')}")


def ask_choice(prompt: str, options: list, default: str,
               descriptions: dict | None = None) -> str:
    """
    Предлагает выбор из фиксированного списка вариантов.
    descriptions: {option: краткое описание} — выводится рядом с вариантом.
    """
    print(f"  │  {_bold(prompt)}")
    _hint(f"Варианты: {' | '.join(options)}  по умолчанию: {default}")
    if descriptions:
        for opt in options:
            marker = " ←" if opt == default else ""
            desc = descriptions.get(opt, "")
            print(f"  │    \033[96m{opt:15s}\033[0m {desc}{marker}")
    while True:
        raw = input(f"  │  > ").strip().lower()
        if raw == "":
            print(f"  │  {_ok(f'Принято: {default}')}")
            return default
        if raw in options:
            print(f"  │  {_ok(f'Принято: {raw}')}")
            return raw
        print(f"  │  {_err(f'Ошибка: выберите одно из: {options}')}")


def ask_multichoice(prompt: str, options: list, default: list,
                    descriptions: dict | None = None) -> list:
    """
    Выбор нескольких значений через запятую.
    Возвращает список строк.
    """
    default_str = ",".join(default)
    print(f"  │  {_bold(prompt)}")
    _hint(
        f"Введите через запятую (например: star,ring). "
        f"Варианты: {', '.join(options)}. "
        f"По умолчанию: {default_str}"
    )
    if descriptions:
        for opt in options:
            desc = descriptions.get(opt, "")
            print(f"  │    \033[96m{opt:15s}\033[0m {desc}")
    while True:
        raw = input(f"  │  > ").strip().lower()
        if raw == "":
            print(f"  │  {_ok(f'Принято: {default_str}')}")
            return default
        chosen = [x.strip() for x in raw.split(",") if x.strip()]
        invalid = [x for x in chosen if x not in options]
        if invalid:
            print(f"  │  {_err(f'Неизвестные варианты: {invalid}. Допустимые: {options}')}")
        elif not chosen:
            print(f"  │  {_err('Выберите хотя бы один вариант.')}")
        else:
            print(f"  │  {_ok(f'Принято: {chosen}')}")
            return chosen


def ask_bool(prompt: str, default: bool) -> bool:
    """Да/нет вопрос."""
    default_str = "да" if default else "нет"
    hint = f"bool  [да / нет]  по умолчанию: {default_str}"
    print(f"  │  {_bold(prompt)}")
    _hint(hint)
    while True:
        raw = input(f"  │  > ").strip().lower()
        if raw == "":
            print(f"  │  {_ok(f'Принято: {default_str}')}")
            return default
        if raw in ("да", "yes", "y", "1", "true"):
            print(f"  │  {_ok('Принято: да')}")
            return True
        if raw in ("нет", "no", "n", "0", "false"):
            print(f"  │  {_ok('Принято: нет')}")
            return False
        print(f"  │  {_err('Введите: да / нет')}")


def ask_floatlist(prompt: str, lo: float, hi: float,
                  n_points: int, default_lo: float, default_hi: float) -> np.ndarray:
    """
    Запрашивает диапазон sweep: минимум, максимум и количество точек.
    Возвращает np.linspace(min, max, n).
    """
    print(f"  │  {_bold(prompt)}")
    _hint(
        f"Задайте диапазон sweep через: MIN MAX [ТОЧЕК]. "
        f"Пример: {default_lo} {default_hi} {n_points}. "
        f"Допустимый диапазон значений: [{lo} … {hi}]."
    )
    while True:
        raw = input(f"  │  > ").strip()
        if raw == "":
            result = np.linspace(default_lo, default_hi, n_points)
            print(f"  │  {_ok(f'Принято: linspace({default_lo}, {default_hi}, {n_points})')}")
            return result
        parts = raw.split()
        try:
            v_min = float(parts[0])
            v_max = float(parts[1])
            n = int(parts[2]) if len(parts) >= 3 else n_points
            if not (lo <= v_min < v_max <= hi):
                print(f"  │  {_err(f'Ошибка: MIN < MAX и оба в [{lo}, {hi}].')}")
                continue
            if not (2 <= n <= 50):
                print(f"  │  {_err('Количество точек: от 2 до 50.')}")
                continue
            result = np.linspace(v_min, v_max, n)
            print(f"  │  {_ok(f'Принято: linspace({v_min}, {v_max}, {n})')}")
            return result
        except (ValueError, IndexError):
            print(f"  │  {_err('Введите: MIN MAX  или  MIN MAX ТОЧЕК')}")


# ═════════════════════════════════════════════════════════════════════════════
# ОПИСАНИЯ СЦЕНАРИЕВ И ПАРАМЕТРОВ
# ═════════════════════════════════════════════════════════════════════════════

SCENARIO_DESCRIPTIONS = {
    "topology":   "Сравнение 4 топологий по всем метрикам (Этап 1)",
    "sweep":      "Однофакторный параметрический анализ — 4 графика (Этап 1)",
    "strategy":   "FIFO vs Triage Gatekeeper при разных уровнях ресурсов (Этап 2/3)",
    "attack":     "Сравнение векторов атак: targeted / random / cascading (Этап 3)",
    "timeseries": "Временные ряды одной симуляции — все топологии (отладка)",
    "all":        "Все сценарии последовательно",
}

TOPOLOGY_DESCRIPTIONS = {
    "star":      "Звезда: 1 хаб + N-1 листьев",
    "ring":      "Кольцо: каждый узел связан с двумя соседями",
    "bus":       "Шина: линейная цепочка",
    "full_mesh": "Полный граф: все узлы связаны со всеми",
}

ATTACK_DESCRIPTIONS = {
    "targeted":  "Атака на хаб (узел с макс. степенью в текущем графе)",
    "random":    "Случайный выбор цели (равновероятно)",
    "cascading": "Эпидемическая: атакует соседей уже отказавших узлов",
}

GATEKEEPER_DESCRIPTIONS = {
    "fifo":   "FIFO — базовый: восстановление в порядке очереди",
    "triage": "Triage — умный: сначала критичные узлы (server > switch > host)",
}


# ═════════════════════════════════════════════════════════════════════════════
# БЛОКИ НАСТРОЙКИ ПАРАМЕТРОВ
# ═════════════════════════════════════════════════════════════════════════════

def configure_common(saved: dict) -> dict:
    """
    Базовые параметры, общие для всех сценариев:
    количество узлов, симуляций, горизонт T, папка вывода.
    """
    _section("Базовые параметры симуляции")
    cfg = {}
    cfg["num_nodes"] = ask_int(
        "Количество узлов в сети (N)",
        lo=5, hi=200, default=saved.get("num_nodes", 30)
    )
    cfg["n_sims"] = ask_int(
        "Количество реализаций Монте-Карло (n_sims)",
        lo=5, hi=200, default=saved.get("n_sims", 30)
    )
    cfg["T"] = ask_float(
        "Горизонт моделирования T (условное время)",
        lo=10.0, hi=1000.0, default=saved.get("T", 150.0)
    )
    cfg["out_dir"] = input(
        f"  │  {_bold('Папка для графиков')} (по умолчанию: results)\n  │  > "
    ).strip() or saved.get("out_dir", "results")
    _val = cfg["out_dir"]; print(f"  │  {_ok(f'Принято: {_val}')}")
    return cfg


def configure_network(saved: dict) -> dict:
    """
    Параметры сети: топология, вероятности, гетерогенность.
    """
    _section("Параметры сети")
    cfg = {}
    cfg["heterogeneous"] = ask_bool(
        "Гетерогенные узлы? (server 15% / switch 20% / host 65%)",
        default=saved.get("heterogeneous", False)
    )
    if not cfg["heterogeneous"]:
        cfg["base_P_attack"] = ask_float(
            "Базовая вероятность успешной атаки (base_P_attack)",
            lo=0.01, hi=0.99, default=saved.get("base_P_attack", 0.60)
        )
        cfg["base_P_recovery"] = ask_float(
            "Базовая вероятность успеха восстановления (base_P_recovery)",
            lo=0.01, hi=0.99, default=saved.get("base_P_recovery", 0.80)
        )
        cfg["base_mu"] = ask_float(
            "Базовая интенсивность восстановления μ (base_mu)",
            lo=0.01, hi=1.0, default=saved.get("base_mu", 0.20), decimals=3
        )
    else:
        # При гетерогенном режиме профили берутся из topology.py
        cfg["base_P_attack"]   = 0.60
        cfg["base_P_recovery"] = 0.80
        cfg["base_mu"]         = 0.20
        print(f"  │  \033[90m  Профили server/switch/host заданы в topology.py\033[0m")
    return cfg


def configure_attack(saved: dict) -> dict:
    """Параметры атак."""
    _section("Параметры атак")
    cfg = {}
    cfg["attack_lambda"] = ask_float(
        "Интенсивность потока атак λ (attack_lambda)",
        lo=0.001, hi=5.0, default=saved.get("attack_lambda", 0.20), decimals=3
    )
    cfg["attack_strategy"] = ask_choice(
        "Стратегия атаки (attack_strategy)",
        options=["targeted", "random", "cascading"],
        default=saved.get("attack_strategy", "targeted"),
        descriptions=ATTACK_DESCRIPTIONS
    )
    return cfg


def configure_resources(saved: dict) -> dict:
    """Параметры ресурсов и Gatekeeper."""
    _section("Параметры ресурсов и восстановления")
    cfg = {}
    cfg["global_resources"] = ask_float(
        "Глобальный пул ресурсов восстановления R_total",
        lo=0.0, hi=10000.0, default=saved.get("global_resources", 50.0), decimals=1
    )
    cfg["gatekeeper"] = ask_choice(
        "Алгоритм распределения ресурсов (gatekeeper)",
        options=["fifo", "triage"],
        default=saved.get("gatekeeper", "fifo"),
        descriptions=GATEKEEPER_DESCRIPTIONS
    )
    return cfg


def configure_topologies(saved: dict) -> list:
    """Выбор топологий для эксперимента."""
    _section("Топологии для сравнения")
    return ask_multichoice(
        "Выберите топологии",
        options=["star", "ring", "bus", "full_mesh"],
        default=saved.get("topologies", ["star", "full_mesh", "ring", "bus"]),
        descriptions=TOPOLOGY_DESCRIPTIONS
    )


# ═════════════════════════════════════════════════════════════════════════════
# НАСТРОЙКА КАЖДОГО СЦЕНАРИЯ
# ═════════════════════════════════════════════════════════════════════════════

def setup_topology(saved: dict) -> dict:
    """Сценарий 1: сравнение топологий."""
    print("\n  Нужно задать параметры для сравнения топологий.")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg.update(configure_network(saved))
    cfg.update(configure_attack(saved))
    cfg.update(configure_resources(saved))
    cfg["topologies"] = configure_topologies(saved)
    return cfg


def setup_sweep(saved: dict) -> dict:
    """Сценарий 2: параметрический sweep."""
    print("\n  Задайте фиксированные параметры и диапазоны sweep.")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg.update(configure_network(saved))
    cfg["topologies"] = configure_topologies(saved)

    _section("Фиксированные значения (базовые точки sweep)")
    cfg["attack_lambda"]   = ask_float(
        "Базовое λ (фикс. при sweep других параметров)",
        lo=0.001, hi=5.0, default=saved.get("attack_lambda", 0.20), decimals=3
    )
    cfg["global_resources"] = ask_float(
        "Базовый R_total",
        lo=0.0, hi=10000.0, default=saved.get("global_resources", 50.0), decimals=1
    )
    cfg["attack_strategy"] = ask_choice(
        "Стратегия атаки",
        options=["targeted", "random", "cascading"],
        default=saved.get("attack_strategy", "targeted"),
        descriptions=ATTACK_DESCRIPTIONS
    )
    cfg["gatekeeper"] = ask_choice(
        "Gatekeeper",
        options=["fifo", "triage"],
        default=saved.get("gatekeeper", "fifo"),
        descriptions=GATEKEEPER_DESCRIPTIONS
    )

    _section("Диапазоны sweep (задайте MIN MAX [ТОЧЕК] для каждого параметра)")
    sw = saved.get("sweep_ranges", {})
    cfg["sweep_ranges"] = {
        "lambda": ask_floatlist(
            "Диапазон λ (интенсивность атак)",
            lo=0.001, hi=5.0, n_points=10,
            default_lo=sw.get("lambda_lo", 0.05),
            default_hi=sw.get("lambda_hi", 0.60)
        ),
        "resources": ask_floatlist(
            "Диапазон R_total (глобальные ресурсы)",
            lo=0.0, hi=10000.0, n_points=10,
            default_lo=sw.get("resources_lo", 0.0),
            default_hi=sw.get("resources_hi", 400.0)
        ),
        "mu": ask_floatlist(
            "Диапазон μ (скорость восстановления)",
            lo=0.01, hi=1.0, n_points=10,
            default_lo=sw.get("mu_lo", 0.01),
            default_hi=sw.get("mu_hi", 0.50)
        ),
        "P_attack": ask_floatlist(
            "Диапазон P_attack (уязвимость узлов)",
            lo=0.01, hi=0.99, n_points=10,
            default_lo=sw.get("P_attack_lo", 0.10),
            default_hi=sw.get("P_attack_hi", 0.95)
        ),
    }
    return cfg


def setup_strategy(saved: dict) -> dict:
    """Сценарий 3: FIFO vs Triage."""
    print("\n  Сравнение Gatekeeper-стратегий требует гетерогенных узлов.")
    print("  \033[93m  Режим --hetero будет включён автоматически.\033[0m")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg["heterogeneous"]   = True
    cfg["base_P_attack"]   = 0.60
    cfg["base_P_recovery"] = 0.80
    cfg["base_mu"]         = 0.20
    cfg.update(configure_attack(saved))
    cfg["topologies"] = configure_topologies(saved)

    _section("Уровни ресурсов для сравнения (resource_levels)")
    print(f"  │  {_bold('Задайте уровни R_total через пробел')}")
    _hint(
        "Пример: 10 25 50 100 200 400. "
        "Тип: список int или float. "
        "Диапазон: [0 … 10000]. "
        "Минимум 2 значения, максимум 20."
    )
    default_levels = saved.get("resource_levels", [10, 25, 50, 100, 200, 400])
    print(f"  │  \033[90m  по умолчанию: {default_levels}\033[0m")
    while True:
        raw = input("  │  > ").strip()
        if raw == "":
            cfg["resource_levels"] = default_levels
            print(f"  │  {_ok(f'Принято: {default_levels}')}")
            break
        try:
            levels = [float(x) for x in raw.split()]
            if len(levels) < 2:
                print(f"  │  {_err('Нужно минимум 2 значения.')}")
                continue
            if len(levels) > 20:
                print(f"  │  {_err('Максимум 20 значений.')}")
                continue
            if any(v < 0 or v > 10000 for v in levels):
                print(f"  │  {_err('Все значения должны быть от 0 до 10000.')}")
                continue
            cfg["resource_levels"] = sorted(levels)
            _vv = cfg["resource_levels"]
            print(f"  │  {_ok(f'Принято: {_vv}')}")
            break
        except ValueError:
            print(f"  │  {_err('Введите числа через пробел.')}")
    return cfg


def setup_attack(saved: dict) -> dict:
    """Сценарий 4: векторы атак."""
    print("\n  Сравнение трёх стратегий атаки на каждой топологии.")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg.update(configure_network(saved))
    cfg["topologies"] = configure_topologies(saved)
    cfg["global_resources"] = ask_float(
        "Глобальный пул ресурсов R_total",
        lo=0.0, hi=10000.0, default=saved.get("global_resources", 50.0), decimals=1
    )
    cfg["attack_lambda"] = ask_float(
        "Интенсивность атак λ",
        lo=0.001, hi=5.0, default=saved.get("attack_lambda", 0.20), decimals=3
    )
    cfg["gatekeeper"] = ask_choice(
        "Gatekeeper",
        options=["fifo", "triage"],
        default=saved.get("gatekeeper", "fifo"),
        descriptions=GATEKEEPER_DESCRIPTIONS
    )
    cfg["attack_strategies"] = ask_multichoice(
        "Стратегии атаки для сравнения",
        options=["targeted", "random", "cascading"],
        default=saved.get("attack_strategies", ["targeted", "random", "cascading"]),
        descriptions=ATTACK_DESCRIPTIONS
    )
    return cfg


def setup_timeseries(saved: dict) -> dict:
    """Сценарий 5: временные ряды."""
    print("\n  Одна симуляция на каждую топологию, вывод временных рядов.")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg.update(configure_network(saved))
    cfg.update(configure_attack(saved))
    cfg.update(configure_resources(saved))
    cfg["topologies"] = configure_topologies(saved)
    cfg["sample_points"] = ask_int(
        "Точек дискретизации временно́й оси (sample_points)",
        lo=50, hi=1000, default=saved.get("sample_points", 300)
    )
    return cfg


def setup_all(saved: dict) -> dict:
    """Сценарий all: общие параметры для всех сценариев."""
    print("\n  Параметры будут применены ко всем сценариям.")
    cfg = {}
    cfg.update(configure_common(saved))
    cfg.update(configure_network(saved))
    cfg.update(configure_attack(saved))
    cfg.update(configure_resources(saved))
    cfg["topologies"] = configure_topologies(saved)
    cfg["resource_levels"] = saved.get("resource_levels", [10, 25, 50, 100, 200, 400])
    cfg["attack_strategies"] = ["targeted", "random", "cascading"]
    # sweep: диапазоны по умолчанию
    cfg["sweep_ranges"] = {
        "lambda":    np.linspace(0.05, 0.60, 10),
        "resources": np.linspace(0, 400, 10),
        "mu":        np.linspace(0.01, 0.50, 10),
        "P_attack":  np.linspace(0.10, 0.95, 10),
    }
    cfg["sample_points"] = 300
    return cfg


# ═════════════════════════════════════════════════════════════════════════════
# СОХРАНЕНИЕ / ЗАГРУЗКА НАСТРОЕК
# ═════════════════════════════════════════════════════════════════════════════

def _cfg_to_json(cfg: dict) -> dict:
    """Конвертирует numpy-массивы в списки для JSON-сериализации."""
    out = {}
    for k, v in cfg.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, dict):
            out[k] = _cfg_to_json(v)
        else:
            out[k] = v
    return out


def save_settings(scenario: str, cfg: dict):
    data = {"scenario": scenario}
    data.update(_cfg_to_json(cfg))
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass  # не критично


def load_settings() -> dict:
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ═════════════════════════════════════════════════════════════════════════════
# СВОДКА ПЕРЕД ЗАПУСКОМ
# ═════════════════════════════════════════════════════════════════════════════

def print_summary(scenario: str, cfg: dict):
    _hr()
    print(f"  Сценарий : {_bold(scenario.upper())}")
    print(f"  Топологий: {cfg.get('topologies', '-')}")
    print(f"  Узлов N  : {cfg.get('num_nodes', '-')}")
    print(f"  Симул. M : {cfg.get('n_sims', '-')}")
    print(f"  T        : {cfg.get('T', '-')}")
    print(f"  λ        : {cfg.get('attack_lambda', '-')}")
    print(f"  R_total  : {cfg.get('global_resources', '-')}")
    print(f"  Стратегия: {cfg.get('attack_strategy', cfg.get('attack_strategies', '-'))}")
    print(f"  Gatekeeper: {cfg.get('gatekeeper', '-')}")
    print(f"  Гетерог. : {'да' if cfg.get('heterogeneous') else 'нет'}")
    print(f"  Папка    : {cfg.get('out_dir', '.')}")
    _hr()
    confirm = input("  Запустить? [Enter = да / n = отмена] > ").strip().lower()
    if confirm in ("n", "no", "нет"):
        print("  Отменено.")
        sys.exit(0)


# ═════════════════════════════════════════════════════════════════════════════
# ЗАПУСК СЦЕНАРИЕВ
# ═════════════════════════════════════════════════════════════════════════════

def _make_topo_kwargs(cfg: dict) -> dict:
    return {
        "base_P_attack":   cfg.get("base_P_attack", 0.60),
        "base_P_recovery": cfg.get("base_P_recovery", 0.80),
        "base_mu":         cfg.get("base_mu", 0.20),
        "heterogeneous":   cfg.get("heterogeneous", False),
    }


def run_topology(cfg: dict):
    from experiments import run_topology_comparison
    from visualization import plot_topology_comparison

    os.makedirs(cfg["out_dir"], exist_ok=True)
    topo_kwargs = _make_topo_kwargs(cfg)
    out = run_topology_comparison(
        topologies=cfg["topologies"],
        num_nodes=cfg["num_nodes"],
        topo_kwargs=topo_kwargs,
        T=cfg["T"],
        attack_lambda=cfg["attack_lambda"],
        global_resources=cfg["global_resources"],
        attack_strategy=cfg["attack_strategy"],
        gatekeeper=cfg["gatekeeper"],
        n_sims=cfg["n_sims"],
    )
    _print_topology_report(out["results"])
    _print_significance_matrix(out["significance"])
    plot_topology_comparison(
        out["results"],
        title=(f"Сравнение топологий | λ={cfg['attack_lambda']} "
               f"R={cfg['global_resources']} "
               f"{'(гетерог.)' if cfg.get('heterogeneous') else ''}"),
        save_path=os.path.join(cfg["out_dir"], "topology_comparison.png"),
    )


def run_sweep(cfg: dict):
    from experiments import run_parameter_sweep
    from visualization import plot_parameter_sweep

    os.makedirs(cfg["out_dir"], exist_ok=True)
    topo_kwargs_base = _make_topo_kwargs(cfg)
    defaults = {
        "lambda":        cfg["attack_lambda"],
        "resources":     cfg["global_resources"],
        "mu":            cfg.get("base_mu", 0.20),
        "P_attack":      cfg.get("base_P_attack", 0.60),
        "P_recovery":    cfg.get("base_P_recovery", 0.80),
        "heterogeneous": cfg.get("heterogeneous", False),
    }
    sweep_data = {}
    for param, x_vals in cfg["sweep_ranges"].items():
        if isinstance(x_vals, list):
            x_vals = np.array(x_vals)
        sweep_data[param] = {}
        for topo in cfg["topologies"]:
            print(f"   sweep: {param} / {topo.upper()}")
            lcc_m, lcc_ci, eff_m, eff_ci = run_parameter_sweep(
                param_name=param,
                param_values=x_vals,
                fixed_params=defaults,
                topology=topo,
                num_nodes=cfg["num_nodes"],
                attack_strategy=cfg.get("attack_strategy", "targeted"),
                gatekeeper=cfg.get("gatekeeper", "fifo"),
                n_sims=cfg["n_sims"],
                T=cfg["T"],
            )
            sweep_data[param][topo] = (lcc_m, lcc_ci, eff_m, eff_ci)
    plot_parameter_sweep(
        sweep_data=sweep_data,
        x_ranges={k: (np.array(v) if isinstance(v, list) else v)
                  for k, v in cfg["sweep_ranges"].items()},
        save_path=os.path.join(cfg["out_dir"], "parameter_sweep.png"),
    )


def run_strategy(cfg: dict):
    from experiments import run_strategy_comparison
    from visualization import plot_strategy_comparison

    os.makedirs(cfg["out_dir"], exist_ok=True)
    topo_kwargs = _make_topo_kwargs(cfg)
    results = run_strategy_comparison(
        topologies=cfg["topologies"],
        num_nodes=cfg["num_nodes"],
        topo_kwargs=topo_kwargs,
        T=cfg["T"],
        attack_lambda=cfg["attack_lambda"],
        resource_levels=cfg["resource_levels"],
        attack_strategy=cfg.get("attack_strategy", "targeted"),
        n_sims=cfg["n_sims"],
    )
    _print_strategy_report(results, cfg["resource_levels"])
    for metric in ("lcc_mean", "weighted_surv_mean"):
        plot_strategy_comparison(
            results=results,
            resource_levels=cfg["resource_levels"],
            metric=metric,
            save_path=os.path.join(
                cfg["out_dir"],
                f"strategy_{metric.replace('_mean','')}.png"
            ),
        )


def run_attack(cfg: dict):
    from experiments import run_topology_comparison
    from visualization import plot_attack_vector_analysis

    os.makedirs(cfg["out_dir"], exist_ok=True)
    topo_kwargs = _make_topo_kwargs(cfg)
    results_by_strategy = {}
    for atk in cfg["attack_strategies"]:
        print(f"\n  Стратегия: {atk.upper()}")
        out = run_topology_comparison(
            topologies=cfg["topologies"],
            num_nodes=cfg["num_nodes"],
            topo_kwargs=topo_kwargs,
            T=cfg["T"],
            attack_lambda=cfg["attack_lambda"],
            global_resources=cfg["global_resources"],
            attack_strategy=atk,
            gatekeeper=cfg.get("gatekeeper", "fifo"),
            n_sims=cfg["n_sims"],
        )
        results_by_strategy[atk] = out["results"]
    _print_attack_report(results_by_strategy)
    plot_attack_vector_analysis(
        results_by_strategy=results_by_strategy,
        metric="lcc_mean",
        save_path=os.path.join(cfg["out_dir"], "attack_vector_analysis.png"),
    )


def run_timeseries(cfg: dict):
    from topology import create_network_topology
    from engine import run_detailed_simulation
    from visualization import plot_time_series

    os.makedirs(cfg["out_dir"], exist_ok=True)
    topo_kwargs = _make_topo_kwargs(cfg)
    for topo in cfg["topologies"]:
        G = create_network_topology(topo, cfg["num_nodes"], **topo_kwargs, seed=42)
        res = run_detailed_simulation(
            G, cfg["T"], cfg["attack_lambda"], cfg["global_resources"],
            attack_strategy=cfg["attack_strategy"],
            gatekeeper=cfg["gatekeeper"],
            sample_points=cfg.get("sample_points", 300),
            rng_seed=42,
        )
        plot_time_series(
            sim_result=res,
            title=(f"Временные ряды — {topo.upper()} | "
                   f"λ={cfg['attack_lambda']} R={cfg['global_resources']}"),
            save_path=os.path.join(cfg["out_dir"], f"timeseries_{topo}.png"),
        )


def run_all(cfg: dict):
    print("\n  ▶ Запуск: TOPOLOGY")
    run_topology(cfg)
    print("\n  ▶ Запуск: SWEEP")
    run_sweep(cfg)
    print("\n  ▶ Запуск: STRATEGY")
    cfg_s = dict(cfg)
    cfg_s["heterogeneous"] = True
    run_strategy(cfg_s)
    print("\n  ▶ Запуск: ATTACK VECTORS")
    run_attack(cfg)
    print("\n  ▶ Запуск: TIME SERIES")
    run_timeseries(cfg)


# ═════════════════════════════════════════════════════════════════════════════
# ФОРМАТИРОВАННЫЙ ВЫВОД РЕЗУЛЬТАТОВ
# ═════════════════════════════════════════════════════════════════════════════

def _print_topology_report(results: dict):
    header = f"{'Топология':12s} {'LCC mean':>10s} {'±95% CI':>9s} {'std':>7s} {'Eff/E₀':>8s} {'φ_w':>8s}"
    _hr()
    print(header)
    _hr()
    for topo, r in results.items():
        print(f"{topo.upper():12s} {r['lcc_mean']:>10.4f} ±{r['lcc_ci']:>7.4f} "
              f"{r['lcc_std']:>7.4f} {r['eff_mean']:>8.4f} {r['weighted_surv_mean']:>8.4f}")
    _hr()
    print("  * CI = t(0.025, n-1)·s/√n  — интервальная оценка средней (не σ)")


def _print_significance_matrix(sig: dict):
    print(f"\n  Матрица значимости (критерий Манна-Уитни + поправка Холма, α=0.05):")
    print(f"  {'Пара':24s} {'p_raw':>8s} {'p_holm':>8s} {'Итог':>5s}  Направление")
    _hr("-", 65)
    for (a, b), s in sig.items():
        marker = _ok("**") if s["significant"] else _warn("ns")
        print(f"  {a.upper()+' vs '+b.upper():24s} "
              f"{s['p_raw']:>10.4e} {s['p_holm']:>10.4e} {marker}  {s['direction']}")


def _print_strategy_report(results, resource_levels):
    for topo in results:
        print(f"\n  [{topo.upper()}]")
        print("  {:>6}  {:>9} {:>8}  {:>9} {:>8}  {:>7}  {:>10}  {}".format(
              "R", "FIFO", "±CI", "Triage", "±CI", "Δ", "p", "sig"))
        for r in resource_levels:
            f = results[topo]["fifo"][r]
            t = results[topo]["triage"][r]
            s = results[topo]["significance"][r]
            marker = "**" if s["significant"] else "ns"
            delta = t["lcc_mean"] - f["lcc_mean"]
            print("  {:>6.0f}  {:>9.4f} {:>8.4f}  {:>9.4f} {:>8.4f}  {:>+7.4f}  {:>10.4f}  {}".format(
                  r, f["lcc_mean"], f["lcc_ci"], t["lcc_mean"],
                        t["lcc_ci"], delta, s["p"], marker))


def _print_attack_report(results_by_strategy: dict):
    strategies = list(results_by_strategy.keys())
    topologies = list(next(iter(results_by_strategy.values())).keys())
    print(f"\n  {'Топология':12s}", end="")
    for s in strategies:
        print(f"  {s.upper():>12s}", end="")
    print()
    _hr("-", 65)
    for topo in topologies:
        print(f"  {topo.upper():12s}", end="")
        for s in strategies:
            v = results_by_strategy[s][topo]["lcc_mean"]
            print(f"  {v:>12.4f}", end="")
        print()


# ═════════════════════════════════════════════════════════════════════════════
# ГЛАВНОЕ МЕНЮ
# ═════════════════════════════════════════════════════════════════════════════

SCENARIO_SETUP = {
    "topology":   setup_topology,
    "sweep":      setup_sweep,
    "strategy":   setup_strategy,
    "attack":     setup_attack,
    "timeseries": setup_timeseries,
    "all":        setup_all,
}

SCENARIO_RUN = {
    "topology":   run_topology,
    "sweep":      run_sweep,
    "strategy":   run_strategy,
    "attack":     run_attack,
    "timeseries": run_timeseries,
    "all":        run_all,
}


def main_menu() -> tuple[str, dict]:
    saved = load_settings()

    _header("Модель устойчивости ИИ  v2.0")
    print()
    print("  Выберите сценарий эксперимента:")
    print()

    items = list(SCENARIO_DESCRIPTIONS.items())
    for i, (key, desc) in enumerate(items, 1):
        last_marker = ""
        if saved.get("scenario") == key:
            last_marker = f"  \033[90m← последний\033[0m"
        print(f"    {_bold(str(i))}.  {key:12s}  {desc}{last_marker}")

    print()
    _hint("Введите номер или название сценария. "
          "Нажмите Enter для повтора последнего.")
    print()

    keys = [k for k, _ in items]
    while True:
        raw = input("  > ").strip().lower()
        if raw == "" and saved.get("scenario"):
            scenario = saved["scenario"]
            print(f"  {_ok(f'Повтор последнего: {scenario}')}")
            break
        if raw in keys:
            scenario = raw
            break
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(keys):
                scenario = keys[idx]
                break
        except ValueError:
            pass
        print(f"  {_err('Введите номер (1–6) или название сценария.')}")

    print()
    _header(f"Настройка: {scenario.upper()}")
    print(f"  {SCENARIO_DESCRIPTIONS[scenario]}")
    print()
    _hint("На каждый вопрос нажмите Enter, чтобы принять значение по умолчанию.")
    print()

    cfg = SCENARIO_SETUP[scenario](saved)
    return scenario, cfg


def main():
    parser = argparse.ArgumentParser(
        description="Симуляция устойчивости ИИ v2.0"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Запустить с последними сохранёнными настройками без меню"
    )
    args = parser.parse_args()

    if args.quick:
        saved = load_settings()
        if not saved or "scenario" not in saved:
            print(_err("Нет сохранённых настроек. Запустите без --quick."))
            sys.exit(1)
        scenario = saved["scenario"]
        cfg = {k: v for k, v in saved.items() if k != "scenario"}
        # восстановить numpy-массивы из списков
        if "sweep_ranges" in cfg:
            for k, v in cfg["sweep_ranges"].items():
                if isinstance(v, list):
                    cfg["sweep_ranges"][k] = np.array(v)
        print(f"\n  {_ok(f'Быстрый запуск: {scenario.upper()}')}")
        print(f"  Топологии: {cfg.get('topologies')}")
        print(f"  Симуляций: {cfg.get('n_sims')}  |  N={cfg.get('num_nodes')}\n")
    else:
        scenario, cfg = main_menu()
        print()
        print_summary(scenario, cfg)

    save_settings(scenario, cfg)
    os.makedirs(cfg.get("out_dir", "results"), exist_ok=True)

    print(f"\n{'═'*65}")
    print(f"  ЗАПУСК: {scenario.upper()}")
    print(f"{'═'*65}\n")

    SCENARIO_RUN[scenario](cfg)

    print(f"\n{'═'*65}")
    print(f"  {_ok('✓ Готово.')} Графики сохранены в: {cfg.get('out_dir', 'results')}")
    print(f"{'═'*65}\n")


if __name__ == "__main__":
    main()
