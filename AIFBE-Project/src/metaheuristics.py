import importlib
import numpy as np
import mealpy


ALGO_SEARCH_MAP = {
    "GA": [
        ("mealpy.evolutionary_based.GA", "BaseGA"),
        ("mealpy", "GA.BaseGA"),
    ],
    "PSO": [
        ("mealpy.swarm_based.PSO", "OriginalPSO"),
        ("mealpy", "PSO.OriginalPSO"),
    ],
    "MVO": [
        ("mealpy.physics_based.MVO", "OriginalMVO"),
        ("mealpy.swarm_based.MVO", "OriginalMVO"),
        ("mealpy", "MVO.OriginalMVO"),
    ],
    "FPA": [
        ("mealpy.evolutionary_based.FPA", "OriginalFPA"),
        ("mealpy.bio_based.FPA", "OriginalFPA"),
        ("mealpy", "FPA.OriginalFPA"),
    ],
    "TSA": [
        ("mealpy.bio_based.TSA", "OriginalTSA"),
        ("mealpy.swarm_based.TSA", "OriginalTSA"),
        ("mealpy.bio_based.TunicateSwarmBased", "OriginalTSA"),
        ("mealpy", "TSA.OriginalTSA"),
    ],
}


def resolve_mealpy_class(algo_name: str):
    if algo_name not in ALGO_SEARCH_MAP:
        raise ValueError(f"Desteklenmeyen algoritma: {algo_name}")

    for mod_path, cls_path in ALGO_SEARCH_MAP[algo_name]:
        try:
            obj = importlib.import_module(mod_path)
            for attr in cls_path.split("."):
                obj = getattr(obj, attr)
            return obj
        except (ImportError, AttributeError):
            continue

    raise ImportError(
        f"{algo_name} algoritması kurulu mealpy ({getattr(mealpy, '__version__', 'unknown')}) içinde bulunamadı."
    )


def run_mealpy_optimizer(
    algo_name: str,
    obj_func,
    lb: list,
    ub: list,
    minmax: str = "max",
    epoch: int = 1000,
    pop_size: int = 15,
    seed: int = 42,
):
    """
    Mealpy 3.x ve 2.x ile tam uyumlu tek tip çalıştırıcı.
    Dönüş: (best_solution_array, best_fitness_float, convergence_list)
    """
    cls = resolve_mealpy_class(algo_name)
    optimizer = cls(epoch=epoch, pop_size=pop_size)

    # Mealpy 3.x kontrolü
    if hasattr(mealpy, "FloatVar"):
        problem = {
            "obj_func": obj_func,
            "bounds": mealpy.FloatVar(lb=lb, ub=ub),
            "minmax": minmax,
            "log_to": None,
        }
        try:
            g_best = optimizer.solve(problem, seed=seed)
        except TypeError:
            np.random.seed(seed)
            g_best = optimizer.solve(problem)

        best_pos = np.asarray(g_best.solution, dtype=float)
        best_fit = float(g_best.target.fitness)
        history = [float(x) for x in optimizer.history.list_global_best_fit]
    else:
        # Mealpy 2.x uyumluluğu
        np.random.seed(seed)
        problem = {
            "fit_func": obj_func,
            "lb": lb,
            "ub": ub,
            "minmax": minmax,
            "log_to": None,
        }
        best_pos, best_fit = optimizer.solve(problem)
        best_pos = np.asarray(best_pos, dtype=float)
        best_fit = float(best_fit)
        history = [float(x) for x in optimizer.history.list_global_best_fit]

    return best_pos, best_fit, history