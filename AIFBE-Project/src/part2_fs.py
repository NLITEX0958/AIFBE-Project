import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold, cross_val_score

from src.models import build_model_pipeline, evaluate_cv_and_test
from src.metaheuristics import run_mealpy_optimizer


def run_part2_feature_selection(
    target_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    algorithms: list,
    eval_model_name: str,
    alpha: float,
    beta: float,
    epochs: int,
    pop_size: int,
    cv_folds: int,
    random_state: int,
    checkpoint_dir: Path,
) -> dict:
    ckpt_file = checkpoint_dir / f"part2_fs_{target_name}.json"
    results = json.loads(ckpt_file.read_text(encoding="utf-8")) if ckpt_file.exists() else {"algorithms": {}, "model_comparison": {}}

    feature_names = list(X_train.columns)
    n_total = len(feature_names)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    
    fast_params = {"n_estimators": 60, "max_depth": 12} if eval_model_name == "RF" else {}
    subset_cache = {}

    def evaluate_mask(mask_tuple: tuple) -> float:
        if mask_tuple in subset_cache:
            return subset_cache[mask_tuple]

        selected_cols = [feature_names[i] for i, bit in enumerate(mask_tuple) if bit == 1]
        if not selected_cols:
            return 10.0  

        X_sub = X_train[selected_cols]
        pipe = build_model_pipeline(eval_model_name, X_sub, params=fast_params, random_state=random_state)
        r2_scores = cross_val_score(pipe, X_sub, y_train, cv=kf, scoring="r2", n_jobs=1)
        r2_mean = float(np.mean(r2_scores))

        fitness = alpha * (1.0 - r2_mean) + beta * (len(selected_cols) / n_total)
        subset_cache[mask_tuple] = float(fitness)
        return float(fitness)

    lb = [0.0] * n_total
    ub = [1.0] * n_total

    for algo in algorithms:
        if algo in results["algorithms"]:
            print(f"  [SKIP] Part 2 FS | {target_name} | {algo} (checkpoint mevcut)")
            continue

        t0 = time.time()
        print(f"  [RUN ] Part 2 FS | {target_name} | {algo} (eval_model={eval_model_name}, epoch={epochs})")

        def obj_func(solution):
            bits = tuple(1 if v >= 0.5 else 0 for v in solution)
            if sum(bits) == 0:
                best_idx = int(np.argmax(solution))
                bits = tuple(1 if i == best_idx else 0 for i in range(n_total))
            return evaluate_mask(bits)

        best_pos, best_fit, history = run_mealpy_optimizer(
            algo_name=algo,
            obj_func=obj_func,
            lb=lb,
            ub=ub,
            minmax="min",
            epoch=epochs,
            pop_size=pop_size,
            seed=random_state,
        )

        best_bits = [1 if v >= 0.5 else 0 for v in best_pos]
        if sum(best_bits) == 0:
            best_bits[int(np.argmax(best_pos))] = 1

        selected_features = [feature_names[i] for i, b in enumerate(best_bits) if b == 1]
        eval_res = evaluate_cv_and_test(
            eval_model_name,
            X_train[selected_features],
            y_train,
            X_test[selected_features],
            y_test,
            params=fast_params,
            cv_folds=cv_folds,
            random_state=random_state,
        )

        results["algorithms"][algo] = {
            "eval_model": eval_model_name,
            "best_fitness": float(best_fit),
            "selected_features": selected_features,
            "n_selected": len(selected_features),
            "n_total": n_total,
            "cv_metrics": eval_res["cv_metrics"],
            "test_metrics": eval_res["test_metrics"],
            "convergence": history,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        ckpt_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"    -> {algo} Bitti ({results['algorithms'][algo]['elapsed_sec']}s) | "
            f"Fitness: {best_fit:.4f} | Seçilen ({len(selected_features)}/{n_total}): {selected_features}"
        )

    
    best_fs_algo = min(results["algorithms"], key=lambda a: results["algorithms"][a]["best_fitness"])
    best_subset = results["algorithms"][best_fs_algo]["selected_features"]
    results["best_fs_algo"] = best_fs_algo
    results["best_subset"] = best_subset

    for m_name in ["LR", "M5P", "RF"]:
        all_res = evaluate_cv_and_test(
            m_name, X_train, y_train, X_test, y_test,
            cv_folds=cv_folds, random_state=random_state
        )
        sel_res = evaluate_cv_and_test(
            m_name, X_train[best_subset], y_train, X_test[best_subset], y_test,
            cv_folds=cv_folds, random_state=random_state
        )
        results["model_comparison"][m_name] = {
            "all_features_cv": all_res["cv_metrics"],
            "all_features_test": all_res["test_metrics"],
            "selected_features_cv": sel_res["cv_metrics"],
            "selected_features_test": sel_res["test_metrics"],
        }

    ckpt_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results