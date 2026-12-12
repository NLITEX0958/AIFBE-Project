import json
import time
import numpy as np
import pandas as pd
import optuna
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from src.models import M5PRegressor, evaluate_cv_and_test
from src.preprocessing import build_preprocessor, CollinearityEliminator, LRAttributeSelector
from src.metaheuristics import run_mealpy_optimizer

optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_search_space(model_name: str):
    if model_name == "LR":
        lb = [0.0, 0.0, 0.0, 0.0]
        ub = [1.0, 1.0, 1.0, 1.0]

        def decode(vec):
            return {
                "ridge": round(float(np.clip(vec[0], 0.0, 1.0)), 2),
                "eliminate_collinear": bool(vec[1] >= 0.5),
                "attribute_selection": "M5" if vec[2] < 0.5 else "Greedy",
                "fit_intercept": bool(vec[3] >= 0.5),
            }

        return lb, ub, decode

    elif model_name == "M5P":
        lb = [2.0, 4.0, 8.0, 0.01, 0.0]
        ub = [15.0, 40.0, 60.0, 50.0, 0.05]

        def decode(vec):
            msl = int(round(np.clip(vec[1], 4, 40)))
            mss = max(2 * msl, int(round(np.clip(vec[2], 8, 60))))
            return {
                "max_depth": int(round(np.clip(vec[0], 2, 15))),
                "min_samples_leaf": msl,
                "min_samples_split": mss,
                "ridge_alpha": round(float(np.clip(vec[3], 0.01, 50.0)), 1),
                "ccp_alpha": round(float(np.clip(vec[4], 0.0, 0.05)), 3),
            }

        return lb, ub, decode

    elif model_name == "RF":
        lb = [50.0, 3.0, 2.0, 1.0, 0.3]
        ub = [250.0, 25.0, 20.0, 10.0, 1.0]

        def decode(vec):
            return {
                "n_estimators": int(round(np.clip(vec[0], 50, 250) / 25.0) * 25),
                "max_depth": int(round(np.clip(vec[1], 3, 25))),
                "min_samples_split": int(round(np.clip(vec[2], 2, 20))),
                "min_samples_leaf": int(round(np.clip(vec[3], 1, 10))),
                "max_features": round(float(np.clip(vec[4], 0.3, 1.0)), 1),
            }

        return lb, ub, decode

    raise ValueError(f"Unknown model: {model_name}")


def run_part1_hpo(
    target_name: str,
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    algorithms: list,
    epochs: int,
    pop_size: int,
    optuna_trials: int,
    cv_folds: int,
    random_state: int,
    checkpoint_dir: Path,
) -> dict:
    ckpt_file = checkpoint_dir / f"part1_{target_name}_{model_name}.json"
    results = json.loads(ckpt_file.read_text(encoding="utf-8")) if ckpt_file.exists() else {}

    lb, ub, decode_fn = get_search_space(model_name)
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    scale_num = model_name in ("LR", "M5P")
    precomputed_folds = []
    for tr_idx, val_idx in kf.split(X_train):
        X_tr_df = X_train.iloc[tr_idx]
        X_val_df = X_train.iloc[val_idx]
        y_tr = y_train.iloc[tr_idx].to_numpy(dtype=float)
        y_val = y_train.iloc[val_idx].to_numpy(dtype=float)
        prep = build_preprocessor(X_tr_df, scale_numeric=scale_num)
        X_tr_arr = prep.fit_transform(X_tr_df)
        X_val_arr = prep.transform(X_val_df)
        precomputed_folds.append((X_tr_arr, y_tr, X_val_arr, y_val))

    eval_cache = {}

    def score_params(params: dict) -> float:
        key = json.dumps(params, sort_keys=True)
        if key in eval_cache:
            return eval_cache[key]
        try:
            fold_scores = []
            for X_tr_arr, y_tr, X_val_arr, y_val in precomputed_folds:
                if model_name == "LR":
                    ce = CollinearityEliminator(enabled=params["eliminate_collinear"], threshold=0.95)
                    X_tr = ce.fit_transform(X_tr_arr)
                    X_val = ce.transform(X_val_arr)
                    sel = LRAttributeSelector(
                        method=params["attribute_selection"],
                        ridge_alpha=max(params["ridge"], 1e-4),
                    )
                    X_tr = sel.fit_transform(X_tr, y_tr)
                    X_val = sel.transform(X_val)
                    if params["ridge"] <= 1e-7:
                        reg = LinearRegression(fit_intercept=params["fit_intercept"])
                    else:
                        reg = Ridge(alpha=params["ridge"], fit_intercept=params["fit_intercept"])
                    reg.fit(X_tr, y_tr)
                    preds = reg.predict(X_val)
                elif model_name == "M5P":
                    reg = M5PRegressor(**params, random_state=random_state)
                    reg.fit(X_tr_arr, y_tr)
                    preds = reg.predict(X_val_arr)
                else:
                    reg = RandomForestRegressor(**params, random_state=random_state, n_jobs=1)
                    reg.fit(X_tr_arr, y_tr)
                    preds = reg.predict(X_val_arr)

                fold_scores.append(r2_score(y_val, preds))

            val = float(np.mean(fold_scores))
            if np.isnan(val) or np.isinf(val):
                val = -1e6
        except Exception:
            val = -1e6

        eval_cache[key] = val
        return val

    for algo in algorithms:
        if algo in results:
            print(f"  [SKIP] Part 1 | {target_name} | {model_name} | {algo} (checkpoint loaded)")
            continue

        t0 = time.time()
        print(f"  [RUN ] Part 1 | {target_name} | {model_name} | {algo} (epoch={epochs}, pop={pop_size})")

        def obj_func(solution):
            return score_params(decode_fn(solution))

        best_pos, best_fit, history = run_mealpy_optimizer(
            algo_name=algo,
            obj_func=obj_func,
            lb=lb,
            ub=ub,
            minmax="max",
            epoch=epochs,
            pop_size=pop_size,
            seed=random_state,
        )

        best_params = decode_fn(best_pos)
        eval_res = evaluate_cv_and_test(
            model_name, X_train, y_train, X_test, y_test,
            params=best_params, cv_folds=cv_folds, random_state=random_state,
        )

        results[algo] = {
            "best_params": best_params,
            "best_cv_r2": eval_res["cv_metrics"]["R2"],
            "cv_metrics": eval_res["cv_metrics"],
            "test_metrics": eval_res["test_metrics"],
            "convergence": history,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        ckpt_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"    -> {algo} Done ({results[algo]['elapsed_sec']}s) | "
            f"CV R2: {results[algo]['cv_metrics']['R2']:.4f} | Test R2: {results[algo]['test_metrics']['R2']:.4f}"
        )

    if "OPTUNA" not in results:
        t0 = time.time()
        print(f"  [RUN ] Part 1 | {target_name} | {model_name} | OPTUNA (trials={optuna_trials})")
        best_so_far = -np.inf
        optuna_history = []

        def optuna_objective(trial):
            nonlocal best_so_far
            vec = [trial.suggest_float(f"x{i}", lb[i], ub[i]) for i in range(len(lb))]
            val = score_params(decode_fn(vec))
            if val > best_so_far:
                best_so_far = val
            optuna_history.append(float(best_so_far))
            return val

        sampler = optuna.samplers.TPESampler(seed=random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(optuna_objective, n_trials=optuna_trials, show_progress_bar=False)

        best_vec = [study.best_params[f"x{i}"] for i in range(len(lb))]
        best_params = decode_fn(best_vec)
        eval_res = evaluate_cv_and_test(
            model_name, X_train, y_train, X_test, y_test,
            params=best_params, cv_folds=cv_folds, random_state=random_state,
        )

        results["OPTUNA"] = {
            "best_params": best_params,
            "best_cv_r2": eval_res["cv_metrics"]["R2"],
            "cv_metrics": eval_res["cv_metrics"],
            "test_metrics": eval_res["test_metrics"],
            "convergence": optuna_history,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        ckpt_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f"    -> OPTUNA Done ({results['OPTUNA']['elapsed_sec']}s) | "
            f"CV R2: {results['OPTUNA']['cv_metrics']['R2']:.4f} | Test R2: {results['OPTUNA']['test_metrics']['R2']:.4f}"
        )
    else:
        print(f"  [SKIP] Part 1 | {target_name} | {model_name} | OPTUNA (checkpoint loaded)")

    return results