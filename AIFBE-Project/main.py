import json
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src.data_loader import load_and_prepare_dataset
from src.models import evaluate_cv_and_test
from src.part1_hpo import run_part1_hpo
from src.part2_fs import run_part2_feature_selection
from src.visualization import (
    plot_actual_vs_predicted_and_residuals,
    plot_convergence_curves,
    plot_before_after_optimization,
    plot_feature_selection_matrix,
)


def main():
    print("=" * 70)
    print(f"CSE443-CE471 AI4BE Project #1 | QUICK_TEST={config.QUICK_TEST} | EPOCHS={config.EPOCHS}")
    print("=" * 70)

    # 1. Veri yükleme ve tanımlayıcı istatistikler
    X, targets, meta = load_and_prepare_dataset(config.DATA_DIR)

    baseline_rows = []
    part1_rows = []
    before_after_rows = []
    part2_algo_rows = []
    part2_model_rows = []

    models_list = ["LR", "M5P", "RF"]

    for target_name in ["EUI", "OE"]:
        print("\n" + "#" * 70)
        print(f"HEDEF DEĞİŞKEN: {target_name}")
        print("#" * 70)

        y = targets[target_name]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
        )

        # --- ADIM A: BASELINE MODELLER ---
        print("\n[STEP 1] Baseline Modeller (LR, M5P, RF)...")
        baseline_store = {}
        for m_name in models_list:
            res = evaluate_cv_and_test(
                m_name, X_train, y_train, X_test, y_test,
                cv_folds=config.CV_FOLDS, random_state=config.RANDOM_STATE
            )
            baseline_store[m_name] = res
            baseline_rows.append({
                "Target": target_name,
                "Model": m_name,
                "CV_R2": res["cv_metrics"]["R2"],
                "CV_MAE": res["cv_metrics"]["MAE"],
                "CV_RMSE": res["cv_metrics"]["RMSE"],
                "CV_MAPE": res["cv_metrics"]["MAPE"],
                "Test_R2": res["test_metrics"]["R2"],
                "Test_MAE": res["test_metrics"]["MAE"],
                "Test_RMSE": res["test_metrics"]["RMSE"],
                "Test_MAPE": res["test_metrics"]["MAPE"],
            })
            plot_actual_vs_predicted_and_residuals(
                y_test, res["y_test_pred"], target_name, f"Baseline_{m_name}",
                res["test_metrics"], config.FIGURES_DIR
            )
            print(f"  Baseline {m_name:3s} | CV R2: {res['cv_metrics']['R2']:.4f} | Test R2: {res['test_metrics']['R2']:.4f}")

        # --- ADIM B: PART 1 - METAHEURISTIC + OPTUNA HPO ---
        print("\n[STEP 2] Part 1 - Hyperparameter Optimization (5 Metaheuristic + Optuna)...")
        for m_name in models_list:
            hpo_res = run_part1_hpo(
                target_name=target_name,
                model_name=m_name,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                algorithms=config.METAHEURISTIC_ALGORITHMS,
                epochs=config.EPOCHS,
                pop_size=config.POP_SIZE,
                optuna_trials=config.OPTUNA_TRIALS,
                cv_folds=config.CV_FOLDS,
                random_state=config.RANDOM_STATE,
                checkpoint_dir=config.CHECKPOINT_DIR,
            )

            histories = {}
            for algo, info in hpo_res.items():
                histories[algo] = info["convergence"]
                part1_rows.append({
                    "Target": target_name,
                    "Model": m_name,
                    "Optimizer": algo,
                    "Best_Params": json.dumps(info["best_params"]),
                    "CV_R2": info["cv_metrics"]["R2"],
                    "CV_MAE": info["cv_metrics"]["MAE"],
                    "CV_RMSE": info["cv_metrics"]["RMSE"],
                    "CV_MAPE": info["cv_metrics"]["MAPE"],
                    "Test_R2": info["test_metrics"]["R2"],
                    "Test_MAE": info["test_metrics"]["MAE"],
                    "Test_RMSE": info["test_metrics"]["RMSE"],
                    "Test_MAPE": info["test_metrics"]["MAPE"],
                    "Time_Sec": info["elapsed_sec"],
                })

            # Yakınsama grafiği (Convergence Curve)
            plot_convergence_curves(
                histories,
                title=f"{target_name} - {m_name}: HPO Convergence Curves (CV R²)",
                ylabel="Best CV R²",
                save_path=config.FIGURES_DIR / f"{target_name}_{m_name}_hpo_convergence.png",
            )

            # En iyi HPO sonucu ile final grafikler & Before/After kaydı
            best_opt = max(hpo_res, key=lambda k: hpo_res[k]["cv_metrics"]["R2"])
            best_params = hpo_res[best_opt]["best_params"]
            opt_eval = evaluate_cv_and_test(
                m_name, X_train, y_train, X_test, y_test,
                params=best_params, cv_folds=config.CV_FOLDS, random_state=config.RANDOM_STATE
            )
            plot_actual_vs_predicted_and_residuals(
                y_test, opt_eval["y_test_pred"], target_name, f"Optimized_{m_name}_{best_opt}",
                opt_eval["test_metrics"], config.FIGURES_DIR
            )

            before_after_rows.append({
                "Target": target_name,
                "Model": m_name,
                "Best_Optimizer": best_opt,
                "Baseline_CV_R2": baseline_store[m_name]["cv_metrics"]["R2"],
                "Optimized_CV_R2": opt_eval["cv_metrics"]["R2"],
                "Baseline_Test_R2": baseline_store[m_name]["test_metrics"]["R2"],
                "Optimized_Test_R2": opt_eval["test_metrics"]["R2"],
                "Baseline_Test_RMSE": baseline_store[m_name]["test_metrics"]["RMSE"],
                "Optimized_Test_RMSE": opt_eval["test_metrics"]["RMSE"],
                "Baseline_Test_MAE": baseline_store[m_name]["test_metrics"]["MAE"],
                "Optimized_Test_MAE": opt_eval["test_metrics"]["MAE"],
                "Baseline_Test_MAPE": baseline_store[m_name]["test_metrics"]["MAPE"],
                "Optimized_Test_MAPE": opt_eval["test_metrics"]["MAPE"],
            })

        # --- ADIM C: PART 2 - METAHEURISTIC FEATURE SELECTION ---
        print("\n[STEP 3] Part 2 - Metaheuristic Feature Selection...")
        fs_res = run_part2_feature_selection(
            target_name=target_name,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            algorithms=config.METAHEURISTIC_ALGORITHMS,
            eval_model_name=config.FS_EVAL_MODEL,
            alpha=config.FS_ALPHA,
            beta=config.FS_BETA,
            epochs=config.EPOCHS,
            pop_size=config.POP_SIZE,
            cv_folds=config.CV_FOLDS,
            random_state=config.RANDOM_STATE,
            checkpoint_dir=config.CHECKPOINT_DIR,
        )

        fs_histories = {}
        for algo, info in fs_res["algorithms"].items():
            fs_histories[algo] = info["convergence"]
            part2_algo_rows.append({
                "Target": target_name,
                "Eval_Model": info["eval_model"],
                "Algorithm": algo,
                "Best_Fitness": info["best_fitness"],
                "Selected_Count": info["n_selected"],
                "Total_Features": info["n_total"],
                "Selected_Features": ", ".join(info["selected_features"]),
                "CV_R2": info["cv_metrics"]["R2"],
                "CV_MAE": info["cv_metrics"]["MAE"],
                "CV_RMSE": info["cv_metrics"]["RMSE"],
                "CV_MAPE": info["cv_metrics"]["MAPE"],
                "Time_Sec": info["elapsed_sec"],
            })

        plot_convergence_curves(
            fs_histories,
            title=f"{target_name}: Feature Selection Convergence Curves (Fitness - Minimize)",
            ylabel="Best Fitness",
            save_path=config.FIGURES_DIR / f"{target_name}_fs_convergence.png",
        )
        plot_feature_selection_matrix(fs_res, list(X.columns), target_name, config.FIGURES_DIR)

        for m_name, comp in fs_res["model_comparison"].items():
            part2_model_rows.append({
                "Target": target_name,
                "Best_FS_Algo": fs_res["best_fs_algo"],
                "Selected_Features": ", ".join(fs_res["best_subset"]),
                "Model": m_name,
                "All_CV_R2": comp["all_features_cv"]["R2"],
                "Sel_CV_R2": comp["selected_features_cv"]["R2"],
                "All_Test_R2": comp["all_features_test"]["R2"],
                "Sel_Test_R2": comp["selected_features_test"]["R2"],
                "All_Test_RMSE": comp["all_features_test"]["RMSE"],
                "Sel_Test_RMSE": comp["selected_features_test"]["RMSE"],
                "All_Test_MAE": comp["all_features_test"]["MAE"],
                "Sel_Test_MAE": comp["selected_features_test"]["MAE"],
                "All_Test_MAPE": comp["all_features_test"]["MAPE"],
                "Sel_Test_MAPE": comp["selected_features_test"]["MAPE"],
            })

    # --- ADIM D: TÜM RAPOR TABLOLARINI TEK EXCEL'E AKTAR ---
    df_baseline = pd.DataFrame(baseline_rows)
    df_part1 = pd.DataFrame(part1_rows)
    df_before_after = pd.DataFrame(before_after_rows)
    df_part2_algo = pd.DataFrame(part2_algo_rows)
    df_part2_model = pd.DataFrame(part2_model_rows)

    for target_name in ["EUI", "OE"]:
        plot_before_after_optimization(df_before_after, target_name, config.FIGURES_DIR)

    excel_path = config.OUTPUT_DIR / "report_tables.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        meta["desc_num"].to_excel(writer, sheet_name="0_Desc_Numerical", index=False)
        if not meta["desc_cat"].empty:
            meta["desc_cat"].to_excel(writer, sheet_name="0_Desc_Categorical", index=False)
        df_baseline.to_excel(writer, sheet_name="1_Baseline", index=False)
        df_part1.to_excel(writer, sheet_name="2_Part1_HPO_All", index=False)
        df_before_after.to_excel(writer, sheet_name="3_Before_vs_After", index=False)
        df_part2_algo.to_excel(writer, sheet_name="4_Part2_FS_Algos", index=False)
        df_part2_model.to_excel(writer, sheet_name="5_Part2_All_vs_Sel", index=False)

    print("\n" + "=" * 70)
    print(f"TAMAMLANDI! Rapor Excel dosyası: {excel_path}")
    print(f"Grafikler klasörü: {config.FIGURES_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()