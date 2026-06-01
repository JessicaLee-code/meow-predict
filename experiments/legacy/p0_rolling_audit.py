














   



import sys

from pathlib import Path



PROJ_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJ_ROOT / "src"))



from experiment_runner import ExperimentRunner, SplitConfig





DATA_DIR = str(PROJ_ROOT / "data")

OUTPUT_CSV = str(PROJ_ROOT / "results" / "p0_rolling_audit_results.csv")

OUTPUT_FOLDS = str(PROJ_ROOT / "results" / "p0_rolling_audit_folds.csv")



                             

SPLIT_CONFIG = SplitConfig(

    train_start=20230601,

    train_end=20231031,

    val_start=20231101,                    

    val_end=20231130,

    test_start=20231201,                               

    test_end=20231229,

)



                                         

R02_SPEC = {

    "experiment_id": "R02_ridge_legacy_plus_norm_core",

    "type": "standard",

    "model": "ridge",

    "target_mode": "raw",

    "groups": ["legacy", "norm_core"],

    "notes": "P0 baseline: R02 backbone, training window sensitivity scan",

    "collect_coefs": False,

}



                                   

TRAIN_WINDOWS = [4, 8, 10, 20, 40, 80, None]





def main():

    print(f"[P0] 数据目录: {DATA_DIR}")

    print(f"[P0] 输出文件: {OUTPUT_CSV}")

    print(f"[P0] 扫描训练窗口: {TRAIN_WINDOWS}")



    runner = ExperimentRunner(DATA_DIR)



    summary, fold_df = runner.run_train_window_sensitivity_suite(

        split_config=SPLIT_CONFIG,

        spec=R02_SPEC,

        train_windows=TRAIN_WINDOWS,

        train_window=80,                                        

        val_window=2,

        step=10,

        max_folds=None,                         

        embargo=1,

    )



    print("\n[P0] 训练窗口敏感性结果：")

    print(summary.to_string(index=False))



    summary.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    fold_df.to_csv(OUTPUT_FOLDS, index=False, encoding="utf-8-sig")

    print(f"\n[P0] 汇总已保存到 {OUTPUT_CSV}")

    print(f"[P0] 逐折明细已保存到 {OUTPUT_FOLDS}")





if __name__ == "__main__":

    main()

