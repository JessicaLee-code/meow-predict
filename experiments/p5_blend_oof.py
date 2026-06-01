



























   



import argparse

import os

import sys

from pathlib import Path



import numpy as np

import pandas as pd



PROJ_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_OOF_ROOT = str(PROJ_ROOT / "results" / "eval_protocol")



                            

KEY_COLS = ["fold_id", "date", "symbol", "interval"]





def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:

                                                

    a = np.asarray(a, dtype=np.float64)

    b = np.asarray(b, dtype=np.float64)

    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:

        return 0.0

    return float(np.corrcoef(a, b)[0, 1])





def _zscore(x: np.ndarray) -> np.ndarray:

                                          

    x = np.asarray(x, dtype=np.float64)

    sd = np.std(x)

    if sd < 1e-12:

        return x - np.mean(x)

    return (x - np.mean(x)) / sd





def parse_member(token: str):

                                                                

    parts = token.split(":")

    if len(parts) != 2:

        raise ValueError(f"--member 格式应为 <run_id>:<experiment_id>，收到: {token}")

    run_id, exp_id = parts[0].strip(), parts[1].strip()

    if not run_id or not exp_id:

        raise ValueError(f"--member 解析为空: {token}")

    return run_id, exp_id





def load_member_oof(oof_root: str, run_id: str, profile: str, exp_id: str) -> pd.DataFrame:

                                                   

    safe = f"{profile}__{exp_id}".replace("/", "_")

    path = os.path.join(oof_root, run_id, "oof", f"{safe}.h5")

    if not os.path.exists(path):

        raise FileNotFoundError(f"找不到 OOF 文件: {path}（确认该 run 用了 --dump-oof）")

    df = pd.read_hdf(path, key="oof").reset_index(drop=True)

    need = set(KEY_COLS + ["fret12", "pred"])

    missing = need - set(df.columns)

    if missing:

        raise ValueError(f"{path} 缺列: {missing}")

    return df[KEY_COLS + ["fret12", "pred"]].copy()





def compute_metrics(frame: pd.DataFrame, pred_col: str) -> dict:

                                                    

    y = frame["fret12"].to_numpy(dtype=np.float64)

    p = frame[pred_col].to_numpy(dtype=np.float64)



    pooled = _safe_corr(p, y)



    fold_corrs = []

    for _, g in frame.groupby("fold_id", sort=True):

        fold_corrs.append(_safe_corr(g[pred_col].to_numpy(), g["fret12"].to_numpy()))

    fold_corrs = np.asarray(fold_corrs, dtype=np.float64)



    daily_corrs = []

    for _, g in frame.groupby("date", sort=True):

        daily_corrs.append(_safe_corr(g[pred_col].to_numpy(), g["fret12"].to_numpy()))

    daily_corrs = np.asarray(daily_corrs, dtype=np.float64)



    fold_mean = float(np.mean(fold_corrs)) if fold_corrs.size else float("nan")

    fold_std = float(np.std(fold_corrs, ddof=0)) if fold_corrs.size > 1 else 0.0

    fold_min = float(np.min(fold_corrs)) if fold_corrs.size else float("nan")

    daily_mean = float(np.mean(daily_corrs)) if daily_corrs.size else float("nan")

    daily_std = float(np.std(daily_corrs, ddof=0)) if daily_corrs.size > 1 else 0.0



    return {

        "pooled_corr": pooled,

        "fold_corr_mean": fold_mean,

        "fold_corr_std": fold_std,

        "fold_corr_min": fold_min,

        "fold_positive_rate": float(np.mean(fold_corrs > 0)) if fold_corrs.size else float("nan"),

        "stability_score": fold_mean - 0.7 * fold_std,

        "n_folds": int(fold_corrs.size),

        "daily_ic_mean": daily_mean,

        "daily_ic_std": daily_std,

        "daily_ic_ir": (daily_mean / daily_std) if daily_std > 1e-12 else float("nan"),

        "n_rows": int(len(frame)),

    }





def build_blend_frame(members, oof_root, profile, blend_mode, weights):

                                                

    merged = None

    pred_cols = []

    for i, (run_id, exp_id) in enumerate(members):

        df = load_member_oof(oof_root, run_id, profile, exp_id)

        col = f"pred_{i}"

        df = df.rename(columns={"pred": col})

        if merged is None:

            merged = df

        else:

                                                             

            merged = merged.merge(df, on=KEY_COLS + ["fret12"], how="inner")

        pred_cols.append(col)



    if merged is None or merged.empty:

        raise RuntimeError("对齐后无任何公共行，检查各成员是否跑的同一 profile / 同一 fold 区间")



                                    

    transformed = []

    for col in pred_cols:

        x = merged[col].to_numpy(dtype=np.float64)

        if blend_mode == "zscore":

            transformed.append(_zscore(x))

        elif blend_mode == "rank":

            transformed.append(_zscore(pd.Series(x).rank(pct=True).to_numpy()))

        elif blend_mode == "raw":

            transformed.append(x)

        else:

            raise ValueError(f"未知 blend-mode: {blend_mode}")



    w = np.asarray(weights, dtype=np.float64)

    w = w / w.sum()

    blended = np.zeros(len(merged), dtype=np.float64)

    for wi, t in zip(w, transformed):

        blended += wi * t

    merged["pred_blend"] = blended

    return merged, pred_cols, w





def main():

    parser = argparse.ArgumentParser(description="P5 OOF 加权融合评测")

    parser.add_argument("--profile", default="expanding_40d_5d", help="OOF 来源 profile（默认 expanding_40d_5d）")

    parser.add_argument("--member", action="append", required=True,

                        help="成员 <run_id>:<experiment_id>，可重复多次")

    parser.add_argument("--weights", default=None,

                        help="逗号分隔权重（与 --member 顺序一致），默认等权")

    parser.add_argument("--blend-mode", default="zscore", choices=["zscore", "raw", "rank"],

                        help="融合前各成员预测变换：zscore（默认，等信息量）/ raw / rank")

    parser.add_argument("--oof-root", default=DEFAULT_OOF_ROOT, help="OOF 根目录（默认 results/eval_protocol）")

    parser.add_argument("--out", default=None, help="可选：把对比表写到该 CSV 路径")

    args = parser.parse_args()



    members = [parse_member(m) for m in args.member]

    if args.weights:

        weights = [float(x) for x in args.weights.split(",")]

        if len(weights) != len(members):

            raise ValueError(f"--weights 个数 {len(weights)} 与成员数 {len(members)} 不一致")

    else:

        weights = [1.0] * len(members)



    print(f"[P5] profile={args.profile} blend_mode={args.blend_mode}")

    print(f"[P5] 成员（共 {len(members)}）:")

    for (run_id, exp_id), w in zip(members, weights):

        print(f"    - {exp_id:50s} weight={w:.3f}  ({run_id})")



    merged, pred_cols, norm_w = build_blend_frame(

        members, args.oof_root, args.profile, args.blend_mode, weights

    )

    print(f"[P5] 对齐后公共行数: {len(merged)}, fold 数: {merged['fold_id'].nunique()}")



                                          

    rows = []

    for (run_id, exp_id), col in zip(members, pred_cols):

        m = compute_metrics(merged, col)

        m["name"] = exp_id

        m["role"] = "member"

        rows.append(m)

          

    mb = compute_metrics(merged, "pred_blend")

    mb["name"] = f"BLEND[{args.blend_mode}] w={','.join(f'{x:.2f}' for x in norm_w)}"

    mb["role"] = "blend"

    rows.append(mb)



    out_df = pd.DataFrame(rows)[[

        "role", "name", "pooled_corr",

        "fold_corr_mean", "fold_corr_min", "fold_corr_std", "stability_score",

        "fold_positive_rate", "daily_ic_mean", "daily_ic_ir", "n_folds", "n_rows",

    ]]



    pd.set_option("display.width", 200)

    pd.set_option("display.max_columns", 50)

    print("\n" + "=" * 100)

    print("融合对比（pooled=整体相关；fold_*=逐折双镜头；daily_ic_*=逐日截面）")

    print("=" * 100)

    print(out_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))



    if args.out:

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

        out_df.to_csv(args.out, index=False, encoding="utf-8-sig")

        print(f"\n[P5] 已写出对比表: {args.out}")





if __name__ == "__main__":

    main()

