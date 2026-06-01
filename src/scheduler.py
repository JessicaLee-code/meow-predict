











   



import math

import os

import sys

import time

from concurrent.futures import ProcessPoolExecutor, as_completed

from dataclasses import dataclass, field

from typing import Dict, FrozenSet, List, Optional, Set, Tuple



import numpy as np

import pandas as pd



from feature_store import DEFAULT_FEATURE_DIR



                                                                      

       

                                                                      



@dataclass

class FoldMeta:

                                     

    profile_name: str

    fold_id: int

    train_dates: tuple

    val_dates: tuple





@dataclass

class FoldGroup:

                                     

    group_id: str                                          

    fold_metas: List[FoldMeta]





                                                                      

                                             

                                                                      



def _fold_group_worker(args: tuple) -> List[dict]:

    







       

                                           

    _this_dir = os.path.dirname(os.path.abspath(__file__))

    if _this_dir not in sys.path:

        sys.path.insert(0, _this_dir)



    from experiment_runner import ExperimentRunner

    from feature_loader import FeatureLoader

    from trainer import FoldData, TabularTrainer



    h5dir, feature_dir, target_winsorize_config, feature_dtype, ridge_alpha, fold_group, specs, completed_keys, train_subsample_frac = args



    runner = ExperimentRunner(

        h5dir,

        feature_dir=feature_dir,

        target_winsorize_config=target_winsorize_config,

        feature_dtype=feature_dtype,

        ridge_alpha=ridge_alpha,

        train_subsample_frac=train_subsample_frac,

    )

    loader = FeatureLoader(h5dir=h5dir, feature_dir=feature_dir, feature_dtype=feature_dtype)

    results: List[dict] = []



    for meta in fold_group.fold_metas:

        fold_data = FoldData(

            profile_name=meta.profile_name,

            fold_id=meta.fold_id,

            train_dates=meta.train_dates,

            val_dates=meta.val_dates,

        )

        for spec in specs:

            key = (meta.profile_name, meta.fold_id, spec["experiment_id"])

            if key in completed_keys:

                continue

            trainer = TabularTrainer(spec, runner, loader)

            result = trainer.run_fold(fold_data)

            results.append(result.to_dict())



    return results





                                                                      

              

                                                                      



def _build_fold_groups(

    profile_name: str,

    folds: list,

    target_group_size: int = 7,

) -> List[FoldGroup]:

    




       

    n = len(folds)

    if n == 0:

        return []

    n_groups = max(1, math.ceil(n / target_group_size))

    size = math.ceil(n / n_groups)

    groups = []

    for i in range(0, n, size):

        chunk = folds[i: i + size]

        metas = [

            FoldMeta(

                profile_name=profile_name,

                fold_id=f.fold_id,

                train_dates=f.train_dates,

                val_dates=f.val_dates,

            )

            for f in chunk

        ]

        groups.append(FoldGroup(

            group_id=f"{profile_name}_g{i // size}",

            fold_metas=metas,

        ))

    return groups





def _estimate_fold_cost(fold) -> int:

    





       

    return len(getattr(fold, "train_dates", ()) or ())





def _build_cost_balanced_fold_groups(

    profile_name: str,

    folds: list,

    n_groups: int = 2,

) -> List[FoldGroup]:

    







       

    if not folds:

        return []

    actual_groups = max(1, min(int(n_groups), len(folds)))

    buckets = [

        {"cost": 0, "folds": []}

        for _ in range(actual_groups)

    ]

    indexed_folds = list(enumerate(folds))

    indexed_folds.sort(

        key=lambda item: (_estimate_fold_cost(item[1]), getattr(item[1], "fold_id", item[0])),

        reverse=True,

    )

    for original_index, fold in indexed_folds:

        target_bucket = min(

            buckets,

            key=lambda bucket: (

                bucket["cost"],

                len(bucket["folds"]),

            ),

        )

        target_bucket["folds"].append((original_index, fold))

        target_bucket["cost"] += _estimate_fold_cost(fold)



    groups: List[FoldGroup] = []

    for group_idx, bucket in enumerate(buckets):

        if not bucket["folds"]:

            continue

                                         

        ordered_pairs = sorted(bucket["folds"], key=lambda item: item[0])

        metas = [

            FoldMeta(

                profile_name=profile_name,

                fold_id=fold.fold_id,

                train_dates=fold.train_dates,

                val_dates=fold.val_dates,

            )

            for _, fold in ordered_pairs

        ]

        groups.append(

            FoldGroup(

                group_id=f"{profile_name}_g{group_idx}",

                fold_metas=metas,

            )

        )

    return groups





def _is_heavy_group(group: FoldGroup) -> bool:

    







       

    if not group.fold_metas:

        return False

    profile_name = group.fold_metas[0].profile_name

    return profile_name.startswith("long_") or profile_name.startswith("expanding_")





def _is_heavy_profile_name(profile_name: str) -> bool:

                                            

    return profile_name.startswith("long_") or profile_name.startswith("expanding_")





                                                                      

                   

                                                                      



class ParallelScheduler:

    






       



    def __init__(

        self,

        h5dir: str,

        feature_dir: str = DEFAULT_FEATURE_DIR,

        n_workers: int = 4,

        heavy_max_workers: int = 2,

        target_winsorize_config: Optional[Dict[str, object]] = None,

        feature_dtype: str = "float32",

        ridge_alpha: float = 2.0,

        train_subsample_frac: Optional[float] = None,

    ):

        self.h5dir = h5dir

        self.feature_dir = feature_dir

        self.n_workers = n_workers

        self.heavy_max_workers = heavy_max_workers

                                                                

                                     

        self.train_subsample_frac = train_subsample_frac

                                                        

                                               

        self.feature_dtype = feature_dtype

                                         

                               

        self.ridge_alpha = float(ridge_alpha)

                                               

                                     

                                    

        self.target_winsorize_config = dict(target_winsorize_config or {})

        self._fold_metrics_path: Optional[str] = None



    def set_output_path(self, fold_metrics_path: str):

                                      

        self._fold_metrics_path = fold_metrics_path



                                                                        

               

                                                                        



    def _load_completed_keys(self) -> FrozenSet[Tuple]:

        


           

        if not self._fold_metrics_path:

            return frozenset()

        if not os.path.exists(self._fold_metrics_path):

            return frozenset()

        try:

            df = pd.read_csv(self._fold_metrics_path, encoding="utf-8-sig")

            if "status" in df.columns:

                df = df[df["status"] == "ok"]

            keys = frozenset(

                zip(

                    df["profile_name"].tolist(),

                    df["fold_id"].astype(int).tolist(),

                    df["experiment_id"].tolist(),

                )

            )

            return keys

        except Exception as e:

            print(f"[Scheduler] 读取 resume 记录失败（将从头开始）: {e}")

            return frozenset()



                                                                        

        

                                                                        



    def _append_results(self, rows: List[dict]) -> None:

                                                                    

        if not self._fold_metrics_path or not rows:

            return

        df = pd.DataFrame(rows)

        write_header = not os.path.exists(self._fold_metrics_path)

        df.to_csv(

            self._fold_metrics_path,

            mode="a",

            header=write_header,

            index=False,

            encoding="utf-8-sig",

        )



                                                                        

         

                                                                        



    def _run_group_batch(

        self,

        groups: List[FoldGroup],

        specs: List[dict],

        completed_keys: FrozenSet[Tuple],

        max_workers: int,

        t0: float,

        completed_groups: int,

        total_groups: int,

        new_rows: List[dict],

    ) -> int:

        







           

        if not groups:

            return completed_groups



                                           

        actual_workers = max(1, min(max_workers, self.n_workers))

        worker_args = [

            (

                self.h5dir,

                self.feature_dir,

                self.target_winsorize_config,

                self.feature_dtype,

                self.ridge_alpha,

                group,

                specs,

                completed_keys,

                self.train_subsample_frac,

            )

            for group in groups

        ]



        with ProcessPoolExecutor(max_workers=actual_workers) as pool:

            futures = {

                                                                                

                pool.submit(_fold_group_worker, args): args[5].group_id

                for args in worker_args

            }

            for future in as_completed(futures):

                group_id = futures[future]

                try:

                    rows = future.result()

                    self._append_results(rows)

                    new_rows.extend(rows)

                    completed_groups += 1

                    elapsed = time.time() - t0

                    ok_cnt = sum(1 for r in rows if r.get("status") == "ok")

                    err_cnt = len(rows) - ok_cnt

                    status_str = f"{ok_cnt} ok" + (f", {err_cnt} err" if err_cnt else "")

                    print(

                        f"  [✓] {group_id}  {status_str}"

                        f"  {completed_groups}/{total_groups} groups"

                        f"  {elapsed:.0f}s elapsed"

                    )

                except Exception as e:

                    completed_groups += 1

                    print(f"  [✗] {group_id} worker 进程失败: {e}")



        return completed_groups



    def run(

        self,

        profiles_with_folds: List[Tuple],                                          

        specs: List[dict],

        resume: bool = True,

    ) -> pd.DataFrame:

        




           

        completed_keys = self._load_completed_keys() if resume else frozenset()

        n_completed = len(completed_keys)



                                     

        all_groups: List[FoldGroup] = []

        for profile, folds in profiles_with_folds:

            if _is_heavy_profile_name(profile.profile_name):

                groups = _build_cost_balanced_fold_groups(

                    profile.profile_name,

                    folds,

                    n_groups=2,

                )

            else:

                groups = _build_fold_groups(profile.profile_name, folds)

            all_groups.extend(groups)



        total_jobs = sum(len(g.fold_metas) for g in all_groups) * len(specs)

        pending_jobs = total_jobs - n_completed

        print(

            f"\n[Scheduler] {len(all_groups)} fold-groups，{total_jobs} 个 job"

            f"（{n_completed} 已完成，{pending_jobs} 待执行，n_workers={self.n_workers}）"

        )



        if pending_jobs <= 0:

            print("[Scheduler] 全部 job 已完成，直接读取历史结果。")

            return self._read_all_results()



                                                 

        light_groups = [group for group in all_groups if not _is_heavy_group(group)]

        heavy_groups = [group for group in all_groups if _is_heavy_group(group)]

        heavy_worker_cap = max(1, min(self.heavy_max_workers, self.n_workers))

        print(

            f"[Scheduler] 调度批次：light={len(light_groups)} groups @ {self.n_workers} workers，"

            f"heavy={len(heavy_groups)} groups @ {heavy_worker_cap} workers"

        )



        t0 = time.time()

        completed_groups = 0

        new_rows: List[dict] = []

        completed_groups = self._run_group_batch(

            groups=light_groups,

            specs=specs,

            completed_keys=completed_keys,

            max_workers=self.n_workers,

            t0=t0,

            completed_groups=completed_groups,

            total_groups=len(all_groups),

            new_rows=new_rows,

        )

        completed_groups = self._run_group_batch(

            groups=heavy_groups,

            specs=specs,

            completed_keys=completed_keys,

            max_workers=heavy_worker_cap,

            t0=t0,

            completed_groups=completed_groups,

            total_groups=len(all_groups),

            new_rows=new_rows,

        )



        total_elapsed = time.time() - t0

        print(f"\n[Scheduler] 完成，耗时 {total_elapsed:.1f}s，新增 {len(new_rows)} 条结果。")



        return self._read_all_results()



    def _read_all_results(self) -> pd.DataFrame:

                                                   

        if not self._fold_metrics_path or not os.path.exists(self._fold_metrics_path):

            return pd.DataFrame()

        try:

            return pd.read_csv(self._fold_metrics_path, encoding="utf-8-sig")

        except Exception as e:

            print(f"[Scheduler] 读取 fold_metrics.csv 失败: {e}")

            return pd.DataFrame()

