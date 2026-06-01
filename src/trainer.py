






   



import time

from abc import ABC, abstractmethod

from dataclasses import dataclass, field

from typing import Optional



import numpy as np

import pandas as pd





                                                                      

      

                                                                      



@dataclass

class FoldData:

    





       

    profile_name: str

    fold_id: int

    train_dates: tuple                        

    val_dates: tuple



                                        

    xtrain: Optional[pd.DataFrame] = None

    ytrain: Optional[pd.DataFrame] = None

    xval:   Optional[pd.DataFrame] = None

    yval:   Optional[pd.DataFrame] = None





@dataclass

class FoldResult:

    



       

    profile_name: str

    fold_id: int

    experiment_id: str

    feature_set: str

    model_type: str

    target_type: str

    postprocess_type: str



    train_corr: float

    val_corr: float

    train_mse: float

    val_mse: float

    train_r2: float

    val_r2: float

    daily_corr_mean: float

    daily_corr_std: float

    train_val_corr_gap: float

    runtime_sec: float



                                                  

    train_start: int = 0

    train_end: int = 0

    val_start: int = 0

    val_end: int = 0

    n_train_days: int = 0

    n_val_days: int = 0



                       

    status: str = "ok"                       

    error_msg: str = ""



    notes: str = ""



    def to_dict(self) -> dict:

        




           

        nan = float("nan")

        return {

                  

            "profile_name":       self.profile_name,

            "fold_id":            self.fold_id,

            "experiment_id":      self.experiment_id,

                  

            "feature_set":        self.feature_set,

            "model_type":         self.model_type,

            "target_type":        self.target_type,

            "postprocess_type":   self.postprocess_type,

                

            "train_corr":         self.train_corr,

            "val_corr":           self.val_corr,

            "train_mse":          self.train_mse,

            "val_mse":            self.val_mse,

            "train_r2":           self.train_r2,

            "val_r2":             self.val_r2,

            "daily_corr_mean":    self.daily_corr_mean,

            "daily_corr_std":     self.daily_corr_std,

                                               

            "rolling_corr_mean":  nan,

            "rolling_corr_std":   nan,

            "rolling_corr_min":   nan,

            "rolling_mse_mean":   nan,

            "rolling_r2_mean":    nan,

            "stability_score":    nan,

                

            "train_val_corr_gap": self.train_val_corr_gap,

            "runtime_sec":        self.runtime_sec,

            "random_seed":        42,

            "notes":              self.notes,

                  

            "train_start":        self.train_start,

            "train_end":          self.train_end,

            "val_start":          self.val_start,

            "val_end":            self.val_end,

            "n_train_days":       self.n_train_days,

            "n_val_days":         self.n_val_days,

                       

            "status":             self.status,

            "error_msg":          self.error_msg,

        }





                                                                      

            

                                                                      



class BaseTrainer(ABC):

    








       



    def __init__(self, spec: dict):

        self.spec = spec



    @abstractmethod

    def run_fold(self, fold_data: FoldData) -> FoldResult:

        




           

        ...





class TabularTrainer(BaseTrainer):

    





       



    def __init__(self, spec: dict, runner, loader):

        




           

        super().__init__(spec)

        self.runner = runner

        self.loader = loader



    def run_fold(self, fold_data: FoldData) -> FoldResult:

        from experiment_runner import SplitConfig



        fold_split = SplitConfig(

            train_start=fold_data.train_dates[0],

            train_end=fold_data.train_dates[-1],

            val_start=fold_data.val_dates[0],

            val_end=fold_data.val_dates[-1],

            test_start=fold_data.val_dates[0],

            test_end=fold_data.val_dates[-1],

        )

        start_ts = time.time()

        try:

            bundle = self.runner._evaluate_spec_on_fold(

                fold_split,

                self.spec,

                loader=self.loader,

            )

            vm = bundle["val_metrics"]

            tm = bundle["train_metrics"]

            return FoldResult(

                profile_name=fold_data.profile_name,

                fold_id=fold_data.fold_id,

                experiment_id=self.spec["experiment_id"],

                feature_set=bundle["feature_set"],

                model_type=bundle["model_type"],

                target_type=bundle["target_type"],

                postprocess_type=bundle["postprocess_type"],

                train_corr=float(tm["corr"]),

                val_corr=float(vm["corr"]),

                train_mse=float(tm["mse"]),

                val_mse=float(vm["mse"]),

                train_r2=float(tm["r2"]),

                val_r2=float(vm["r2"]),

                daily_corr_mean=float(vm.get("daily_corr_mean", 0.0)),

                daily_corr_std=float(vm.get("daily_corr_std", 0.0)),

                train_val_corr_gap=float(tm["corr"] - vm["corr"]),

                runtime_sec=float(time.time() - start_ts),

                train_start=fold_data.train_dates[0],

                train_end=fold_data.train_dates[-1],

                val_start=fold_data.val_dates[0],

                val_end=fold_data.val_dates[-1],

                n_train_days=len(fold_data.train_dates),

                n_val_days=len(fold_data.val_dates),

                status="ok",

                error_msg="",

                notes=self.spec.get("notes", ""),

            )

        except Exception as e:

            nan = float("nan")

            return FoldResult(

                profile_name=fold_data.profile_name,

                fold_id=fold_data.fold_id,

                experiment_id=self.spec["experiment_id"],

                feature_set="",

                model_type=self.spec.get("model", "unknown"),

                target_type=self.spec.get("target_mode", "raw"),

                postprocess_type="none",

                train_corr=nan, val_corr=nan,

                train_mse=nan,  val_mse=nan,

                train_r2=nan,   val_r2=nan,

                daily_corr_mean=nan, daily_corr_std=nan,

                train_val_corr_gap=nan,

                runtime_sec=float(time.time() - start_ts),

                train_start=fold_data.train_dates[0],

                train_end=fold_data.train_dates[-1],

                val_start=fold_data.val_dates[0],

                val_end=fold_data.val_dates[-1],

                n_train_days=len(fold_data.train_dates),

                n_val_days=len(fold_data.val_dates),

                status="error",

                error_msg=str(e)[:500],

                notes=self.spec.get("notes", ""),

            )

