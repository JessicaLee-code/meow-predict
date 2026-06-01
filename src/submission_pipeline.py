













   



from __future__ import annotations



import gc

from collections import deque

from dataclasses import dataclass, field

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



import numpy as np

import pandas as pd



from experiment_runner import DEFAULT_TARGET_WINSORIZE, ExperimentRunner

from feature_registry import META_COLS, TARGET_COL, FeatureRegistry, registry as default_registry

from feature_store import DEFAULT_FEATURE_DIR





@dataclass(frozen=True)

class SubmissionMemberSpec:

    








       



    experiment_id: str

    groups: Tuple[str, ...]

    model_name: str

    target_mode: str = "raw"

    model_params: Dict[str, object] = field(default_factory=dict)





DEFAULT_SUBMISSION_MEMBERS: Tuple[SubmissionMemberSpec, ...] = (

    SubmissionMemberSpec(

        experiment_id="X1_R02_plus_ofi_safe_condmom_interaction",

        groups=("legacy", "norm_core", "ofi_safe", "conditional_momentum_interaction"),

        model_name="ridge",

        target_mode="raw",

        model_params={"alpha": 2.0},

    ),

    SubmissionMemberSpec(

        experiment_id="M_lgbm_d4",

        groups=("legacy", "norm_core", "ofi_safe", "trade_impact", "lag", "roll", "patch_summary", "cross_rank", "regime_tree"),

        model_name="lgbm",

        target_mode="raw",

        model_params={"max_depth": 4, "num_leaves": 15, "n_jobs": 8},

    ),

)





def _merge_member_groups(members: Sequence[SubmissionMemberSpec]) -> Tuple[str, ...]:

    






       



    ordered_groups: List[str] = []

    seen = set()

    for member in members:

        for group_name in member.groups:

            if group_name in seen:

                continue

            seen.add(group_name)

            ordered_groups.append(group_name)

    return tuple(ordered_groups)





                     

                 

                    

                                     

DEFAULT_SUBMISSION_GROUPS: Tuple[str, ...] = _merge_member_groups(DEFAULT_SUBMISSION_MEMBERS)





@dataclass(frozen=True)

class SubmissionSpec:

    





       



    members: Tuple[SubmissionMemberSpec, ...] = DEFAULT_SUBMISSION_MEMBERS

                                                                             

                                                         

    blend_mode: str = "raw_mean"



    def feature_groups(self) -> Tuple[str, ...]:

                                           

        return _merge_member_groups(self.members)





class SubmissionFeaturePipeline:

    





       



    def __init__(

        self,

        groups: Optional[Sequence[str]] = None,

        registry: FeatureRegistry = default_registry,

    ):

        self.groups = tuple(groups or DEFAULT_SUBMISSION_GROUPS)

        self.registry = registry

                                                

        self._last_build_info: Dict[str, object] = {}



    def _sorted_raw(self, raw_df: pd.DataFrame) -> pd.DataFrame:

        






           



        return (

            raw_df.copy()

            .sort_values(META_COLS, kind="mergesort")

            .reset_index(drop=True)

        )



    def _resolved_stage_columns(self, groups: Optional[Iterable[str]] = None) -> Dict[str, List[str]]:

                                                                          

        return self.registry.resolve_groups(groups or self.groups)



    def _stage_closure(self, resolved_stage_columns: Dict[str, List[str]]) -> List[str]:

        






           



        needed = set(resolved_stage_columns.keys())

        queue = deque(resolved_stage_columns.keys())

        while queue:

            stage_name = queue.popleft()

            for dep in self.registry.get_deps(stage_name):

                if dep in needed:

                    continue

                needed.add(dep)

                queue.append(dep)

        return [

            stage_name

            for stage_name in self.registry.topo_order(include_archived=False)

            if stage_name in needed

        ]



    def build_feature_frames(

        self,

        raw_df: pd.DataFrame,

        groups: Optional[Sequence[str]] = None,

    ) -> Tuple[pd.DataFrame, pd.DataFrame]:

        





           



        resolved = self._resolved_stage_columns(groups=groups)

        stage_order = self._stage_closure(resolved)

        raw = self._sorted_raw(raw_df)

        x_parts: List[pd.DataFrame] = []

        y_parts: List[pd.DataFrame] = []

        resolved_columns_in_order: List[str] = [

            col

            for stage_name in stage_order

            if stage_name in resolved

            for col in resolved[stage_name]

        ]



                          

             

                                                                

                                    

                                             

        for _, day_raw in raw.groupby("date", sort=True):

            day_raw = day_raw.reset_index(drop=True)

            built_outputs: Dict[str, pd.DataFrame] = {}

            for stage_name in stage_order:

                deps = {

                    dep: built_outputs[dep]

                    for dep in self.registry.get_deps(stage_name)

                }

                builder = self.registry.get_builder(stage_name)

                built_outputs[stage_name] = builder(day_raw, **deps)



            day_feature_parts: List[pd.DataFrame] = [day_raw[META_COLS].copy()]

            for stage_name in stage_order:

                if stage_name not in resolved:

                    continue

                day_feature_parts.append(

                    built_outputs[stage_name].loc[:, list(resolved[stage_name])].copy()

                )

            day_xdf = pd.concat(day_feature_parts, axis=1)

            day_xdf = day_xdf.loc[:, ~day_xdf.columns.duplicated()].copy()

            day_ydf = day_raw[META_COLS + [TARGET_COL]].copy()

            day_ydf[TARGET_COL] = (

                pd.to_numeric(day_ydf[TARGET_COL], errors="coerce")

                .replace([np.inf, -np.inf], np.nan)

                .fillna(0.0)

                .astype(np.float32)

            )

            x_parts.append(day_xdf)

            y_parts.append(day_ydf)



        xdf = pd.concat(x_parts, ignore_index=True)

        ydf = pd.concat(y_parts, ignore_index=True)



        self._last_build_info = {

            "groups": list(groups or self.groups),

            "stage_order": list(stage_order),

            "resolved_stage_columns": {

                stage_name: list(columns)

                for stage_name, columns in resolved.items()

            },

            "resolved_columns": list(resolved_columns_in_order),

        }

        return xdf, ydf



    def feature_names(self) -> List[str]:

        




           



        resolved = self._resolved_stage_columns()

        return [

            col

            for stage_name in self.registry.topo_order(include_archived=False)

            if stage_name in resolved

            for col in resolved[stage_name]

        ]



    def last_build_info(self) -> Dict[str, object]:

                                           

        return dict(self._last_build_info)





class SubmissionModelPipeline:

    








       



    def __init__(

        self,

        h5dir: str,

        feature_dir: str = DEFAULT_FEATURE_DIR,

        spec: Optional[SubmissionSpec] = None,

        target_winsorize_config: Optional[Dict[str, object]] = None,

        ridge_alpha: float = 2.0,

    ):

        self.h5dir = h5dir

        self.feature_dir = feature_dir

        self.spec = spec or SubmissionSpec()

        self.runner = ExperimentRunner(

            h5dir=h5dir,

            feature_dir=feature_dir,

            target_winsorize_config=target_winsorize_config or DEFAULT_TARGET_WINSORIZE,

            ridge_alpha=ridge_alpha,

        )

                 

                                      

                                             

                                                 

                                                                         

        self.models: Dict[str, object] = {}

        self.member_feature_cols: Dict[str, List[str]] = {}

        self.member_input_cols: Dict[str, List[str]] = {}

        self.member_baselines: Dict[str, object] = {}



    def _resolve_member_input_cols(self, member: SubmissionMemberSpec) -> List[str]:

        



           



        input_cols = self.member_input_cols.get(member.experiment_id)

        if input_cols is None:

            input_cols = SubmissionFeaturePipeline(groups=member.groups).feature_names()

            self.member_input_cols[member.experiment_id] = list(input_cols)

        return self.member_input_cols[member.experiment_id]



    def _member_xdf(self, xdf: pd.DataFrame, member: SubmissionMemberSpec) -> pd.DataFrame:

        




           



        input_cols = self._resolve_member_input_cols(member)

        return xdf[META_COLS + list(input_cols)]



    def _per_day_zscore(self, frame: pd.DataFrame, pred: np.ndarray) -> np.ndarray:

        






           



        work = frame.loc[:, ["date"]].copy()

        work["pred"] = np.asarray(pred, dtype=np.float64)

        zpred = np.zeros(len(work), dtype=np.float64)

        for _, idx in work.groupby("date", sort=False).groups.items():

            day_values = work.loc[idx, "pred"].to_numpy(dtype=np.float64)

            day_std = float(np.std(day_values))

            if day_std < 1e-12:

                zpred[np.asarray(list(idx), dtype=np.int64)] = day_values - float(np.mean(day_values))

                continue

            zpred[np.asarray(list(idx), dtype=np.int64)] = (

                (day_values - float(np.mean(day_values))) / day_std

            )

        return zpred.astype(np.float32)



    def _blend_member_predictions(self, xpred: pd.DataFrame, member_preds: Dict[str, np.ndarray]) -> np.ndarray:

        










           



        if not member_preds:

            raise RuntimeError("没有任何成员预测，无法融合")



        blended = np.zeros(len(xpred), dtype=np.float64)

        if self.spec.blend_mode == "raw_mean":

            for pred in member_preds.values():

                blended += np.asarray(pred, dtype=np.float64)

        elif self.spec.blend_mode == "per_day_zscore_mean":

            for pred in member_preds.values():

                blended += self._per_day_zscore(xpred, pred).astype(np.float64)

        else:

            raise ValueError(f"未知融合模式: {self.spec.blend_mode}")

        blended /= float(len(member_preds))

        return blended.astype(np.float32)



    def _normalize_meow_frame(

        self,

        frame: pd.DataFrame,

        require_target: bool = False,

        copy: bool = True,

    ) -> pd.DataFrame:

        










           



        meta_is_columns = set(META_COLS).issubset(frame.columns)

        if meta_is_columns:

            out = frame.copy() if copy else frame

        elif list(frame.index.names) == META_COLS:

                                            

            out = frame.reset_index()

        else:

            raise ValueError(

                "输入 DataFrame 缺少正式提交所需的 meta 列，且 index 也不是标准 MultiIndex"

            )

        if require_target and TARGET_COL not in out.columns:

            raise ValueError(f"训练目标缺少列: {TARGET_COL}")

        return out



    def fit(self, xdf: pd.DataFrame, ydf: pd.DataFrame) -> None:

        




           



        self._fit_impl({"xdf": xdf, "ydf": ydf}, release_source=False)



    def fit_window(self, frames: Dict[str, pd.DataFrame]) -> None:

        







           



        self._fit_impl(frames, release_source=True)



    def _fit_impl(self, frames: Dict[str, pd.DataFrame], release_source: bool) -> None:

        





           



                                                                 

        xtrain = self._normalize_meow_frame(

            frames["xdf"], require_target=False, copy=not release_source

        )

        ytrain = self._normalize_meow_frame(

            frames["ydf"], require_target=True, copy=not release_source

        )

        if release_source:

            frames["xdf"] = None

            frames["ydf"] = None

        gc.collect()



        self.models = {}

        self.member_feature_cols = {}

        self.member_baselines = {}

        members = list(self.spec.members)

        last_idx = len(members) - 1

        for i, member in enumerate(members):

            input_cols = self._resolve_member_input_cols(member)

                                                                   

            member_x = xtrain[input_cols].to_numpy(dtype=np.float32)

            if i == last_idx:

                                               

                                                      

                xtrain = None

                gc.collect()

            model, feature_cols, baseline = self.runner._fit_model_core(

                member.model_name,

                member_x,

                list(input_cols),

                ytrain,

                target_mode=member.target_mode,

                model_params=member.model_params,

            )

            self.models[member.experiment_id] = model

            self.member_feature_cols[member.experiment_id] = list(feature_cols)

            self.member_baselines[member.experiment_id] = baseline

            del member_x

            gc.collect()



    def predict(self, xdf: pd.DataFrame) -> np.ndarray:

        






           



        if not self.models:

            raise RuntimeError("模型尚未训练，不能直接调用 predict()")

        xpred = self._normalize_meow_frame(xdf, require_target=False)

        member_preds: Dict[str, np.ndarray] = {}

        for member in self.spec.members:

            member_xpred = self._member_xdf(xpred, member)

            member_preds[member.experiment_id] = np.asarray(

                self.runner._predict_with_baseline(

                    self.models[member.experiment_id],

                    member_xpred,

                    self.member_feature_cols[member.experiment_id],

                    ydf=None,

                    baseline=self.member_baselines.get(member.experiment_id),

                    target_mode=member.target_mode,

                ),

                dtype=np.float32,

            )

        return self._blend_member_predictions(xpred, member_preds)

