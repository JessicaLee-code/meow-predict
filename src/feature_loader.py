












   



from __future__ import annotations



import json

from pathlib import Path

from typing import Dict, Iterable, List, Optional, Sequence, Tuple



import numpy as np

import pandas as pd



from dl import MeowDataLoader

from feature_registry import META_COLS, TARGET_COL, FeatureRegistry, registry as default_registry

from feature_store import DEFAULT_FEATURE_DIR, detect_storage_backend, read_feature_frame





class FeatureLoader:

    








       



    def __init__(

        self,

        h5dir: str,

        feature_dir: str = DEFAULT_FEATURE_DIR,

        registry: FeatureRegistry = default_registry,

        loader_cls=MeowDataLoader,

        storage_backend: Optional[str] = None,

        feature_dtype: Optional[str] = "float32",

    ):

        self.h5dir = Path(h5dir)

        self.feature_dir = Path(feature_dir)

        self.registry = registry

        self.loader = loader_cls(h5dir=str(self.h5dir))

        self.manifest_path = self.feature_dir / "manifest.json"

                                                           

        self.registry.set_manifest_path(str(self.manifest_path))

        self.storage_backend = storage_backend or self._resolve_storage_backend()

                                                    

                                                        

                                  

        self.feature_dtype = self._normalize_feature_dtype(feature_dtype)

                                                                      

        self._last_load_info: Dict[str, object] = {}



                                                                       

          

                                                                       



    def _resolve_storage_backend(self) -> str:

        





           

        if self.manifest_path.exists():

            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))

            backend = payload.get("storage_backend")

            if backend:

                return str(backend)

        return detect_storage_backend()



    def _normalize_feature_dtype(self, feature_dtype: Optional[str]) -> Optional[np.dtype]:

        





           

        if feature_dtype is None:

            return None

        dtype = np.dtype(feature_dtype)

        if dtype not in (np.dtype("float32"), np.dtype("float64")):

            raise ValueError(

                "feature_dtype 仅支持 float32 / float64 / None"

            )

        return dtype



    def stage_file(self, stage_name: str, date: int) -> Path:

                                         

        return self.feature_dir / stage_name / f"{int(date)}.parquet"



    def _normalize_dates(self, dates: Sequence[int]) -> Tuple[int, ...]:

        



           

        normalized = tuple(int(date) for date in dates)

        if not normalized:

            raise ValueError("FeatureLoader.load() 至少需要一个交易日")

        return normalized



    def _load_meta_target_frame(self, date: int) -> pd.DataFrame:

        






           

        raw = self.loader.loadDate(int(date))

        frame = (

            raw[META_COLS + [TARGET_COL]]

            .sort_values(META_COLS, kind="mergesort")

            .reset_index(drop=True)

            .copy()

        )

        frame[TARGET_COL] = pd.to_numeric(frame[TARGET_COL], errors="coerce").fillna(0.0).astype("float32")

        return frame



    def _read_stage_frame(self, stage_name: str, date: int) -> pd.DataFrame:

                                                 

        path = self.stage_file(stage_name, date)

        if not path.exists():

            raise FileNotFoundError(f"缺少 stage artifact: {path}")

        return read_feature_frame(path, backend=self.storage_backend)



    def _assert_stage_alignment(

        self,

        stage_name: str,

        date: int,

        stage_df: pd.DataFrame,

        meta_target_df: pd.DataFrame,

    ) -> None:

        









           

        if len(stage_df) != len(meta_target_df):

            raise ValueError(

                f"stage={stage_name} date={date} 行数不匹配: "

                f"stage={len(stage_df)} raw={len(meta_target_df)}"

            )

        if not stage_df.index.equals(meta_target_df.index):

            raise ValueError(

                f"stage={stage_name} date={date} 行顺序不匹配: "

                "stage index 与 raw meta index 不一致"

            )



    def _select_stage_columns(

        self,

        stage_name: str,

        stage_df: pd.DataFrame,

        requested_columns: Sequence[str],

    ) -> pd.DataFrame:

        



           

        missing = [col for col in requested_columns if col not in stage_df.columns]

        if missing:

            raise KeyError(

                f"stage={stage_name} 缺少 {len(missing)} 个请求列，"

                f"例如: {missing[:5]}"

            )

        selected = stage_df.loc[:, list(requested_columns)].copy()

        if self.feature_dtype is None or selected.empty:

            return selected

                                                          

                   

                      

                                    

                                             

        for col in selected.columns:

            selected[col] = pd.to_numeric(selected[col], errors="coerce").fillna(0.0).astype(self.feature_dtype)

        return selected



                                                                       

          

                                                                       



    def last_load_info(self) -> Dict[str, object]:

        




           

        return dict(self._last_load_info)



    def load(

        self,

        dates: Sequence[int],

        groups: Optional[Iterable[str]] = None,

    ) -> Tuple[pd.DataFrame, pd.DataFrame]:

        





           

        normalized_dates = self._normalize_dates(dates)

        resolved = self.registry.resolve_groups(groups)

        stage_order = [

            stage_name

            for stage_name in self.registry.topo_order(include_archived=False)

            if stage_name in resolved

        ]



        x_parts: List[pd.DataFrame] = []

        y_parts: List[pd.DataFrame] = []



        for date in normalized_dates:

            meta_target_df = self._load_meta_target_frame(date)

            stage_feature_parts: List[pd.DataFrame] = []



            for stage_name in stage_order:

                stage_df = self._read_stage_frame(stage_name, date)

                self._assert_stage_alignment(stage_name, date, stage_df, meta_target_df)

                selected = self._select_stage_columns(

                    stage_name=stage_name,

                    stage_df=stage_df,

                    requested_columns=resolved[stage_name],

                )

                stage_feature_parts.append(selected)



            day_x = pd.concat([meta_target_df[META_COLS].copy(), *stage_feature_parts], axis=1)

                                                         

            day_x = day_x.loc[:, ~day_x.columns.duplicated()].copy()

            day_y = meta_target_df[META_COLS + [TARGET_COL]].copy()



            x_parts.append(day_x)

            y_parts.append(day_y)



        xdf = pd.concat(x_parts, ignore_index=True)

        ydf = pd.concat(y_parts, ignore_index=True)



        resolved_columns: List[str] = [

            col

            for stage_name in stage_order

            for col in resolved[stage_name]

        ]

        self._last_load_info = {

            "dates": list(normalized_dates),

            "groups": list(groups) if groups is not None and not isinstance(groups, str) else (

                [groups] if isinstance(groups, str) else None

            ),

            "resolved_stage_columns": {

                stage_name: list(resolved[stage_name])

                for stage_name in stage_order

            },

            "resolved_columns": list(resolved_columns),

            "stages_used": {

                stage_name: self.registry.code_hash(stage_name)

                for stage_name in stage_order

            },

            "storage_backend": self.storage_backend,

            "feature_dtype": None if self.feature_dtype is None else self.feature_dtype.name,

        }

        return xdf, ydf

