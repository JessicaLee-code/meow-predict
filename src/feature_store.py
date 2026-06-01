











   



from __future__ import annotations



import argparse

import importlib.util

import json

import os

from datetime import datetime

from pathlib import Path

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple



import pandas as pd



from dl import MeowDataLoader

from feature_registry import META_COLS, FeatureRegistry, registry as default_registry

from log import log

from tradingcalendar import Calendar





FEATURE_COMMON_VERSION = "common-v1"

DEFAULT_FEATURE_DIR = "data/features"

SUPPORTED_STORAGE_BACKENDS = {"parquet", "pickle_fallback"}





def detect_storage_backend() -> str:

    








       

    if importlib.util.find_spec("pyarrow") or importlib.util.find_spec("fastparquet"):

        return "parquet"

    return "pickle_fallback"





def write_feature_frame(df: pd.DataFrame, path: Path, backend: Optional[str] = None) -> None:

    




       

    backend = backend or detect_storage_backend()

    path.parent.mkdir(parents=True, exist_ok=True)

    if backend == "parquet":

        df.to_parquet(path, index=False)

        return

    if backend == "pickle_fallback":

        df.to_pickle(path)

        return

    raise ValueError(f"Unsupported storage backend: {backend}")





def read_feature_frame(path: Path, backend: Optional[str] = None) -> pd.DataFrame:

                                                          

    backend = backend or detect_storage_backend()

    if backend == "parquet":

        return pd.read_parquet(path)

    if backend == "pickle_fallback":

        return pd.read_pickle(path)

    raise ValueError(f"Unsupported storage backend: {backend}")





class FeatureStore:

    







       



    def __init__(

        self,

        h5dir: str,

        feature_dir: str = DEFAULT_FEATURE_DIR,

        registry: FeatureRegistry = default_registry,

        common_version: str = FEATURE_COMMON_VERSION,

        loader_cls=MeowDataLoader,

        calendar: Optional[Calendar] = None,

        storage_backend: Optional[str] = None,

    ):

        self.h5dir = Path(h5dir)

        self.feature_dir = Path(feature_dir)

        self.registry = registry

        self.common_version = common_version

        self.loader = loader_cls(h5dir=str(self.h5dir))

        self.calendar = calendar or Calendar()

        self.storage_backend = storage_backend or detect_storage_backend()

        if self.storage_backend not in SUPPORTED_STORAGE_BACKENDS:

            raise ValueError(f"Unsupported storage backend: {self.storage_backend}")



        self.feature_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.feature_dir / "manifest.json"

        self.registry.set_manifest_path(str(self.manifest_path))



                                                                       

                    

                                                                       



    def stage_dir(self, stage_name: str) -> Path:

                             

        return self.feature_dir / stage_name



    def stage_file(self, stage_name: str, date: int) -> Path:

                                         

        return self.stage_dir(stage_name) / f"{int(date)}.parquet"



    def load_manifest(self) -> dict:

                                     

        if not self.manifest_path.exists():

            return {

                "common_version": None,

                "storage_backend": self.storage_backend,

                "stages": {},

            }

        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))

        payload.setdefault("common_version", None)

        payload.setdefault("storage_backend", self.storage_backend)

        payload.setdefault("stages", {})

        return payload



    def save_manifest(self, manifest: dict) -> None:

                               

        self.manifest_path.write_text(

            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),

            encoding="utf-8",

        )



    def available_dates(self) -> List[int]:

        



           

        if not self.h5dir.exists():

            return []

        dates: List[int] = []

        for path in self.h5dir.glob("*.h5"):

            try:

                date = int(path.stem)

            except ValueError:

                continue

            if self.calendar.isTradingDay(date):

                dates.append(date)

        return sorted(set(dates))



    def normalize_dates(self, dates: Optional[Iterable[int]] = None, include_all: bool = False) -> List[int]:

                                    

        if include_all or dates is None:

            out = self.available_dates()

        else:

            out = sorted({int(x) for x in dates})

        if not out:

            raise ValueError("没有可构建的交易日")

        return out



    def stage_existing_dates(self, stage_name: str) -> List[int]:

                                    

        folder = self.stage_dir(stage_name)

        if not folder.exists():

            return []

        out: List[int] = []

        for path in folder.glob("*.parquet"):

            try:

                out.append(int(path.stem))

            except ValueError:

                continue

        return sorted(set(out))



    def read_stage_frame(self, stage_name: str, date: int, backend: Optional[str] = None) -> pd.DataFrame:

                                          

        path = self.stage_file(stage_name, date)

        if not path.exists():

            raise FileNotFoundError(f"缺少 stage artifact: {path}")

        return read_feature_frame(path, backend=backend or self.storage_backend)



                                                                       

         

                                                                       



    def _selected_stage_closure(self, stages: Optional[Sequence[str]]) -> Optional[Set[str]]:

        





           

        if not stages:

            return None

        selected: Set[str] = set()

        for stage_name in stages:

            if stage_name not in self.registry.topo_order(include_archived=True):

                raise KeyError(f"未知 stage: {stage_name}")

            selected.add(stage_name)

            selected.update(self.registry.downstream(stage_name))

        return selected



    def find_dirty_reasons(

        self,

        dates: Optional[Sequence[int]] = None,

        force: bool = False,

        stages: Optional[Sequence[str]] = None,

    ) -> Dict[str, str]:

        









           

        dates = list(dates or self.available_dates())

        manifest = self.load_manifest()

        manifest_stages = manifest.get("stages", {})

        selected_closure = self._selected_stage_closure(stages)

        topo = self.registry.topo_order(include_archived=False)

        dirty: Dict[str, str] = {}



        if force:

            for stage_name in topo:

                if selected_closure is None or stage_name in selected_closure:

                    dirty[stage_name] = "forced rebuild"

            return dirty



        common_mismatch = manifest.get("common_version") != self.common_version

        if common_mismatch:

            old = manifest.get("common_version")

            for stage_name in topo:

                if selected_closure is None or stage_name in selected_closure:

                    dirty[stage_name] = f"common version changed (old: {old} -> new: {self.common_version})"

            return dirty



        for stage_name in topo:

            if selected_closure is not None and stage_name not in selected_closure:

                continue

            stage_meta = manifest_stages.get(stage_name)

            if stage_meta is None:

                dirty[stage_name] = "missing from manifest"

                continue

            current_hash = self.registry.code_hash(stage_name)

            old_hash = stage_meta.get("code_hash")

            if old_hash != current_hash:

                dirty[stage_name] = f"hash changed (old: {old_hash} -> new: {current_hash})"

                continue

            missing_dates = [

                int(date)

                for date in dates

                if not self.stage_file(stage_name, date).exists()

            ]

            if missing_dates:

                dirty[stage_name] = f"missing {len(missing_dates)} day files"



                                     

        dirty_stage_names = set(dirty.keys())

        for stage_name in topo:

            if selected_closure is not None and stage_name not in selected_closure:

                continue

            if stage_name in dirty_stage_names:

                continue

            for dep in self.registry.get_deps(stage_name):

                if dep in dirty_stage_names:

                    dirty[stage_name] = f"upstream {dep} is dirty"

                    dirty_stage_names.add(stage_name)

                    break

        return dirty



    def find_dirty_stages(

        self,

        dates: Optional[Sequence[int]] = None,

        force: bool = False,

        stages: Optional[Sequence[str]] = None,

    ) -> Set[str]:

                                                  

        return set(self.find_dirty_reasons(dates=dates, force=force, stages=stages).keys())



                                                                       

          

                                                                       



    def status_rows(

        self,

        dates: Optional[Sequence[int]] = None,

        force: bool = False,

        stages: Optional[Sequence[str]] = None,

    ) -> List[dict]:

                                       

        manifest = self.load_manifest()

        dirty_reasons = self.find_dirty_reasons(dates=dates, force=force, stages=stages)

        rows: List[dict] = []

        for stage_name in self.registry.topo_order(include_archived=False):

            stage_meta = manifest.get("stages", {}).get(stage_name, {})

            columns = stage_meta.get("columns") or self.registry.stage_columns(stage_name)

            row = {

                "stage": stage_name,

                "state": "dirty" if stage_name in dirty_reasons else "ok",

                "reason": dirty_reasons.get(stage_name, ""),

                "code_hash": stage_meta.get("code_hash", self.registry.code_hash(stage_name)),

                "n_days": int(stage_meta.get("n_days", len(self.stage_existing_dates(stage_name)))),

                "n_columns": len(columns),

            }

            rows.append(row)

        return rows



    def format_status_lines(self, rows: List[dict]) -> List[str]:

                               

        lines: List[str] = []

        for row in rows:

            short_hash = row["code_hash"][:8] if row["code_hash"] else "unknown"

            if row["state"] == "ok":

                line = (

                    f"{row['stage']:<22} ok     "

                    f"hash={short_hash}  {row['n_days']} days  {row['n_columns']} cols"

                )

            else:

                line = (

                    f"{row['stage']:<22} dirty  "

                    f"{row['reason']}"

                )

            lines.append(line)

        return lines



                                                                       

        

                                                                       



    def _build_stage_for_date(

        self,

        stage_name: str,

        date: int,

        raw: pd.DataFrame,

        built_outputs: Dict[str, pd.DataFrame],

        dirty_stages: Set[str],

    ) -> pd.DataFrame:

        




           

        deps = {}

        for dep in self.registry.get_deps(stage_name):

            if dep in built_outputs:

                deps[dep] = built_outputs[dep]

            else:

                deps[dep] = self.read_stage_frame(dep, date)

        builder = self.registry.get_builder(stage_name)

        frame = builder(raw, **deps)

        write_feature_frame(frame, self.stage_file(stage_name, date), backend=self.storage_backend)

        return frame



    def _refresh_stage_manifest_entry(self, manifest: dict, stage_name: str) -> None:

        







           

        stage_dates = self.stage_existing_dates(stage_name)

        columns = self.registry.stage_columns(stage_name)

        if stage_dates:

            sample = self.read_stage_frame(stage_name, stage_dates[0])

            columns = list(sample.columns)

        manifest.setdefault("stages", {})[stage_name] = {

            "code_hash": self.registry.code_hash(stage_name),

            "built_at": datetime.now().isoformat(timespec="seconds"),

            "n_days": len(stage_dates),

            "columns": columns,

        }



    def build(

        self,

        dates: Optional[Sequence[int]] = None,

        force: bool = False,

        stages: Optional[Sequence[str]] = None,

        include_all: bool = False,

    ) -> dict:

        







           

        normalized_dates = self.normalize_dates(dates=dates, include_all=include_all)

        dirty_stages = self.find_dirty_stages(

            dates=normalized_dates,

            force=force,

            stages=stages,

        )

        topo = self.registry.topo_order(include_archived=False)

        dirty_order = [stage for stage in topo if stage in dirty_stages]



        if not dirty_order:

            manifest = self.load_manifest()

            manifest["common_version"] = self.common_version

            manifest["storage_backend"] = self.storage_backend

            self.save_manifest(manifest)

            return {

                "dates": normalized_dates,

                "dirty_stages": [],

                "built_days": 0,

                "storage_backend": self.storage_backend,

            }



        for date in normalized_dates:

            log.inf(f"[FeatureStore] building date={date}, stages={','.join(dirty_order)}")

            raw = self.loader.loadDate(int(date))

            raw = raw.sort_values(META_COLS, kind="mergesort").reset_index(drop=True)

            built_outputs: Dict[str, pd.DataFrame] = {}

            for stage_name in dirty_order:

                built_outputs[stage_name] = self._build_stage_for_date(

                    stage_name=stage_name,

                    date=int(date),

                    raw=raw,

                    built_outputs=built_outputs,

                    dirty_stages=dirty_stages,

                )



        manifest = self.load_manifest()

        manifest["common_version"] = self.common_version

        manifest["storage_backend"] = self.storage_backend

        for stage_name in dirty_order:

            self._refresh_stage_manifest_entry(manifest, stage_name)

        self.save_manifest(manifest)

        return {

            "dates": normalized_dates,

            "dirty_stages": dirty_order,

            "built_days": len(normalized_dates),

            "storage_backend": self.storage_backend,

        }





def parse_dates_arg(value: Optional[str]) -> Optional[List[int]]:

                                                

    if value is None or value.strip() == "":

        return None

    return [int(token.strip()) for token in value.split(",") if token.strip()]





def parse_stages_arg(value: Optional[str]) -> Optional[List[str]]:

                                                    

    if value is None or value.strip() == "":

        return None

    return [token.strip() for token in value.split(",") if token.strip()]





def build_arg_parser() -> argparse.ArgumentParser:

                                                 

    parser = argparse.ArgumentParser(description="Feature store CLI")

    parser.add_argument("command", choices=["build", "status"], help="要执行的命令")

    parser.add_argument("--h5dir", default="data", help="原始 H5 根目录")

    parser.add_argument("--feature-dir", default=DEFAULT_FEATURE_DIR, help="特征缓存根目录")

    parser.add_argument("--all", action="store_true", help="构建全部可用交易日")

    parser.add_argument("--dates", default=None, help="逗号分隔的交易日列表，例如 20230601,20230602")

    parser.add_argument("--force", action="store_true", help="忽略脏检测，强制重建")

    parser.add_argument("--stages", default=None, help="仅重建指定 stage（自动包含全部下游）")

    return parser





def main(argv: Optional[Sequence[str]] = None) -> int:

                  

    parser = build_arg_parser()

    args = parser.parse_args(argv)

    dates = parse_dates_arg(args.dates)

    stages = parse_stages_arg(args.stages)

    store = FeatureStore(

        h5dir=args.h5dir,

        feature_dir=args.feature_dir,

    )



    if args.command == "status":

        rows = store.status_rows(dates=dates, force=args.force, stages=stages)

        for line in store.format_status_lines(rows):

            print(line)

        return 0



    if args.command == "build":

        result = store.build(

            dates=dates,

            force=args.force,

            stages=stages,

            include_all=args.all,

        )

        built_stages = ",".join(result["dirty_stages"]) if result["dirty_stages"] else "(none)"

        print(

            "[FeatureStore] build finished: "

            f"backend={result['storage_backend']}, "

            f"days={result['built_days']}, stages={built_stages}"

        )

        rows = store.status_rows(dates=dates, force=False, stages=stages)

        for line in store.format_status_lines(rows):

            print(line)

        return 0



    parser.error(f"Unknown command: {args.command}")

    return 2





if __name__ == "__main__":

    raise SystemExit(main())

