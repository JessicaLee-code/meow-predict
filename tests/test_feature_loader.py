                       








   



import os

import sys

import tempfile

import unittest

from pathlib import Path



sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))



import numpy as np              

import pandas as pd              



from feature_loader import FeatureLoader              

from feature_registry import META_COLS, TARGET_COL, FeatureRegistry              

from feature_store import write_feature_frame              





class _FakeRawLoader:

    



       



    def __init__(self, h5dir: str):

        self.h5dir = h5dir



    def loadDate(self, date: int) -> pd.DataFrame:

        return pd.DataFrame(

            {

                "symbol": ["000001", "000002"],

                "date": [date, date],

                "interval": [93000000, 93000000],

                "fret12": [0.12, -0.34],

            }

        )





class TestFeatureLoaderDType(unittest.TestCase):

                                                 



    def setUp(self):

        self.tempdir = tempfile.TemporaryDirectory()

        self.feature_dir = Path(self.tempdir.name)

        self.registry = FeatureRegistry()



        @self.registry.stage(

            name="demo_stage",

            deps=[],

            groups=["demo"],

            group_columns={"demo": ["feature_a", "feature_b"]},

        )

        def _demo_stage_builder(df, deps=None):

                                                

            return df



        demo_stage_dir = self.feature_dir / "demo_stage"

        demo_stage_dir.mkdir(parents=True, exist_ok=True)

        write_feature_frame(

            pd.DataFrame(

                {

                    "feature_a": np.asarray([1.25, np.nan], dtype=np.float64),

                    "feature_b": np.asarray([2.5, 3.5], dtype=np.float64),

                }

            ),

            demo_stage_dir / "20230601.parquet",

            backend="pickle_fallback",

        )



    def tearDown(self):

        self.tempdir.cleanup()



    def _make_loader(self, feature_dtype="float32"):

        return FeatureLoader(

            h5dir="dummy-data",

            feature_dir=str(self.feature_dir),

            registry=self.registry,

            loader_cls=_FakeRawLoader,

            storage_backend="pickle_fallback",

            feature_dtype=feature_dtype,

        )



    def test_default_feature_dtype_is_float32(self):

                                                  

        loader = self._make_loader()

        xdf, ydf = loader.load([20230601], groups=["demo"])



        self.assertEqual(list(xdf.columns[:3]), META_COLS)

        self.assertEqual(list(ydf.columns), META_COLS + [TARGET_COL])

        self.assertEqual(xdf["feature_a"].dtype, np.dtype("float32"))

        self.assertEqual(xdf["feature_b"].dtype, np.dtype("float32"))

        self.assertEqual(ydf[TARGET_COL].dtype, np.dtype("float32"))

        self.assertAlmostEqual(float(xdf.loc[1, "feature_a"]), 0.0, places=6)

        self.assertEqual(loader.last_load_info()["feature_dtype"], "float32")



    def test_can_force_float64_for_numeric_audit(self):

                                               

        loader = self._make_loader(feature_dtype="float64")

        xdf, _ = loader.load([20230601], groups=["demo"])

        self.assertEqual(xdf["feature_a"].dtype, np.dtype("float64"))

        self.assertEqual(xdf["feature_b"].dtype, np.dtype("float64"))

        self.assertEqual(loader.last_load_info()["feature_dtype"], "float64")



    def test_none_keeps_original_stage_dtype(self):

                                                                    

        loader = self._make_loader(feature_dtype=None)

        xdf, _ = loader.load([20230601], groups=["demo"])

        self.assertEqual(xdf["feature_a"].dtype, np.dtype("float64"))

        self.assertEqual(xdf["feature_b"].dtype, np.dtype("float64"))

        self.assertIsNone(loader.last_load_info()["feature_dtype"])



    def test_invalid_feature_dtype_rejected(self):

                                                    

        with self.assertRaises(ValueError):

            self._make_loader(feature_dtype="int64")





if __name__ == "__main__":

    unittest.main(verbosity=2)

