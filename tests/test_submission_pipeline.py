                       







   



import importlib.util

import os

import sys

import tempfile

import unittest



REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

sys.path.insert(0, os.path.join(REPO_ROOT, "src"))



import numpy as np              

import pandas as pd              



from feature_registry import META_COLS, TARGET_COL, _make_schema_probe_raw              

from submission_pipeline import (              

    DEFAULT_SUBMISSION_GROUPS,

    SubmissionFeaturePipeline,

    SubmissionMemberSpec,

    SubmissionModelPipeline,

    SubmissionSpec,

)





class TestSubmissionFeaturePipeline(unittest.TestCase):

                                             



    def test_feature_names_match_built_columns(self):

        raw = _make_schema_probe_raw()

        pipeline = SubmissionFeaturePipeline(groups=DEFAULT_SUBMISSION_GROUPS)

        xdf, ydf = pipeline.build_feature_frames(raw)

        self.assertEqual(list(xdf.columns[:3]), META_COLS)

        self.assertEqual(list(ydf.columns), META_COLS + [TARGET_COL])

        self.assertEqual(

            list(xdf.columns[3:]),

            pipeline.feature_names(),

        )





class TestSubmissionModelPipeline(unittest.TestCase):

                               



    def test_fit_predict_smoke(self):

        raw = _make_schema_probe_raw()

        feature_pipeline = SubmissionFeaturePipeline(groups=DEFAULT_SUBMISSION_GROUPS)

        xdf, ydf = feature_pipeline.build_feature_frames(raw)

        with tempfile.TemporaryDirectory() as tmpdir:

            model_pipeline = SubmissionModelPipeline(h5dir=tmpdir)

            model_pipeline.fit(xdf, ydf)

            pred = model_pipeline.predict(xdf)

            self.assertEqual(pred.shape[0], xdf.shape[0])

            self.assertTrue(np.isfinite(pred).all())



    def _blend_fixture(self, blend_mode):

                                                                 

        frame = _make_schema_probe_raw().iloc[:4].copy()

        frame.loc[:, "date"] = np.array([20230601, 20230601, 20230602, 20230602], dtype=int)

        frame = frame.reset_index(drop=True)

        member_a = np.array([1.0, 2.0, 10.0, 20.0], dtype=np.float32)

        member_b = np.array([2.0, 4.0, 30.0, 10.0], dtype=np.float32)

        spec = SubmissionSpec(

            members=(

                SubmissionMemberSpec("member_a", ("legacy",), "ridge"),

                SubmissionMemberSpec("member_b", ("legacy",), "ridge"),

            ),

            blend_mode=blend_mode,

        )

        return frame, {"member_a": member_a, "member_b": member_b}, spec



    def test_blend_raw_mean_is_default(self):

        




           

        self.assertEqual(SubmissionSpec().blend_mode, "raw_mean")

        frame, member_preds, spec = self._blend_fixture("raw_mean")

        with tempfile.TemporaryDirectory() as tmpdir:

            model_pipeline = SubmissionModelPipeline(h5dir=tmpdir, spec=spec)

            pred = model_pipeline._blend_member_predictions(frame, member_preds)

        expected = np.array([1.5, 3.0, 20.0, 15.0], dtype=np.float32)

        np.testing.assert_allclose(pred, expected, atol=1e-6)



    def test_fit_window_matches_fit(self):

        




           

        raw = _make_schema_probe_raw()

        feature_pipeline = SubmissionFeaturePipeline(groups=DEFAULT_SUBMISSION_GROUPS)

        xdf, ydf = feature_pipeline.build_feature_frames(raw)

        with tempfile.TemporaryDirectory() as tmpdir:

            p_fit = SubmissionModelPipeline(h5dir=tmpdir)

            p_fit.fit(xdf, ydf)

            pred_fit = p_fit.predict(xdf)



                                                       

            p_win = SubmissionModelPipeline(h5dir=tmpdir)

            p_win.fit_window({"xdf": xdf.copy(), "ydf": ydf.copy()})

            pred_win = p_win.predict(xdf)

        np.testing.assert_allclose(pred_fit, pred_win, rtol=1e-5, atol=1e-5)



    def test_predict_blends_per_day_zscore(self):

        





           

        frame, member_preds, spec = self._blend_fixture("per_day_zscore_mean")

        with tempfile.TemporaryDirectory() as tmpdir:

            model_pipeline = SubmissionModelPipeline(h5dir=tmpdir, spec=spec)

            pred = model_pipeline._blend_member_predictions(frame, member_preds)

        expected = np.array([-1.0, 1.0, 0.0, 0.0], dtype=np.float32)

        np.testing.assert_allclose(pred, expected, atol=1e-6)





def _load_meow_engine_class():

    






       

    meow_dir = os.path.join(REPO_ROOT, "meow")

    sys.path.insert(0, meow_dir)                                             

    for name in ("dl", "feat", "mdl"):

        sys.modules.pop(name, None)

    spec = importlib.util.spec_from_file_location(

        "meow_entry_for_test", os.path.join(meow_dir, "meow.py")

    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module.MeowEngine





def _meow_data_available(dates):

    data_dir = os.path.join(REPO_ROOT, "data")

    return all(os.path.exists(os.path.join(data_dir, "{}.h5".format(d))) for d in dates)





class TestMeowWindowBuild(unittest.TestCase):

                                                           



    DATES = [20230601, 20230602]



    @unittest.skipUnless(

        _meow_data_available([20230601, 20230602]),

        "缺少 data/2023060{1,2}.h5，跳过整窗构造等价性测试",

    )

    def test_streaming_build_matches_naive_concat(self):

        MeowEngine = _load_meow_engine_class()

        data_dir = os.path.join(REPO_ROOT, "data")

        engine = MeowEngine(h5dir=data_dir, cacheDir=None)

        dates = list(self.DATES)



                                         

        x_parts, y_parts = [], []

        for d in dates:

            raw = engine.dloader.loadDate(d)

            xday, yday = engine.featGenerator.genFeatures(raw)

            x_parts.append(xday.reset_index())

            y_parts.append(yday.reset_index())

        xref = pd.concat(x_parts, ignore_index=True)

        yref = pd.concat(y_parts, ignore_index=True)



        frames = engine._build_window_frames(dates)

        xdf, ydf = frames["xdf"], frames["ydf"]



                        

        self.assertEqual(len(xdf), len(xref))

        for col in ["date", "symbol", "interval"]:

            np.testing.assert_array_equal(

                xdf[col].to_numpy(), xref[col].to_numpy()

            )

                            

        feat_cols = engine.featGenerator.featureNames()

        for col in feat_cols:

            np.testing.assert_allclose(

                xdf[col].to_numpy(dtype=np.float32),

                xref[col].to_numpy(dtype=np.float32),

                rtol=0,

                atol=0,

                err_msg="特征列不一致: {}".format(col),

            )

               

        np.testing.assert_allclose(

            ydf["fret12"].to_numpy(dtype=np.float32),

            yref["fret12"].to_numpy(dtype=np.float32),

            rtol=0,

            atol=0,

        )





if __name__ == "__main__":

    unittest.main(verbosity=2)

