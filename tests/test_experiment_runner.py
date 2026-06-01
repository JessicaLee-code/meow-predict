                       








   



import os

import sys

import unittest



sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))



import numpy as np              



from experiment_runner import ExperimentRunner              





class _DummyLoader:

                                                 



    def __init__(self, h5dir):

        self.h5dir = h5dir





class _DummyFeatureLoader:

                                           



    def __init__(self, h5dir, feature_dir, loader_cls, feature_dtype="float32"):

        self.h5dir = h5dir

        self.feature_dir = feature_dir

        self.loader_cls = loader_cls

        self.feature_dtype = feature_dtype





class TestTargetWinsorize(unittest.TestCase):

                                       



    def _make_runner(self, config=None, ridge_alpha=2.0):

        return ExperimentRunner(

            h5dir="dummy-data",

            feature_dir="dummy-features",

            loader_cls=_DummyLoader,

            feature_loader_cls=_DummyFeatureLoader,

            target_winsorize_config=config,

            ridge_alpha=ridge_alpha,

        )



    def test_default_config_matches_project_defaults(self):

                                   

        runner = self._make_runner()

        cfg = runner.get_target_winsorize_config()

        self.assertTrue(cfg["enabled"])

        self.assertAlmostEqual(cfg["lower_quantile"], 0.01)

        self.assertAlmostEqual(cfg["upper_quantile"], 0.99)

        self.assertAlmostEqual(runner.get_ridge_alpha(), 2.0)



    def test_disabled_keeps_targets_unchanged(self):

                                

        runner = self._make_runner({"enabled": False})

        values = np.asarray([-10.0, -1.0, 0.0, 1.0, 10.0], dtype=np.float32)

        clipped, info = runner._apply_target_winsorize(values)

        self.assertIsNone(info)

        np.testing.assert_allclose(clipped, values)



    def test_enabled_clips_to_train_quantiles(self):

                                           

        runner = self._make_runner({

            "enabled": True,

            "lower_quantile": 0.2,

            "upper_quantile": 0.8,

        })

        values = np.asarray([-100.0, -1.0, 0.0, 1.0, 100.0], dtype=np.float32)

        clipped, info = runner._apply_target_winsorize(values)

        self.assertIsNotNone(info)

        self.assertAlmostEqual(info["lower_bound"], -20.8, places=5)

        self.assertAlmostEqual(info["upper_bound"], 20.8, places=5)

        np.testing.assert_allclose(

            clipped,

            np.asarray([-20.8, -1.0, 0.0, 1.0, 20.8], dtype=np.float32),

            rtol=1e-6,

            atol=1e-6,

        )



    def test_invalid_ridge_alpha_fails_fast(self):

                                                

        with self.assertRaises(ValueError):

            self._make_runner(ridge_alpha=0.0)





class TestTrainSubsample(unittest.TestCase):

                                                        



    def _make_runner(self, frac=None, seed=42):

        return ExperimentRunner(

            h5dir="dummy-data",

            feature_dir="dummy-features",

            loader_cls=_DummyLoader,

            feature_loader_cls=_DummyFeatureLoader,

            train_subsample_frac=frac,

            train_subsample_seed=seed,

        )



    def _make_xy(self, n=9000, days=30):

        import pandas as pd

        x = pd.DataFrame({"a": np.arange(n), "b": np.arange(n) * 2.0})

        y = pd.DataFrame({"date": np.arange(n) // (n // days), "fret12": np.arange(n) * 0.1})

        return x, y



    def test_normalize_disables_on_edge_values(self):

                                                              

        self.assertIsNone(self._make_runner(None).get_train_subsample_frac())

        self.assertIsNone(self._make_runner(1.0).get_train_subsample_frac())

        self.assertIsNone(self._make_runner(0.0).get_train_subsample_frac())

        self.assertIsNone(self._make_runner(-0.5).get_train_subsample_frac())

        self.assertIsNone(self._make_runner(1.5).get_train_subsample_frac())

        self.assertAlmostEqual(self._make_runner(0.33).get_train_subsample_frac(), 0.33)



    def test_tree_model_is_subsampled(self):

                                          

        runner = self._make_runner(0.33)

        x, y = self._make_xy()

        xs, ys = runner._subsample_train_rows(x, y, model_name="tree_shallow")

        self.assertEqual(len(xs), int(len(x) * 0.33))

        self.assertEqual(list(xs.index), list(ys.index))                     

        self.assertEqual(list(xs.index), sorted(xs.index))                



    def test_linear_model_keeps_full_rows(self):

                                      

        runner = self._make_runner(0.33)

        x, y = self._make_xy()

        for m in ("ridge", "elasticnet", "huber"):

            xs, ys = runner._subsample_train_rows(x, y, model_name=m)

            self.assertEqual(len(xs), len(x), f"线性 {m} 不应被采样")



    def test_reproducible_and_all_days_retained(self):

                                                     

        runner = self._make_runner(0.33, seed=42)

        x, y = self._make_xy()

        xs1, _ = runner._subsample_train_rows(x, y, model_name="histgb_shallow")

        xs2, _ = runner._subsample_train_rows(x, y, model_name="histgb_shallow")

        self.assertEqual(list(xs1.index), list(xs2.index))              

        _, ys = runner._subsample_train_rows(x, y, model_name="tree_shallow")

        self.assertEqual(set(ys["date"]), set(y["date"]))                  



    def test_disabled_frac_is_noop(self):

                                   

        runner = self._make_runner(None)

        x, y = self._make_xy()

        xs, ys = runner._subsample_train_rows(x, y, model_name="tree_shallow")

        self.assertEqual(len(xs), len(x))





if __name__ == "__main__":

    unittest.main(verbosity=2)
