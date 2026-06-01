                       












   



import os

import sys

import unittest



                                                                  

_REPO_ROOT = os.path.join(os.path.dirname(__file__), "..")

sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

sys.path.insert(0, _REPO_ROOT)



import numpy as np              

import pandas as pd              



from eval_protocol import (              

    EvaluationProtocolRunner,

    BASELINE_ID,

    make_decision,

)



from experiments.p0_eval_protocol import (              

    build_daily_specs,

    RIDGE_SPECS,

)





def _decision_baseline():

                           

    return {

        "protocol_corr_mean": 0.050,

        "protocol_stability_score": 0.040,

        "protocol_daily_ic_mean": 0.020,

        "short_corr_mean": 0.050, "short_corr_min": 0.020,

        "long_corr_mean": 0.050, "long_corr_min": 0.020,

        "expanding_corr_mean": 0.050, "expanding_corr_min": 0.020,

    }





def _good_candidate():

                                                  

    return {

        "protocol_corr_mean": 0.056,

        "protocol_stability_score": 0.045,

        "protocol_daily_ic_mean": 0.022,

        "short_corr_mean": 0.056, "short_corr_min": 0.022,

        "long_corr_mean": 0.052, "long_corr_min": 0.022,

        "expanding_corr_mean": 0.056, "expanding_corr_min": 0.022,

    }





def _psum_row(eid, corr_mean, daily_mean, daily_std,

              stability=None, corr_min=None):

                                                             

    return {

        "experiment_id": eid,

        "rolling_corr_mean": corr_mean,

        "rolling_corr_std": 0.01,

        "rolling_corr_min": corr_min if corr_min is not None else corr_mean - 0.02,

        "rolling_corr_median": corr_mean,

        "stability_score": stability if stability is not None else corr_mean - 0.01,

        "positive_fold_rate": 1.0,

        "n_folds": 10,

        "rolling_mse_mean": 1.0,

        "rolling_r2_mean": 0.01,

        "daily_corr_mean": daily_mean,

        "daily_corr_std": daily_std,

        "model_type": "ridge",

        "feature_set": "x",

        "target_type": "raw",

    }





class TestLeaderboardDailyIC(unittest.TestCase):

                                                   



    def _build(self):

        short = pd.DataFrame([

            _psum_row(BASELINE_ID, 0.050, 0.020, 0.040),

            _psum_row("CAND", 0.060, 0.025, 0.040),

        ])

        exp = pd.DataFrame([

            _psum_row(BASELINE_ID, 0.050, 0.020, 0.040),

            _psum_row("CAND", 0.060, 0.030, 0.050),

        ])

        return EvaluationProtocolRunner(None).build_leaderboard(

            {"short_8d_2d": short, "expanding_40d_5d": exp},

            baseline_id=BASELINE_ID,

        )



    def test_protocol_daily_ic_columns_present(self):

        lb = self._build()

        self.assertIn("protocol_daily_ic_mean", lb.columns)

        self.assertIn("protocol_daily_ic_ir", lb.columns)



    def test_per_profile_daily_ic_columns_present(self):

        lb = self._build()

        self.assertIn("short_daily_corr_mean", lb.columns)

        self.assertIn("expanding_daily_ic_ir", lb.columns)



    def test_daily_ic_ir_value(self):

        lb = self._build()

        cand = lb[lb["experiment_id"] == "CAND"].iloc[0]

                                                                     

        self.assertAlmostEqual(float(cand["short_daily_ic_ir"]), 0.025 / 0.040, places=6)

                                          

        self.assertAlmostEqual(float(cand["expanding_daily_ic_ir"]), 0.030 / 0.050, places=6)





class TestMakeDecision(unittest.TestCase):

                                               



    def test_reject_below_floor(self):

                                             

        row = _good_candidate()

        row["protocol_corr_mean"] = 0.051

        decision, _ = make_decision(row, _decision_baseline())

        self.assertEqual(decision, "reject")



    def test_review_at_boundary(self):

                                                               

        row = _good_candidate()

        row["protocol_corr_mean"] = 0.054

        decision, _ = make_decision(row, _decision_baseline())

        self.assertEqual(decision, "review")



    def test_missing_expanding_cannot_promote(self):

                                                       

        row = _good_candidate()

        del row["expanding_corr_mean"]

        del row["expanding_corr_min"]

        decision, _ = make_decision(row, _decision_baseline())

        self.assertNotEqual(decision, "promote")

        self.assertEqual(decision, "review")



    def test_strong_negative_fold_cannot_promote(self):

                                                     

        row = _good_candidate()

        row["short_corr_min"] = -0.02

        decision, _ = make_decision(row, _decision_baseline())

        self.assertNotEqual(decision, "promote")



    def test_promote_happy_path(self):

                            

        decision, _ = make_decision(_good_candidate(), _decision_baseline())

        self.assertEqual(decision, "promote")





class TestBuildDailySpecs(unittest.TestCase):

                                              



    def test_default_falls_back_to_ridge(self):

                                               

        specs = build_daily_specs(None, BASELINE_ID)

        self.assertEqual(

            [s["experiment_id"] for s in specs],

            [s["experiment_id"] for s in RIDGE_SPECS],

        )



    def test_candidates_include_baseline_first(self):

                                             

        specs = build_daily_specs(

            ["O1_R02_plus_ofi_raw", "O2_R02_plus_ofi_dynamic"], BASELINE_ID

        )

        ids = [s["experiment_id"] for s in specs]

        self.assertEqual(ids[0], BASELINE_ID)

        self.assertEqual(

            ids, [BASELINE_ID, "O1_R02_plus_ofi_raw", "O2_R02_plus_ofi_dynamic"]

        )



    def test_baseline_not_duplicated(self):

                              

        specs = build_daily_specs([BASELINE_ID, "O1_R02_plus_ofi_raw"], BASELINE_ID)

        ids = [s["experiment_id"] for s in specs]

        self.assertEqual(ids, [BASELINE_ID, "O1_R02_plus_ofi_raw"])



    def test_unknown_id_raises(self):

                           

        with self.assertRaises(ValueError):

            build_daily_specs(["NOT_A_REAL_SPEC"], BASELINE_ID)





if __name__ == "__main__":

    unittest.main(verbosity=2)

