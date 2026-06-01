                       







   



import os

import sys

import unittest

from dataclasses import dataclass



                                    

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))



from scheduler import _build_cost_balanced_fold_groups              





@dataclass

class DummyFold:

                                  



    fold_id: int

    train_dates: tuple

    val_dates: tuple





class TestBalancedHeavyFoldGroups(unittest.TestCase):

                                        



    def test_groups_are_cost_balanced_and_non_contiguous(self):

                                    

                                            

        folds = [

            DummyFold(

                fold_id=fold_id,

                train_dates=tuple(range(fold_id + 1)),

                val_dates=(1000 + fold_id,),

            )

            for fold_id in range(6)

        ]



        groups = _build_cost_balanced_fold_groups(

            "expanding_40d_5d",

            folds,

            n_groups=2,

        )



        self.assertEqual(len(groups), 2)



                                   

        group_fold_ids = []

        group_costs = []

        for group in groups:

            fold_ids = [meta.fold_id for meta in group.fold_metas]

            group_fold_ids.append(fold_ids)

            group_costs.append(sum(len(meta.train_dates) for meta in group.fold_metas))



                                                

        self.assertTrue(

            any(

                any((curr - prev) > 1 for prev, curr in zip(fold_ids, fold_ids[1:]))

                for fold_ids in group_fold_ids

            )

        )



                                    

        self.assertLessEqual(abs(group_costs[0] - group_costs[1]), 2)





if __name__ == "__main__":

    unittest.main(verbosity=2)

