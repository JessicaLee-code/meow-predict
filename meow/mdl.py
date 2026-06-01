from pathlib import Path



import numpy as np



from experiment_runner import DEFAULT_TARGET_WINSORIZE

from log import log

from submission_pipeline import SubmissionModelPipeline, SubmissionSpec





class MeowModel(object):

    








       



    def __init__(self, cacheDir, h5dir):

        self.cacheDir = cacheDir

                               

                                            

                                                               

                                       

        unused_feature_dir = str(

            Path(h5dir).resolve().parent / "__meow_submission_no_cache__"

        )

        self.runtime = SubmissionModelPipeline(

            h5dir=h5dir,

            feature_dir=unused_feature_dir,

            spec=SubmissionSpec(),

            target_winsorize_config=DEFAULT_TARGET_WINSORIZE,

        )



    def fit(self, xdf, ydf):

        




           



        self.runtime.fit(xdf, ydf)

        log.inf("Done fitting formal submission model")



    def fit_window(self, frames):

        


           



        self.runtime.fit_window(frames)

        log.inf("Done fitting formal submission model")



    def predict(self, xdf):

        





           



        return np.asarray(self.runtime.predict(xdf), dtype=np.float32)

