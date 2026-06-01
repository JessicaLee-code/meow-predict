import pandas as pd

from log import log



from submission_pipeline import DEFAULT_SUBMISSION_GROUPS, SubmissionFeaturePipeline





class MeowFeatureGenerator(object):

    




       



    @classmethod

    def featureNames(cls):

        




           



        return SubmissionFeaturePipeline(groups=DEFAULT_SUBMISSION_GROUPS).feature_names()



    def __init__(self, cacheDir):

        self.cacheDir = cacheDir

        self.ycol = "fret12"

        self.mcols = ["date", "symbol", "interval"]

        self.pipeline = SubmissionFeaturePipeline(groups=DEFAULT_SUBMISSION_GROUPS)



    def genFeatures(self, df):

        






           



        log.inf(

            "Generating {} formal submission features from raw data...".format(

                len(self.featureNames())

            )

        )

        xdf, ydf = self.pipeline.build_feature_frames(df, groups=DEFAULT_SUBMISSION_GROUPS)

        xdf = xdf.set_index(self.mcols)

        ydf = ydf.set_index(self.mcols)

        return xdf.fillna(0.0), ydf.fillna(0.0)

