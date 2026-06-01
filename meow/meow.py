import os

import sys

from pathlib import Path

import numpy as np

import pandas as pd



                                                   

                                         

THIS_DIR = Path(__file__).resolve().parent

SRC_DIR = THIS_DIR.parent / "src"

if str(SRC_DIR) not in sys.path:

    sys.path.append(str(SRC_DIR))



from log import log

from dl import MeowDataLoader

from feat import MeowFeatureGenerator

from mdl import MeowModel

from eval import MeowEvaluator

from tradingcalendar import Calendar





class MeowEngine(object):

    def __init__(self, h5dir, cacheDir):

        self.calendar = Calendar()

        self.h5dir = h5dir

        if not os.path.exists(h5dir):

            raise ValueError("Data directory not exists: {}".format(self.h5dir))

        if not os.path.isdir(h5dir):

            raise ValueError("Invalid data directory: {}".format(self.h5dir))

                                                

                                              

        self.cacheDir = cacheDir

        self.dloader = MeowDataLoader(h5dir=h5dir)

        self.featGenerator = MeowFeatureGenerator(cacheDir=cacheDir)

        self.model = MeowModel(cacheDir=cacheDir, h5dir=h5dir)

        self.evaluator = MeowEvaluator(cacheDir=cacheDir)



    def _build_window_frames(self, dates):

        












           



        feat_cols = self.featGenerator.featureNames()

        n_feat = len(feat_cols)

        ycol = self.featGenerator.ycol

                                       

        per_day_rows = [self.dloader.countDate(d) for d in dates]

        total = int(sum(per_day_rows))

        log.inf(

            "Preallocating window matrix: {} rows x {} feats (~{:.1f} GB)".format(

                total, n_feat, total * n_feat * 4 / 1e9

            )

        )

        xmat = np.empty((total, n_feat), dtype=np.float32)

        date_arr = np.empty(total, dtype=np.int64)

        symbol_arr = np.empty(total, dtype=np.int64)

        interval_arr = np.empty(total, dtype=np.int64)

        ymat = np.empty(total, dtype=np.float32)



        r = 0

        for date, expected in zip(dates, per_day_rows):

            rawData = self.dloader.loadDate(date)

            xday, yday = self.featGenerator.genFeatures(rawData)

                                                                              

            xday = xday.reset_index()

            yday = yday.reset_index()

            n = len(xday)

            if n != expected:

                raise ValueError(

                    "行数预读({})与实算({})不一致 @ {}".format(expected, n, date)

                )

                                          

            xmat[r:r + n, :] = xday[feat_cols].to_numpy(dtype=np.float32)

            date_arr[r:r + n] = xday["date"].to_numpy(dtype=np.int64)

            symbol_arr[r:r + n] = xday["symbol"].to_numpy(dtype=np.int64)

            interval_arr[r:r + n] = xday["interval"].to_numpy(dtype=np.int64)

            ymat[r:r + n] = yday[ycol].to_numpy(dtype=np.float32)

            r += n

            del rawData, xday, yday

        if r != total:

            raise ValueError("累计行数({})与预分配({})不一致".format(r, total))



                                                          

                                        

        xdf = pd.DataFrame(xmat, columns=feat_cols, copy=False)

        xdf["date"] = date_arr

        xdf["symbol"] = symbol_arr

        xdf["interval"] = interval_arr

        ydf = pd.DataFrame(

            {

                "date": date_arr,

                "symbol": symbol_arr,

                "interval": interval_arr,

                ycol: ymat,

            },

            copy=False,

        )

        return {"xdf": xdf, "ydf": ydf}



    def fit(self, startDate, endDate):

        dates = self.calendar.range(startDate, endDate)

        log.inf("Running model fitting...")

        frames = self._build_window_frames(dates)

                                                

        self.model.fit_window(frames)



    def predict(self, xdf):

        return self.model.predict(xdf)



    def eval(self, startDate, endDate):

        log.inf("Running model evaluation...")

        dates = self.calendar.range(startDate, endDate)

        frames = self._build_window_frames(dates)

        xdf = frames["xdf"]

        ydf = frames["ydf"]

        ydf.loc[:, "forecast"] = self.predict(xdf)

        self.evaluator.eval(ydf)





if __name__ == "__main__":

                                 

                                                 

                           

                            

    h5dir = str((THIS_DIR.parent / "data").resolve())                

    engine = MeowEngine(h5dir=h5dir, cacheDir=None)

    engine.fit(20230601, 20231130)

    engine.eval(20231201, 20231229)

