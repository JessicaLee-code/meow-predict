import os

import pandas as pd

import tables

from tradingcalendar import Calendar

from log import log





class MeowDataLoader(object):

    def __init__(self, h5dir):

        self.h5dir = h5dir

        self.calendar = Calendar()



    def countDate(self, date):

                                                 

                                                        

        if not self.calendar.isTradingDay(date):

            raise ValueError("Not a trading day: {}".format(date))

        h5File = os.path.join(self.h5dir, "{}.h5".format(date))

        with tables.open_file(h5File, "r") as h:

            for node in h.walk_nodes("/"):

                if getattr(node, "_v_name", None) == "axis1" and hasattr(node, "shape"):

                    return int(node.shape[0])

        raise ValueError("无法从 h5 读取行数（未找到 axis1）: {}".format(h5File))



    def loadDates(self, dates):

        if len(dates) == 0:

            raise ValueError("Dates empty")

        log.inf("Loading data of {} dates from {} to {}...".format(len(dates), min(dates), max(dates)))

        return pd.concat(self.loadDate(x) for x in dates)



    def loadDate(self, date):

        if not self.calendar.isTradingDay(date):

            raise ValueError("Not a trading day: {}".format(date))

        h5File = os.path.join(self.h5dir, "{}.h5".format(date))

        df = pd.read_hdf(h5File)

        df.loc[:, "date"] = date

        precols = ["symbol", "interval", "date"]

        df = df[precols + [x for x in df.columns if x not in precols]]                     

        return df

