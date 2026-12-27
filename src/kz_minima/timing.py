"""Nominal UTC issuance schedule shared by training and serving."""

import pandas as pd

GFS_PUBLICATION_DELAY = pd.Timedelta(hours=4, minutes=30)
ISSUE_OFFSET = pd.Timedelta(hours=5, minutes=15)
IFS_PUBLICATION_DELAY = pd.Timedelta(hours=7)
OBS_DELAY = pd.Timedelta(minutes=15)
MAX_GFS_LEAD = 48
