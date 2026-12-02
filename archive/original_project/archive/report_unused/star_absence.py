"""Thin wrapper: the analysis lives in panna/impact.py (notebook 09, section 4).

    /opt/anaconda3/bin/python3 report/star_absence.py   -> report/star_absence.csv
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from panna.impact import star_absence

R = star_absence()
print(R.to_string(index=False))
R.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "star_absence.csv"), index=False)
