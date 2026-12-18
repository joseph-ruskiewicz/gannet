"""Run with the UCI Bike Sharing and Online Retail ZIPs and R's faithful.csv.

Usage: python prepare_timed.py bike.zip retail.zip faithful.csv
Requires openpyxl. See UCI.md and SOURCES.md for source links.
"""
import csv
import sys
from collections import Counter
from datetime import date
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook

root = Path(__file__).parent
bike, retail, faithful = sys.argv[1:]


def save(name, rows):
    with (root / (name + ".csv")).open("w") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


with open(faithful) as f:
    elapsed = 0
    events = []
    for row in csv.DictReader(f):
        events.append((elapsed, row["eruptions"]))
        elapsed += int(row["waiting"])
    save("old_faithful", events)

with ZipFile(bike) as z:
    rows = csv.DictReader(TextIOWrapper(z.open("hour.csv")))
    start = date(2011, 1, 1)
    save("bike_sharing_hourly", (
        ((date.fromisoformat(row["dteday"]) - start).days * 24 + int(row["hr"]), row["cnt"])
        for row in rows
    ))

with ZipFile(retail) as z:
    sheet = load_workbook(BytesIO(z.read("Online Retail.xlsx")), read_only=True).active
    units = Counter()
    for invoice, _, _, quantity, time, *_ in sheet.iter_rows(min_row=2, values_only=True):
        if quantity > 0 and not str(invoice).upper().startswith("C"):
            units[time.replace(second=0, microsecond=0)] += quantity
    first = min(units)
    print(first, max(units), len(units))
    save("online_retail", ((int((t-first).total_seconds() // 60), units[t]) for t in sorted(units)))
