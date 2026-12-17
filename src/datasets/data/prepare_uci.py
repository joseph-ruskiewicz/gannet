"""Regenerate the bundled UCI tables from the two original downloads.

Run python prepare_uci.py bike+sharing+dataset.zip human+activity+recognition+using+smartphones.zip
See UCI.md for attribution, source links, and changes.
"""

import csv
import datetime
import hashlib
import io
import sys
import zipfile
from pathlib import Path

OUT = Path(__file__).parent


def archive(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected archive checksum for {path}")
    return zipfile.ZipFile(io.BytesIO(data))


def bikes(path):
    with archive(
        path, "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
    ) as z:
        rows = list(csv.reader(z.read("day.csv").decode().splitlines()))
    assert (
        len(rows) == 732
        and rows[0][2:13]
        == "season yr mnth holiday weekday workingday weathersit temp atemp hum windspeed".split()
    )
    output = [
        "# Bike Sharing, H. Fanaee-T (2013), CC BY 4.0. See UCI.md.",
        "# cnt," + ",".join(rows[0][2:13]),
    ]
    for i, row in enumerate(rows[1:]):
        assert row[1] == str(datetime.date(2011, 1, 1) + datetime.timedelta(days=i))
        assert int(row[13]) + int(row[14]) == int(row[15])
        output.append(",".join([row[15], *row[2:13]]))
    (OUT / "bike_sharing.csv").write_text("\n".join(output) + "\n")


def activity(path):
    with archive(
        path, "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
    ) as outer:
        data = outer.read("UCI HAR Dataset.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for split in ("train", "test"):

            def read(field):
                return (
                    z.read(f"UCI HAR Dataset/{split}/{field}_{split}.txt")
                    .decode()
                    .splitlines()
                )

            groups = {}
            for subject, label, signal in zip(
                read("subject"),
                read("y"),
                read("Inertial Signals/body_acc_x"),
                strict=True,
            ):
                groups.setdefault((int(subject), int(label)), []).append(signal)
            assert len(groups) == (126 if split == "train" else 54)
            rows = ["# UCI HAR, Reyes-Ortiz et al. (2013), CC BY 4.0. See UCI.md."]
            for (subject, label), windows in sorted(groups.items()):
                values = windows[len(windows) // 2].split()
                assert len(values) == 128
                rows.append(" ".join([str(subject), str(label), *values]))
            (OUT / f"har_{split}.txt").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    bikes(sys.argv[1])
    activity(sys.argv[2])
