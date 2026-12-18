# UCI data attribution

The data below is supplied under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

Hadi Fanaee-T (2013). [Bike Sharing](https://doi.org/10.24432/C5W894).
UCI Machine Learning Repository. Gannet retains the daily total and 11
calendar and weather features from day.csv in the [original archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip).
It drops the row ID, dates (daily starting 2011-01-01), and the two
components of the target, casual and registered. Feature codes and
normalization are unchanged.

Jorge Reyes-Ortiz, Davide Anguita, Alessandro Ghio, Luca Oneto, and Xavier Parra
(2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K).
UCI Machine Learning Repository. From the [original archive](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip)
Gannet retains one 128-sample body_acc_x window per subject and activity
in each original split, at zero-based position floor(count / 2) within
each group in source order. The loader maps activity IDs 1–6 to 0–5.

Run prepare_uci.py with the two downloaded archives in the order above
to reproduce the bundled files. The script verifies both SHA-256 digests.

The hourly Bike Sharing series retains all 17,379 rows from hour.csv as
elapsed calendar hours since 2011-01-01 00:00 and total rentals (cnt).
No missing hours are inserted.

Daqing Chen (2015). [Online Retail](https://doi.org/10.24432/C5BW33).
UCI Machine Learning Repository, CC BY 4.0. From the
[original archive](https://archive.ics.uci.edu/static/public/352/online+retail.zip),
exclude invoices starting with C and nonpositive quantities. Sum the remaining
quantities per recorded minute, measured from 2010-12-01 08:26. The output
contains only elapsed minutes and aggregate units, with no customer identifiers.
See prepare_timed.py for both conversions.
