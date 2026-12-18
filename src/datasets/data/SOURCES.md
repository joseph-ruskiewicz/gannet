# Sources of the bundled series

Each of the classic series below holds one value per line, oldest first. Lines starting with
`#` are comments.

| File | Series | Published in | Values taken from |
|---|---|---|---|
| `air_passengers.csv` | Monthly international airline passengers, thousands, 1949-01 to 1960-12 | Box, Jenkins and Reinsel (1976), *Time Series Analysis: Forecasting and Control*, Series G | R 4.6 `datasets::AirPassengers` |
| `co2.csv` | Monthly atmospheric CO2 at Mauna Loa, ppm, 1959-01 to 1997-12 | Keeling and Whorf (1997), Scripps Institution of Oceanography | R 4.6 `datasets::co2` |
| `sunspots.csv` | Yearly mean sunspot numbers, 1700 to 2008 | NOAA National Geophysical Data Center | statsmodels 0.14.6 `datasets.sunspots` |
| `lynx.csv` | Yearly Canadian lynx trappings, 1821 to 1934 | Campbell and Walker (1977), *JRSS A* 140, 411-431 | R 4.6 `datasets::lynx` |
| `nile.csv` | Yearly flow of the Nile at Aswan, 10^8 m^3, 1871 to 1970 | Cobb (1978), *Biometrika* 65, 243-251 | R 4.6 `datasets::Nile` |
| `ausbeer.csv` | Quarterly Australian beer production, megalitres, 1956 Q1 to 2010 Q2 | Australian Bureau of Statistics, 8301.0.55.001 | [`fpp2::ausbeer`](https://pkg.robjhyndman.com/fpp2/reference/ausbeer.html) ([R data](https://github.com/cran/fpp2/blob/master/data/ausbeer.rda)) |

In `co2.csv`, February to April 1964 were missing in the original record
and are linearly interpolated, as in R.

## Terms

These are short tables of published measurements that R, statsmodels,
sktime and other libraries have redistributed for years. statsmodels
marks its copies of the sunspot and Nile series as public domain. The
air passenger, CO2 and lynx series carry no stated license from their original publishers. No
formal license review has been done. Cite the original publication when
you use a series.

The Cylinder-Bell-Funnel set (Saito, 1994) is not stored here. The
crate generates it from a seed.

See [UCI attribution and preparation](UCI.md) for Bike Sharing and Human Activity Recognition.

## Explicit time axes

Old Faithful uses the 272 [R faithful observations](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/faithful.html)
from [Rdatasets](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/faithful.csv).
Each eruption starts at the sum of the preceding waits, in minutes relative
to the first eruption. The second column gives duration in minutes.
The observed CO₂ loader removes the three documented interpolations in 1964
and keeps the original month offsets. See [UCI.md](UCI.md) for hourly
bike rentals and retail quantities. Run prepare_timed.py to recreate the CSVs.

## Forecasting: Principles and Practice

These loaders use the original data objects from the CRAN mirrors of
[fpp2](https://github.com/cran/fpp2/tree/master/data) and
[tsibble](https://github.com/cran/tsibble/tree/master/data). The first column
of each CSV is the target. Subsequent columns retain the source order.

| File | Original measurement and source | Range |
|---|---|---|
| [a10](https://pkg.robjhyndman.com/fpp2/reference/a10.html) | Australian Health Insurance Commission, monthly anti-diabetic subsidies in millions of AUD | July 1991 to June 2008 |
| [elecequip](https://pkg.robjhyndman.com/fpp2/reference/elecequip.html) | Eurostat, monthly working-day adjusted electrical equipment index, 2005 = 100 | January 1996 to March 2012 |
| [uschange](https://pkg.robjhyndman.com/fpp2/reference/uschange.html) | Federal Reserve Bank of St. Louis, quarterly changes in consumption, disposable income, production, savings and unemployment | 1970 Q1 to 2016 Q3 in the serialized object |
| [elecdemand](https://pkg.robjhyndman.com/fpp2/reference/elecdemand.html) | Australian Energy Market Operator and Australian Bureau of Meteorology, half-hourly demand in GW, workday indicator and temperature in °C | 2014, 48 readings per day |
| [gasoline](https://pkg.robjhyndman.com/fpp2/reference/gasoline.html) | US Energy Information Administration, weekly gasoline supplied in millions of barrels per day | February 1991 to January 2017 |
| [tourism](https://tsibble.tidyverts.org/reference/tourism.html) | Tourism Research Australia, quarterly overnight trips in thousands by state, region and purpose | 1998 Q1 to 2017 Q4 in the serialized object |

The R series have regular indices. The half-hourly start is the first
slot of 2014, with no timezone conversion. Gasoline uses 365.25 / 7 weeks
per year in R, so no integer seasonal period is assigned. The tourism
TSV groups 80 adjacent quarterly observations after three text fields.
The export checks the keys and dates before reshaping.

To regenerate, download the five named .rda files from fpp2 and tourism.rda
from tsibble into one folder. Verify them against [fpp.sha256](fpp.sha256).
From the repository root run
`Rscript --vanilla src/datasets/data/prepare_fpp.R /path/to/folder`.
The [loader benchmark](../../../benchmarks/fpp/datasets.py) compares all
numeric values to independent binary exports from the R objects.
