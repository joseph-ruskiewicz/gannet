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
