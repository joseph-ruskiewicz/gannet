# Sources of the bundled series

Each file holds one value per line, oldest first. Lines starting with
`#` are comments.

| File | Series | Published in | Values taken from |
|---|---|---|---|
| `air_passengers.csv` | Monthly international airline passengers, thousands, 1949-01 to 1960-12 | Box, Jenkins and Reinsel (1976), *Time Series Analysis: Forecasting and Control*, Series G | R 4.6 `datasets::AirPassengers` |
| `co2.csv` | Monthly atmospheric CO2 at Mauna Loa, ppm, 1959-01 to 1997-12 | Keeling and Whorf (1997), Scripps Institution of Oceanography | R 4.6 `datasets::co2` |
| `sunspots.csv` | Yearly mean sunspot numbers, 1700 to 2008 | NOAA National Geophysical Data Center | statsmodels 0.14.6 `datasets.sunspots` |
| `lynx.csv` | Yearly Canadian lynx trappings, 1821 to 1934 | Campbell and Walker (1977), *JRSS A* 140, 411-431 | R 4.6 `datasets::lynx` |
| `nile.csv` | Yearly flow of the Nile at Aswan, 10^8 m^3, 1871 to 1970 | Cobb (1978), *Biometrika* 65, 243-251 | R 4.6 `datasets::Nile` |

In `co2.csv`, February to April 1964 were missing in the original record
and are linearly interpolated, as in R.

## Terms

These are short tables of published measurements that R, statsmodels,
sktime and other libraries have redistributed for years. statsmodels
marks its copies of the sunspot and Nile series as public domain. The
other three carry no stated license from their original publishers. No
formal license review has been done. Cite the original publication when
you use a series.

The Cylinder-Bell-Funnel set (Saito, 1994) is not stored here. The
crate generates it from a seed.
