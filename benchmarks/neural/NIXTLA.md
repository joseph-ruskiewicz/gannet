# Gannet vs Nixtla NeuralForecast

[Reproduction commands and model settings](README.md#compare-with-nixtla-neuralforecast)

Each seed has three expanding-window forecasts per series. We pool the
36 monthly errors within a seed, then average the scores across seeds.
Seed SD measures the sample standard deviation of RMSE across initializations.
The deterministic baselines appear once. Lower scores are better within a series.

Gannet DLinear had the lowest mean RMSE on a10. Holt-Winters won on the
other two series. On CO₂, Gannet N-BEATS scored worse than seasonal naïve
and had about four times Nixtla's RMSE. The implementations differ in
initialization, activation placement, input order and forecast baseline.
This experiment doesn't isolate which difference accounts for that gap.

NeuralForecast 3.4.1, PyTorch 2.16.0. Seeds 42, 43, 44, 45, 46.

| Series | Model | Mean RMSE | Seed SD | Mean MAE |
|---|---|---:|---:|---:|
| air_passengers | Seasonal naive | 41.9792 | — | 35.9167 |
| air_passengers | Theta | 37.0498 | — | 29.3890 |
| air_passengers | Holt-Winters | 24.6112 | — | 20.4632 |
| air_passengers | Burn DLinear | 35.0041 | 0.7399 | 29.2724 |
| air_passengers | Nixtla DLinear | 34.8722 | 1.3548 | 29.6332 |
| air_passengers | Burn N-BEATS | 38.3789 | 2.0588 | 33.4112 |
| air_passengers | Nixtla N-BEATS | 41.6760 | 3.4106 | 34.3489 |
| a10 | Seasonal naive | 3.1539 | — | 2.6576 |
| a10 | Theta | 2.1990 | — | 1.7448 |
| a10 | Holt-Winters | 2.0468 | — | 1.7139 |
| a10 | Burn DLinear | 1.9423 | 0.0934 | 1.6022 |
| a10 | Nixtla DLinear | 2.0296 | 0.1124 | 1.6585 |
| a10 | Burn N-BEATS | 2.2614 | 0.2927 | 1.7317 |
| a10 | Nixtla N-BEATS | 2.3349 | 0.1948 | 1.8986 |
| co2 | Seasonal naive | 1.7268 | — | 1.6458 |
| co2 | Theta | 0.6047 | — | 0.4909 |
| co2 | Holt-Winters | 0.3835 | — | 0.3199 |
| co2 | Burn DLinear | 0.5560 | 0.0290 | 0.4428 |
| co2 | Nixtla DLinear | 0.5777 | 0.0260 | 0.4765 |
| co2 | Burn N-BEATS | 2.1405 | 0.3397 | 1.8159 |
| co2 | Nixtla N-BEATS | 0.5406 | 0.0472 | 0.4234 |

| Model | Median fit + forecast (ms) | Middle 50% (ms) |
|---|---:|---:|
| Seasonal naive | 0.0007 | 0.0006–0.0012 |
| Theta | 0.3974 | 0.3655–1.2956 |
| Holt-Winters | 1.9707 | 1.7180–3.9485 |
| Burn DLinear | 8.6043 | 7.3279–16.2466 |
| Nixtla DLinear | 21.9054 | 21.0208–28.5715 |
| Burn N-BEATS | 65.9245 | 54.2410–129.2095 |
| Nixtla N-BEATS | 62.5545 | 60.8929–71.7701 |

Timings include model construction, preprocessing, 100 updates and prediction
using the published Nixtla modules in a manual training loop. The table
uses the second Rust run. The first Rust run gave identical forecasts but
median times of 18.60 ms for DLinear and 157.28 ms for N-BEATS. Nixtla
ran separately. Machine load varied enough to make speed rankings unreliable.
