PyTorch 2.16.0, 9 forecast origins.

| Series | Model | RMSE | MAE |
|---|---|---:|---:|
| air_passengers | Seasonal naive | 41.97916 | 35.91667 |
| air_passengers | Theta | 37.04979 | 29.38901 |
| air_passengers | Holt-Winters | 24.61116 | 20.46322 |
| air_passengers | PyTorch DLinear | 35.27895 | 29.70393 |
| air_passengers | Burn DLinear | 35.27897 | 29.70395 |
| air_passengers | PyTorch N-BEATS | 39.13380 | 33.37132 |
| air_passengers | Burn N-BEATS | 38.94853 | 33.18608 |
| a10 | Seasonal naive | 3.15393 | 2.65759 |
| a10 | Theta | 2.19899 | 1.74478 |
| a10 | Holt-Winters | 2.04679 | 1.71386 |
| a10 | PyTorch DLinear | 1.91588 | 1.55539 |
| a10 | Burn DLinear | 1.91588 | 1.55539 |
| a10 | PyTorch N-BEATS | 1.88593 | 1.55681 |
| a10 | Burn N-BEATS | 1.88725 | 1.55719 |
| co2 | Seasonal naive | 1.72682 | 1.64583 |
| co2 | Theta | 0.60471 | 0.49094 |
| co2 | Holt-Winters | 0.38345 | 0.31993 |
| co2 | PyTorch DLinear | 0.51981 | 0.39687 |
| co2 | Burn DLinear | 0.51981 | 0.39687 |
| co2 | PyTorch N-BEATS | 1.53947 | 1.26614 |
| co2 | Burn N-BEATS | 1.54327 | 1.28133 |

| Model | Median fit + forecast (ms) |
|---|---:|
| Seasonal naive | 0.0007 |
| Theta | 0.3880 |
| Holt-Winters | 2.0209 |
| Burn DLinear | 8.5830 |
| PyTorch DLinear | 18.6130 |
| Burn N-BEATS | 68.0592 |
| PyTorch N-BEATS | 79.4263 |

DLinear maximum absolute Burn–PyTorch forecast difference was 1.97238e-05 at step 1 and 0.000180332 at step 100.

N-BEATS maximum absolute Burn–PyTorch forecast difference was 2.37423e-06 at step 1 and 1.85104 at step 100.
