# N-BEATS architecture experiments

Keep the original defaults. Adding a last-value baseline alone cut CO₂ RMSE
by 75.5%, but worsened airline and A10 forecasts. The configuration with
the best average relative RMSE on the three original series increased
relative RMSE by 11.4% on four additional series.

## Settings

The mask adds the numbers of the enabled switches. Zero reproduces the
original Gannet model. These switches test individual design choices seen
in the [Nixtla comparison](NIXTLA.md) within Gannet's architecture.

| Bit | Rust option | Effect |
|---:|---|---|
| 1 | `last_value` | Learn corrections to the last observation in each context. |
| 2 | `reverse` | Read newest first, preserving the order of targets. |
| 4 | `linear_first` | Skip the first ReLU in each block. |
| 8 | `random_bias` | Initialize biases uniformly using an independent stream so weights stay matched. |

For each series and seed (42–46), refit at three expanding origins and pool
the final 36 observations into one RMSE and MAE. Each fit has 36 input steps,
12 outputs, two width-32 blocks and 100 full-batch Adam steps at 0.003.
Normalization uses the training prefix only. The tables show mean RMSE across
seeds per series. Changes use the geometric mean of the ratios to mask 0
across series, so units do not affect ranking. Negative means lower error.

## Original three series

| Mask | air_passengers | a10 | co2 | RMSE change | MAE change |
|---:|---:|---:|---:|---:|---:|
| 0 | 38.3789 | 2.2614 | 2.1405 | +0.0% | +0.0% |
| 1 | 40.4414 | 2.3731 | 0.5236 | -35.3% | -36.2% |
| 2 | 37.2105 | 2.4182 | 2.2822 | +3.4% | +2.4% |
| 3 | 41.5152 | 2.4107 | 0.4711 | -36.7% | -38.1% |
| 4 | 37.6944 | 2.2298 | 1.8808 | -5.2% | -5.9% |
| 5 | 41.0054 | 2.4317 | 0.5032 | -35.4% | -36.1% |
| 6 | 38.3430 | 2.1358 | 1.9043 | -5.7% | -6.0% |
| 7 | 40.7239 | 2.4290 | 0.5063 | -35.4% | -36.0% |
| 8 | 37.9410 | 2.3675 | 2.3039 | +3.7% | +3.0% |
| 9 | 41.9858 | 2.4147 | 0.5277 | -34.0% | -35.2% |
| 10 | 39.8884 | 2.5351 | 2.2708 | +7.3% | +6.8% |
| 11 | 39.6227 | 2.3021 | 0.5316 | -36.1% | -36.6% |
| 12 | 38.2120 | 2.3159 | 2.1350 | +0.6% | -0.9% |
| 13 | 39.9235 | 2.3874 | 0.4742 | -37.6% | -38.9% |
| 14 | 39.7957 | 2.2269 | 2.1952 | +1.5% | +1.3% |
| 15 | 42.8917 | 2.3641 | 0.5081 | -34.8% | -35.4% |

Mean effect on relative RMSE across the eight paired configurations

- Last value -36.0%
- Reverse +0.8%
- Linear first -3.0%
- Random bias +2.7%

Lowest geometric mean RMSE ratio at mask 13

## Additional series

We evaluated the original model, the top combination (13), and the two
individual changes that reduced average relative RMSE (1 and 4). We kept
the same observation counts across monthly, quarterly, yearly and daily
data. This tests transfer across frequencies without retuning.

| Mask | elecequip | ausbeer | sunspots | bike_sharing | RMSE change | MAE change |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7.9557 | 13.5444 | 41.1394 | 2085.6641 | +0.0% | +0.0% |
| 1 | 10.6869 | 14.6866 | 39.5967 | 2000.0440 | +7.7% | +4.4% |
| 4 | 7.8584 | 14.3314 | 38.8113 | 2130.0076 | +0.2% | -1.3% |
| 13 | 10.6268 | 14.9354 | 43.5095 | 2064.9353 | +11.4% | +6.5% |

## Reproduce from the repository root

```sh
RAYON_NUM_THREADS=4 cargo run --release --features neural,datasets --example ablate_nbeats > /tmp/screen.csv
python3 benchmarks/neural/ablation.py /tmp/screen.csv
RAYON_NUM_THREADS=4 cargo run --release --features neural,datasets --example ablate_nbeats -- 0 13 4 1 > /tmp/validation.csv
python3 benchmarks/neural/ablation.py /tmp/validation.csv
```

[Original scores](ablation.csv) and [validation scores](validation.csv)
include per-seed errors. These are small, correlated samples. Choose options
on rolling validation windows of the target series and reserve fresh dates
for final evaluation.
