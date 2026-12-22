//! Direct, univariate CPU forecasts trained on overlapping windows with Burn.
//! Enable the `neural` feature. Training uses one full batch per epoch.
//!
//! ```
//! use gannet::models::neural::{Architecture, NeuralConfig};
//! let y: Vec<_> = (0..80).map(|i| (i % 7) as f64).collect();
//! let config = NeuralConfig::new(14, 7);
//! let fit = config.fit(&y, Architecture::DLinear { kernel: 7 })?;
//! assert_eq!(fit.forecast(&y)?.len(), 7);
//! # Ok::<(), gannet::models::neural::NeuralError>(())
//! ```
use burn::{
    backend::{Autodiff, NdArray},
    module::{AutodiffModule, Module, Param},
    nn::Linear,
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Tensor, TensorData, activation::relu, backend::Backend},
};

type Cpu = NdArray<f32>;
type Train = Autodiff<Cpu>;

/// Architecture and its dimensions.
#[derive(Debug, Clone, Copy)]
pub enum Architecture {
    /// Separate trend and remainder projections. Use an odd moving average width.
    DLinear {
        /// Width of the smoothing window.
        kernel: usize,
    },
    /// Generic residual blocks with four hidden ReLU layers each.
    NBeats {
        /// Number of residual blocks.
        blocks: usize,
        /// Units per hidden layer.
        width: usize,
    },
}

/// Independent choices for generic N-BEATS. All false reproduces the original model.
#[derive(Debug, Default, Clone, Copy)]
pub struct NBeatsOptions {
    /// Add the last observed value to every forecast step.
    pub last_value: bool,
    /// Feed each context newest first. Targets remain chronological.
    pub reverse: bool,
    /// Omit the first ReLU in each block, keeping four hidden linear layers.
    pub linear_first: bool,
    /// Start biases uniformly within ±1/sqrt(fan_in) on a separate random stream.
    pub random_bias: bool,
}

/// Training parameters. Context and horizon count observations.
#[derive(Debug, Clone, Copy)]
pub struct NeuralConfig {
    /// Input window length.
    pub context: usize,
    /// Number of outputs per forecast.
    pub horizon: usize,
    /// Full passes over the training windows.
    pub epochs: usize,
    /// Adam step size.
    pub learning_rate: f64,
    /// Weight initialization seed.
    pub seed: u32,
}

/// Training and forecasting errors.
#[derive(Debug, thiserror::Error)]
pub enum NeuralError {
    #[error("context, horizon, epochs and finite learning rate must be positive")]
    /// Invalid training settings.
    InvalidConfig,
    #[error("use an odd kernel within the context, or positive block count and width")]
    /// Invalid model dimensions.
    InvalidArchitecture,
    #[error("insufficient observations for the requested window")]
    /// Too few observations.
    TooShort,
    #[error("non-finite data, scaling or model output")]
    /// Invalid numeric input or divergence.
    NonFinite,
}

/// Trained weights and the training series' normalization parameters.
#[derive(Debug)]
pub struct NeuralFit {
    network: Network<Cpu>,
    options: NBeatsOptions,
    context: usize,
    mean: f64,
    scale: f64,
}

#[derive(Module, Debug)]
enum Network<B: Backend> {
    DLinear(Decomposition<B>),
    NBeats(Vec<Block<B>>),
}

#[derive(Module, Debug)]
struct Decomposition<B: Backend> {
    trend: Linear<B>,
    remainder: Linear<B>,
    kernel: usize,
}

#[derive(Module, Debug)]
struct Block<B: Backend> {
    layers: Vec<Linear<B>>,
    forecast: Linear<B>,
    backcast: Option<Linear<B>>,
}

// Local initialization avoids resetting Burn's process-wide RNG. The benchmark
// repeats the same uniform draws in PyTorch, transposing [input, output].
struct Initializer {
    state: u32,
    bias: Option<u32>,
}
fn uniform(state: &mut u32, bound: f64) -> f32 {
    *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
    ((*state as f64 / 2147483648.0 - 1.0) * bound) as f32
}

impl Initializer {
    fn linear(&mut self, input: usize, output: usize) -> Linear<Train> {
        let bound = 1.0 / (input as f64).sqrt();
        let values: Vec<f32> = (0..input * output)
            .map(|_| uniform(&mut self.state, bound))
            .collect();
        let device = Default::default();
        Linear {
            weight: Param::from_tensor(Tensor::from_data(
                TensorData::new(values, [input, output]),
                &device,
            )),
            bias: Some(Param::from_tensor(if let Some(state) = &mut self.bias {
                let values: Vec<f32> = (0..output).map(|_| uniform(state, bound)).collect();
                Tensor::from_data(TensorData::new(values, [output]), &device)
            } else {
                Tensor::zeros([output], &device)
            })),
        }
    }
}

impl NeuralConfig {
    /// Defaults to 100 full-batch Adam steps.
    pub fn new(context: usize, horizon: usize) -> Self {
        Self {
            context,
            horizon,
            epochs: 100,
            learning_rate: 0.003,
            seed: 42,
        }
    }

    /// Train on the supplied prefix only. Reserve any evaluation data before calling.
    pub fn fit(&self, y: &[f64], architecture: Architecture) -> Result<NeuralFit, NeuralError> {
        self.fit_with_options(y, architecture, NBeatsOptions::default())
    }

    /// Fit generic N-BEATS with an explicit choice of architecture details.
    pub fn fit_nbeats(
        &self,
        y: &[f64],
        blocks: usize,
        width: usize,
        options: NBeatsOptions,
    ) -> Result<NeuralFit, NeuralError> {
        self.fit_with_options(y, Architecture::NBeats { blocks, width }, options)
    }

    fn fit_with_options(
        &self,
        y: &[f64],
        architecture: Architecture,
        options: NBeatsOptions,
    ) -> Result<NeuralFit, NeuralError> {
        let Self {
            context,
            horizon,
            epochs,
            learning_rate,
            seed,
        } = *self;
        if context == 0
            || horizon == 0
            || epochs == 0
            || !learning_rate.is_finite()
            || learning_rate <= 0.
        {
            return Err(NeuralError::InvalidConfig);
        }
        if context > y.len() || horizon > y.len() - context {
            return Err(NeuralError::TooShort);
        }
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let mut scale = (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        if scale == 0. {
            scale = 1.;
        }
        if !scale.is_finite() {
            return Err(NeuralError::NonFinite);
        }
        let data = normalize(y, mean, scale)?;
        let mut init = Initializer {
            state: seed,
            bias: options.random_bias.then_some(seed ^ 0x9e3779b9),
        };
        let mut net = match architecture {
            Architecture::DLinear { kernel } if kernel % 2 == 1 && kernel <= context => {
                Network::DLinear(Decomposition {
                    trend: init.linear(context, horizon),
                    remainder: init.linear(context, horizon),
                    kernel,
                })
            }
            Architecture::NBeats { blocks, width } if blocks > 0 && width > 0 => Network::NBeats(
                (0..blocks)
                    .map(|i| Block {
                        layers: (0..4)
                            .map(|j| init.linear(if j == 0 { context } else { width }, width))
                            .collect(),
                        forecast: init.linear(width, horizon),
                        backcast: (i + 1 < blocks).then(|| init.linear(width, context)),
                    })
                    .collect(),
            ),
            _ => return Err(NeuralError::InvalidArchitecture),
        };
        let rows = data.len() - context - horizon + 1;
        let x = net.inputs(&data[..data.len() - horizon], context, options);
        let target = matrix(
            data[context..]
                .windows(horizon)
                .flatten()
                .copied()
                .collect(),
            rows,
            horizon,
        );
        let mut optimizer = AdamConfig::new().with_epsilon(1e-8).init();
        for _ in 0..epochs {
            let loss = (net.forward(x.clone(), options) - target.clone())
                .powf_scalar(2.0)
                .mean();
            let grads = GradientsParams::from_grads(loss.backward(), &net);
            net = optimizer.step(learning_rate, net, grads);
        }
        let fit = NeuralFit {
            network: net.valid(),
            options,
            mean,
            scale,
            context,
        };
        fit.forecast(y)?;
        Ok(fit)
    }
}

fn normalize(y: &[f64], mean: f64, scale: f64) -> Result<Vec<f32>, NeuralError> {
    let values: Vec<_> = y.iter().map(|v| ((v - mean) / scale) as f32).collect();
    if values.iter().all(|v| v.is_finite()) {
        Ok(values)
    } else {
        Err(NeuralError::NonFinite)
    }
}

fn matrix<B: Backend>(values: Vec<f32>, rows: usize, cols: usize) -> Tensor<B, 2> {
    Tensor::from_data(TensorData::new(values, [rows, cols]), &Default::default())
}

impl<B: Backend> Network<B> {
    // Compute the moving average within each context, repeating endpoints.
    // Never smooth across a forecast origin into its target.
    fn inputs(
        &self,
        data: &[f32],
        context: usize,
        options: NBeatsOptions,
    ) -> (Tensor<B, 2>, Option<Tensor<B, 2>>) {
        let rows = data.len() - context + 1;
        let mut values: Vec<f32> = data.windows(context).flatten().copied().collect();
        if options.reverse {
            for window in values.chunks_exact_mut(context) {
                window.reverse();
            }
        }
        let x = matrix(values, rows, context);
        let Self::DLinear(model) = self else {
            let level = options
                .last_value
                .then(|| matrix(data[context - 1..].to_vec(), rows, 1));
            return (x, level);
        };
        let mut trend = Vec::with_capacity(rows * context);
        for w in data.windows(context) {
            for i in 0..context {
                let sum = (0..model.kernel)
                    .map(|j| w[(i + j).saturating_sub(model.kernel / 2).min(context - 1)])
                    .sum::<f32>();
                trend.push(sum / model.kernel as f32);
            }
        }
        let trend = matrix(trend, rows, context);
        (x - trend.clone(), Some(trend))
    }

    fn forward(
        &self,
        (mut x, base): (Tensor<B, 2>, Option<Tensor<B, 2>>),
        options: NBeatsOptions,
    ) -> Tensor<B, 2> {
        match self {
            Self::DLinear(m) => m.trend.forward(base.unwrap()) + m.remainder.forward(x),
            Self::NBeats(blocks) => {
                let mut total = base;
                for block in blocks {
                    let hidden = block
                        .layers
                        .iter()
                        .enumerate()
                        .fold(x.clone(), |v, (i, l)| {
                            let z = l.forward(v);
                            if i == 0 && options.linear_first {
                                z
                            } else {
                                relu(z)
                            }
                        });
                    let part = block.forecast.forward(hidden.clone());
                    total = Some(match total {
                        None => part,
                        Some(prev) => prev + part,
                    });
                    if let Some(layer) = &block.backcast {
                        x = x - layer.forward(hidden);
                    }
                }
                total.unwrap()
            }
        }
    }
}

impl NeuralFit {
    /// Forecast the trained horizon from the last context window of any history.
    pub fn forecast(&self, history: &[f64]) -> Result<Vec<f64>, NeuralError> {
        let start = history
            .len()
            .checked_sub(self.context)
            .ok_or(NeuralError::TooShort)?;
        let x = normalize(&history[start..], self.mean, self.scale)?;
        let output = self.network.forward(
            self.network.inputs(&x, self.context, self.options),
            self.options,
        );
        let values = output.into_data().to_vec::<f32>().unwrap();
        values
            .into_iter()
            .map(|v| {
                let value = self.mean + self.scale * f64::from(v);
                value
                    .is_finite()
                    .then_some(value)
                    .ok_or(NeuralError::NonFinite)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const MODELS: [Architecture; 2] = [
        Architecture::DLinear { kernel: 3 },
        Architecture::NBeats {
            blocks: 2,
            width: 16,
        },
    ];

    #[test]
    fn learns_repeating_windows_and_reuses_weights() {
        let y: Vec<_> = (0..64).map(|i| (i % 4) as f64).collect();
        for arch in MODELS {
            let mut config = NeuralConfig::new(8, 4);
            config.learning_rate = 0.01;
            let fit = config.fit(&y, arch).unwrap();
            for end in [63, 64] {
                let forecast = fit.forecast(&y[..end]).unwrap();
                assert_eq!(forecast.len(), 4);
                for (i, v) in forecast.iter().enumerate() {
                    assert!((v - y[end - 4 + i]).abs() < 0.2, "{arch:?}: {forecast:?}");
                }
            }
            assert!(fit.forecast(&y[..7]).is_err());
            assert!(fit.forecast(&[f64::NAN; 8]).is_err());
        }
    }

    #[test]
    fn reversal_keeps_the_latest_level_for_each_window() {
        let net = Network::<Cpu>::NBeats(vec![]);
        let options = NBeatsOptions {
            last_value: true,
            reverse: true,
            ..Default::default()
        };
        let (inputs, level) = net.inputs(&[1., 2., 3., 4.], 3, options);
        assert_eq!(
            inputs.into_data().to_vec::<f32>().unwrap(),
            [3., 2., 1., 4., 3., 2.]
        );
        assert_eq!(
            level.unwrap().into_data().to_vec::<f32>().unwrap(),
            [3., 4.]
        );
    }

    #[test]
    fn last_value_uses_the_forecast_history() {
        // Zero inputs and zero biases give a zero residual, even after fitting.
        let cfg = NeuralConfig {
            epochs: 2,
            ..NeuralConfig::new(4, 3)
        };
        let options = NBeatsOptions {
            last_value: true,
            reverse: true,
            ..Default::default()
        };
        let fit = cfg.fit_nbeats(&[2.; 8], 2, 8, options).unwrap();
        assert_eq!(fit.forecast(&[2.; 4]).unwrap(), [2.; 3]);
        let direct = cfg
            .fit_nbeats(
                &[2.; 8],
                2,
                8,
                NBeatsOptions {
                    last_value: false,
                    ..options
                },
            )
            .unwrap();
        let history = [0., 1., 3., 5.];
        for (a, b) in fit
            .forecast(&history)
            .unwrap()
            .iter()
            .zip(direct.forecast(&history).unwrap())
        {
            assert!((a - b - 3.).abs() < 1e-5);
        }
    }

    #[test]
    fn constant_single_window() {
        let mut config = NeuralConfig::new(4, 2);
        config.epochs = 2;
        for arch in MODELS {
            let fit = config.fit(&[7.; 6], arch).unwrap();
            assert_eq!(fit.forecast(&[7.; 4]).unwrap(), [7., 7.]);
        }
    }

    #[test]
    fn invalid_training_inputs() {
        let mut config = NeuralConfig::new(4, 2);
        assert!(config.fit(&[0.; 5], MODELS[0]).is_err());
        assert!(config.fit(&[f64::INFINITY; 6], MODELS[0]).is_err());
        assert!(
            config
                .fit(&[0.; 6], Architecture::DLinear { kernel: 2 })
                .is_err()
        );
        assert!(
            config
                .fit(
                    &[0.; 6],
                    Architecture::NBeats {
                        blocks: 0,
                        width: 1
                    }
                )
                .is_err()
        );
        config.epochs = 0;
        assert!(config.fit(&[0.; 6], MODELS[0]).is_err());
    }
}
