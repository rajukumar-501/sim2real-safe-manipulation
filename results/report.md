# Sim-to-Real Arm Validator — Results

## E3 Kinematic calibration

- **n_train**: 60
- **n_test**: 200
- **tracker_noise_mm**: 0.2
- **test_err_before_mean_mm**: 5.467801049080671
- **test_err_before_max_mm**: 11.556252463303545
- **test_err_after_mean_mm**: 0.3550381449270911
- **test_err_after_max_mm**: 0.7710635166821178
- **improvement_pct**: 93.50674719617341
- **fit_time_s**: 2.38
- **cost**: 3.3052482097570065e-06
- **nfev**: 4
- **success**: True

## E4 IK benchmark

| method              |   success_rate |   median_iters_last_attempt |   mean_attempts |   ms_per_target |
|:--------------------|---------------:|----------------------------:|----------------:|----------------:|
| single start (home) |          0.627 |                        48.5 |           1     |            46.9 |
| with 10 restarts    |          0.98  |                        50   |           2.577 |           177.6 |

![e3_calibration](e3_calibration.png)