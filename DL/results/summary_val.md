## Results (val, RMSE in mg/dL, n = number of seeds)

| run | n | 30 min | 60 min | 120 min | 180 min | 180 min meal-free | hypo recall | basal effect | params | train days |
|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 1 | 14.6 | 19.7 | 25.4 | 28.3 | 24.8 | 0.79 | -26.7 | 65,964 | 700 |
| linear_static | 1 | 13.4 | 19.3 | 27.5 | 29.9 | 28.4 | 0.63 | -20.4 | 0 | 700 |
| linear | 1 | 13.4 | 19.4 | 27.6 | 29.9 | 28.4 | 0.62 | -20.4 | 0 | 700 |
| persistence | 1 | 18.5 | 28.1 | 41.1 | 48.1 | 47.1 | 0.59 | +0.0 | 0 | 0 |