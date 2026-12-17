## Main

| Method | Profit | Fill rate | Periods with backlog | Avg. inventory | MCDA return | Steps to reach 900 |
|---|---|---|---|---|---|---|
| Random | 587.2 | 0.916 | 0.512 | 276.7 | 11.80 | n/a |
| Constant (q=20) | 755.0 | 0.994 | 0.119 | 247.9 | 22.01 | n/a |
| Base-stock (newsvendor levels) | 777.0 | 0.860 | 0.623 | 77.7 | 16.75 | n/a |
| Base-stock (tuned, MCDA objective) | 904.5 | 0.993 | 0.047 | 93.9 | 26.46 | n/a |
| Base-stock (tuned, profit objective) | 905.2 | 0.988 | 0.072 | 89.9 | 26.31 | n/a |
| **DQN (5-step)** | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 137.9 ± 6.7 | 28.30 ± 0.27 | 92k ± 8k |
| **PPO** | 985.2 ± 5.3 | 0.988 ± 0.004 | 0.027 ± 0.006 | 105.5 ± 5.3 | 29.26 ± 0.15 | 26k ± 11k |

## Components

| Method | Revenue | Procurement | Holding | Backlog penalty | Profit |
|---|---|---|---|---|---|
| Base-stock (tuned, MCDA objective) | 1193.7 | 200.7 | 86.9 | 1.6 | 904.5 |
| DQN (5-step) | 1198.6 | 136.9 | 107.5 | 1.7 | 952.5 |
| PPO | 1187.3 | 106.3 | 94.6 | 1.1 | 985.2 |
| DQN, profit-only reward | 1201.8 | 186.7 | 114.5 | 2.5 | 898.1 |
| PPO, profit-only reward | 1183.6 | 105.9 | 87.9 | 2.3 | 987.5 |

## Ablations

| Group | Variant | Seeds | Profit | Fill rate | Periods with backlog | MCDA return |
|---|---|---|---|---|---|---|
| Reward | DQN, MCDA weights (ours) | 5 | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 28.30 ± 0.27 |
| Reward | DQN, profit only | 5 | 898.1 ± 38.3 | 0.999 ± 0.001 | 0.080 ± 0.067 | 26.55 ± 1.30 |
| Reward | PPO, MCDA weights (ours) | 5 | 985.2 ± 5.3 | 0.988 ± 0.004 | 0.027 ± 0.006 | 29.26 ± 0.15 |
| Reward | PPO, profit only | 5 | 987.5 ± 8.6 | 0.984 ± 0.012 | 0.065 ± 0.019 | 29.14 ± 0.29 |
| DQN target | DQN, 1-step | 5 | 466.0 ± 157.3 | 1.000 ± 0.000 | 0.085 ± 0.159 | 14.01 ± 4.57 |
| DQN target | Double DQN, 1-step | 5 | 663.7 ± 101.3 | 0.999 ± 0.001 | 0.197 ± 0.129 | 18.90 ± 2.51 |
| DQN target | DQN, 5-step (ours) | 5 | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 28.30 ± 0.27 |
| DQN target | Double DQN, 5-step | 5 | 948.5 ± 22.1 | 0.990 ± 0.013 | 0.103 ± 0.044 | 27.89 ± 0.85 |
| Exploration | DQN, ε decay over 5% | 5 | 967.6 ± 19.5 | 0.984 ± 0.013 | 0.127 ± 0.118 | 28.24 ± 0.98 |
| Exploration | DQN, ε decay over 30% (ours) | 5 | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 28.30 ± 0.27 |
| Exploration | DQN, ε decay over 70% | 5 | 927.0 ± 35.4 | 0.997 ± 0.006 | 0.023 ± 0.016 | 27.65 ± 1.03 |
| Exploration | PPO, initial std 20, no entropy bonus (ours) | 5 | 985.2 ± 5.3 | 0.988 ± 0.004 | 0.027 ± 0.006 | 29.26 ± 0.15 |
| Exploration | PPO, entropy bonus 0.01 | 5 | 980.8 ± 6.2 | 0.983 ± 0.006 | 0.031 ± 0.007 | 29.12 ± 0.20 |
| Exploration | PPO, initial std 4.5 | 5 | 990.9 ± 2.4 | 0.991 ± 0.003 | 0.038 ± 0.012 | 29.38 ± 0.04 |
| Action grid | DQN, 3 levels (27 actions) | 5 | 928.7 ± 22.3 | 0.997 ± 0.004 | 0.050 ± 0.035 | 27.50 ± 0.68 |
| Action grid | DQN, 5 levels (125 actions, ours) | 5 | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 28.30 ± 0.27 |
