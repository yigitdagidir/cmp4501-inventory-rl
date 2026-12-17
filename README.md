# Learning to Replenish a Serial Supply Chain: DQN vs PPO on `gym-invmgmt`

> **Quick links:** [Report (PDF)](report/main.pdf) | [Project website](https://yigitdagidir.github.io/cmp4501-inventory-rl/) | [Videos](#7-videos) | [Results](#6-results) | [How to run](#8-how-to-run)

CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026, course project of **Group 11**: Mete Güney, Efe Baskın, Yiğit Dağıdır. Environment: `GymInvMgmt/Serial-v0` from [gym-invmgmt](https://github.com/r2barati/gym-invmgmt) (v0.2.1).

An agent decides, every period, how much each stage of a four-stage supply chain orders from the stage above it. We train a value-based agent (DQN with n-step returns) and a policy-gradient agent (PPO), shape the reward with weights derived from a multi-criteria decision analysis (entropy + AHP), and compare both agents with classical inventory policies.

**Result.** On 100 test episodes PPO earns a profit of 985 ± 5 per episode and DQN 953 ± 3 (mean ± std over 5 seeds), against 905 for a grid-searched base-stock policy, 755 for constant ordering and 587 for random orders. The agents win mainly by buying less raw material: they stop ordering once the remaining demand is covered, which a stationary base-stock rule cannot do.

![PPO at three stages of training](videos/ppo_stages.gif)

*PPO replaying the same 30-period episode after 5%, 35% and 100% of training. More clips, with a video player, in [section 7](#7-videos).*

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Method](#2-method)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Results](#6-results)
7. [Videos](#7-videos)
8. [How to run](#8-how-to-run)
9. [Limitations and references](#9-limitations-and-references)

## 1. Environment and problem

### The supply chain

`Serial-v0` is a serial chain with one product. Goods flow from raw material through a factory and a distributor to a retailer, who sells to customers:

![Network](figures/network.png)

| Quantity | Retailer | Distributor | Factory |
|---|---|---|---|
| Initial inventory | 100 | 100 | 200 |
| Holding cost per unit and period | 0.030 | 0.020 | 0.010 |
| Price paid to the supplier per unit | 1.5 | 1.0 | 0.5 (raw material) |
| Lead time of its orders (periods) | 4 | 4 | 0 |
| Holding cost of stock in transit | 0.010 | 0.005 | 0 |

Customers pay 2.0 per unit. Demand is Poisson with mean 20 per period. Demand that cannot be served is backlogged and costs 0.1 per unit and period until it is delivered. The factory can ship at most 100 units per period and pays 0.01 per unit produced. An episode lasts $T = 30$ periods and leftover stock has no salvage value.

Within one period the environment (1) places the orders, limited by what the supplier has on hand, (2) receives the deliveries that were ordered $L$ periods ago, (3) samples demand and sells from the retailer's stock, and (4) computes the profit.

### What the agent observes

A 15-dimensional vector:

| Index | Content |
|---|---|
| 0 | customer demand of the previous period |
| 1 | backlog at the retailer |
| 2–4 | on-hand inventory at the retailer, distributor and factory |
| 5–8 | units that will arrive at the retailer in 0, 1, 2, 3 periods |
| 9–12 | units that will arrive at the distributor in 0, 1, 2, 3 periods |
| 13 | period index $t$ |
| 14 | goodwill multiplier (constant 1 in this scenario) |

The agent does not see future demand. The state is Markov: together with the pipeline entries, the inventories determine everything that will arrive.

### What the agent can do

One order quantity per supply link, three numbers per period: retailer ← distributor, distributor ← factory, factory ← raw material. The original action space is $[0, 3200]^3$. A uniformly random policy on that range loses about 30,000 per episode because almost every order is far too large, so we restrict orders to $[0, 40]$ units per link (twice the mean demand, see [section 3](#3-reward-and-penalty-design)).

### Goal

Maximize the expected profit of the whole chain over the 30 periods:

```math
\max_{\pi}\; \mathbb{E}_{\pi}\Big[\sum_{t=0}^{T-1} \text{profit}_t\Big]
```

Transfer payments between the three stages cancel at system level, so the profit of one period is

```math
\text{profit}_t = \underbrace{2.0 \cdot \text{sales}_t}_{\text{revenue}} - \underbrace{(0.5 \cdot \text{raw}_t + 0.01 \cdot \text{production}_t)}_{\text{procurement}} - \underbrace{\text{holding}_t}_{\text{on hand + in transit}} - \underbrace{0.1 \cdot \text{backlog}_t}_{\text{backlog penalty}}
```

Why this is hard: an order placed at the factory needs 8 periods to reach the customer, so the consequences of an action show up long after it was taken. The chain starts with 400 units, enough for roughly 20 of the 30 periods, and stock left at the end is worthless. A good policy has to order early enough to avoid backlog and stop early enough to avoid waste.

## 2. Method

Both agents use [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) 2.9.2. The discount factor is $\gamma = 0.99$ for both.

### 2.1 DQN with n-step returns

DQN learns an action-value function $Q_\theta(s, a)$ with a neural network (two hidden layers of 128 units) and acts greedily with respect to it. Because DQN needs a finite action set, each link can order one of five quantities, 0, 10, 20, 30 or 40 units, which gives $5^3 = 125$ joint actions.

Transitions are stored in a replay buffer (100,000 transitions) and the network is trained on mini-batches of 128 by minimizing the Huber loss $\ell$ between its prediction and a bootstrapped target:

```math
L(\theta) = \mathbb{E}_{(s_t, a_t) \sim \mathcal{D}} \Big[ \ell\big(y_t - Q_\theta(s_t, a_t)\big) \Big]
```

We use the $n$-step target with $n = 5$:

```math
y_t = \sum_{k=0}^{n-1} \gamma^{k} r_{t+k} + \gamma^{n} \max_{a'} Q_{\theta^-}(s_{t+n}, a')
```

$\theta^-$ are the weights of a target network that is copied from $\theta$ every 2,000 steps. If the episode ends within the $n$ steps, the sum stops there and nothing is bootstrapped. Learning rate $10^{-4}$ (Adam), one gradient step every 4 environment steps, first 2,000 steps collected before learning starts.

The $n$-step target was not our first choice. The standard 1-step target ($n = 1$) did not learn this task; section [5.3](#53-dqn-target-1-step-vs-n-step-vanilla-vs-double) shows why. We also implemented Double DQN ([`invrl/agents.py`](invrl/agents.py)), where the online network selects the next action and the target network evaluates it:

```math
y_t^{\text{double}} = \sum_{k=0}^{n-1} \gamma^{k} r_{t+k} + \gamma^{n}\, Q_{\theta^-}\big(s_{t+n}, \arg\max_{a'} Q_{\theta}(s_{t+n}, a')\big)
```

### 2.2 PPO

PPO learns a stochastic policy directly. The policy is a Gaussian over the three orders,

```math
\pi_\theta(a \mid s) = \mathcal{N}\big(\mu_\theta(s), \operatorname{diag}(\sigma^2)\big)
```

where $\mu_\theta$ is a network with two hidden layers of 64 units and $\log \sigma$ is a learned vector that does not depend on the state. Actions live in $[-1, 1]^3$ and are mapped linearly to $[0, 40]$ units and rounded. A second network of the same size estimates the state value $V_\phi(s)$.

After every 1,020 environment steps (34 episodes) the policy is updated for 10 epochs with mini-batches of 170 on the clipped surrogate objective

```math
L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\big( \rho_t(\theta) \hat{A}_t,\; \operatorname{clip}(\rho_t(\theta), 1-\epsilon, 1+\epsilon)\, \hat{A}_t \big) \Big], \qquad \rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
```

with $\epsilon = 0.2$. The advantage is estimated with GAE ($\lambda = 0.95$):

```math
\hat{A}_t = \sum_{l \ge 0} (\gamma \lambda)^{l}\, \delta_{t+l}, \qquad \delta_t = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)
```

The full loss adds the value error and an optional entropy bonus:

```math
L(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_v\, \mathbb{E}_t\big[(V_\phi(s_t) - \hat{R}_t)^2\big] - c_e\, \mathbb{E}_t\big[\mathcal{H}(\pi_\theta(\cdot \mid s_t))\big]
```

with $c_v = 0.5$ and $c_e = 0$ (an entropy bonus is tested in section [5.4](#54-exploration-and-action-grid)). Learning rate $3 \cdot 10^{-4}$ (Adam).

### 2.3 Hyperparameters

| Hyperparameter | DQN | PPO |
|---|---|---|
| Network (hidden layers) | 128–128, ReLU | 64–64, tanh (separate policy and value networks) |
| Learning rate (Adam) | 1e-4 | 3e-4 |
| Discount factor γ | 0.99 | 0.99 |
| Batch size | 128 | 170 |
| Data per update | 1 gradient step per 4 environment steps | 1,020 steps, 10 epochs |
| Replay buffer / learning starts | 100,000 / 2,000 steps | – |
| Target update / n-step | 2,000 steps / 5 | – |
| GAE λ / clip ε / entropy coefficient | – | 0.95 / 0.2 / 0 |
| Exploration | ε from 1.0 to 0.05 over 45,000 steps | Gaussian, initial std 1 (20 units), learned |
| Actions | 125 joint orders (5 levels per link) | continuous in [0, 40]³ |
| Training steps / seeds | 150,000 / 5 | 150,000 / 5 |

How they were chosen: PPO uses the library defaults except for the rollout length and batch size, which we set to whole episodes; it was not tuned. For DQN we ran nine short pilot runs with one seed (learning rate 1e-4, 3e-4 or 5e-4; target update every 500, 1,000 or 2,000 steps; n = 1 or 5; γ = 0.95 or 0.99; 3 or 5 order levels) and kept the simplest setting that learned reliably.

### 2.4 Design decisions shared by both agents

All of these live in [`invrl/envs.py`](invrl/envs.py) as Gymnasium wrappers; the environment itself is unchanged.

- **Bounded orders.** Orders are limited to $[0, 40]$ per link. The initial PPO policy has mean 0 in $[-1, 1]$, which corresponds to ordering 20 units, the mean demand, on every link.
- **Scaled observations.** Each entry is divided by a fixed constant (demand and pipeline by 20, inventories by 100, time by 30) so that inputs are of order 1. We use fixed constants instead of running statistics so that a saved model does not need extra normalization state.
- **The end of the horizon is a terminal state.** The environment signals the last period with `truncated=True`, and libraries then bootstrap from the value of the final observation. In this task the horizon is part of the problem and the period index is in the observation, so the value after the last period is exactly zero. We convert the flag to `terminated=True`.
- **Reward weights and scale.** See the next section.

## 3. Reward and penalty design

### 3.1 What we changed

The original reward is the profit of the period. We keep its four components but (a) weight them and (b) rescale the result:

```math
r_t = \frac{K}{c}\,\big( w_{\text{rev}}\,\text{Rev}_t - w_{\text{proc}}\,\text{Proc}_t - w_{\text{hold}}\,\text{Hold}_t - w_{\text{back}}\,\text{Back}_t \big), \qquad \sum_i w_i = 1
```

with $K = 4$ criteria and $c = 20$. Two properties follow:

- With uniform weights $w_i = 1/4$ the reward is exactly $\text{profit}_t / 20$. The plain-profit agent is therefore a special case and serves as the ablation in section [5.2](#52-reward-design-mcda-weights-vs-plain-profit).
- $K w_i$ is a multiplier on the monetary value of component $i$. A multiplier above 1 makes the agent care more about that component than its price tag says.

Dividing by $c = 20$ keeps per-step rewards around 1, which suits the default network initializations and the Huber loss.

### 3.2 Why weights at all

Profit prices a backlogged unit at 0.1 per period, 5% of the selling price. Because unmet demand is only delayed, not lost, a pure profit maximizer has little reason to keep customers from waiting, and it has every reason to run out of stock near the end of the horizon. A retailer would not accept that trade-off, because waiting customers have costs that the simulator does not model (lost goodwill, lost future sales). The weights let the decision maker state how much each component matters and make the agent optimize that trade-off instead.

### 3.3 Where the weights come from: entropy + AHP

We treat the four components as criteria of a multi-criteria decision problem and derive the weights in [`invrl/mcda.py`](invrl/mcda.py).

**Objective part: entropy weights.** We simulate 11 candidate replenishment policies (random, five constant-order policies, five base-stock policies) for 100 episodes each and build a decision matrix $X$ with one row per policy and one column per criterion ([`results/mcda_decision_matrix.csv`](results/mcda_decision_matrix.csv)). With $m = 11$ alternatives and the column-normalized entries $p$:

```math
p_{ij} = \frac{x_{ij}}{\sum_{i} x_{ij}}, \qquad e_j = -\frac{1}{\ln m} \sum_{i=1}^{m} p_{ij} \ln p_{ij}, \qquad w_j^{\text{ent}} = \frac{1 - e_j}{\sum_k (1 - e_k)}
```

A criterion on which the policies differ a lot carries more information and gets a larger weight. The backlog penalty ranges from 0.03 to 297 across the candidates, while revenue only ranges from 720 to 1,197, so entropy puts most of the weight on backlog.

**Subjective part: AHP.** We compare the criteria pairwise on Saaty's 1–9 scale from the point of view of a retail category manager (service matters most, then revenue, then procurement cost, then holding cost). The matrix is in [`configs/ahp_pairwise.yaml`](configs/ahp_pairwise.yaml):

| | Revenue | Procurement | Holding | Backlog |
|---|---|---|---|---|
| **Revenue** | 1 | 2 | 3 | 1/2 |
| **Procurement** | 1/2 | 1 | 2 | 1/3 |
| **Holding** | 1/3 | 1/2 | 1 | 1/4 |
| **Backlog** | 2 | 3 | 4 | 1 |

The weights are the normalized principal eigenvector. $\lambda_{\max} = 4.031$ gives a consistency ratio of 0.012, well below the usual 0.10 limit.

**Combination.** The final weights are the average of both, with $\alpha = 0.5$:

```math
w = \alpha w^{\text{ent}} + (1 - \alpha) w^{\text{AHP}}
```

| Criterion | Entropy | AHP | Combined $w_i$ | Multiplier $K w_i$ |
|---|---|---|---|---|
| Revenue | 0.014 | 0.277 | 0.146 | 0.58 |
| Procurement | 0.164 | 0.160 | 0.162 | 0.65 |
| Holding | 0.085 | 0.095 | 0.090 | 0.36 |
| Backlog | 0.737 | 0.467 | 0.602 | 2.41 |

![MCDA weights](figures/mcda_weights.png)

In money terms the agent now sees a unit sold as worth 1.16 instead of 2.0, a unit of raw material as costing 0.32 instead of 0.5, and a backlogged unit as costing 0.24 per period instead of 0.1. Relative to revenue, backlog is about four times more expensive than in the original reward and holding stock is cheaper.

### 3.4 What we report

The weighted reward is only used for training. Every table reports the **true profit** of the environment next to service metrics, plus the weighted return ("MCDA return") that the agents actually optimize. Section [5.2](#52-reward-design-mcda-weights-vs-plain-profit) measures what the weights cost in profit and what they buy in service.

## 4. Exploration

### 4.1 DQN: ε-greedy with a linear schedule

With probability $\varepsilon$ the agent picks one of the 125 joint actions uniformly at random, otherwise the greedy action:

```math
a_t = \begin{cases} \text{uniform random action} & \text{with probability } \varepsilon_t \\ \arg\max_a Q_\theta(s_t, a) & \text{otherwise} \end{cases}
```

$\varepsilon$ decreases linearly from 1.0 to 0.05 over the first 30% of training (45,000 steps) and then stays at 0.05:

```math
\varepsilon_t = \max\big(0.05,\; 1 - 0.95 \cdot t / 45{,}000\big)
```

Early training is therefore almost pure random search over order combinations, which fills the replay buffer with diverse inventory situations (both overstocked and empty chains). Later the agent mostly follows its own policy and the remaining 5% keeps correcting value estimates around it.

### 4.2 PPO: sampling from a Gaussian whose width is learned

PPO explores by sampling its actions from $\mathcal{N}(\mu_\theta(s), \sigma^2)$. $\sigma$ starts at 1 in normalized units, which is 20 order units, half of the action range, so early orders are spread over the whole range. $\log \sigma$ is a parameter of the policy and is updated by the same gradient as the mean: as the policy becomes more certain which orders are good, $\sigma$ shrinks on its own. There is no hand-written schedule. At evaluation time we use the mean action.

### 4.3 How exploration changes during training

![Exploration](figures/exploration.png)

**DQN (left).** ε falls from 1.0 to 0.05 during the first 45,000 steps. The greedy policy improves quickly at first, collapses between about 20,000 and 50,000 steps (profit around 340 at the lowest point), and recovers afterwards; it passes a profit of 900 after about 90,000 steps. During the collapse the greedy policy over-orders (the fill rate is 1.0 but the profit is low), and the Q-values are far too optimistic in that phase (section [5.3](#53-dqn-target-1-step-vs-n-step-vanilla-vs-double)).

**PPO (right).** The standard deviation of the orders shrinks steadily from 20 to 12.6 units without any schedule. The profit of the mean policy rises from 776 (the untrained policy, which orders 20 units on every link) to about 1,000 on the validation episodes. The policy is still fairly wide at the end of training, so the sampled actions used during training earn less than the mean action used for evaluation.

The effect of other schedules (faster and slower ε decay, an entropy bonus, a narrow initial Gaussian) is measured in section [5.4](#54-exploration-and-action-grid).

## 5. Experiments and comparisons

### 5.1 Protocol

- **Training.** 150,000 environment steps (5,000 episodes) per run and 5 random seeds for every configuration, 60 runs in total.
- **Learning curves.** Every 5,000 steps the greedy policy (no exploration) is evaluated on 20 fixed validation episodes.
- **Final evaluation.** 100 test episodes with fixed seeds, so every method faces exactly the same demand. Validation and test seeds are different from each other and from the training seeds.
- **Reported numbers.** For RL agents: the mean over the 100 test episodes is computed per seed, and tables show mean ± standard deviation across seeds. For heuristics: mean over the 100 test episodes.
- **Metrics.** Profit (true environment reward, undiscounted sum over the episode); fill rate (units sold / units demanded over the episode; backlogged demand that is delivered later counts as sold); share of periods with backlog; average on-hand inventory of the three stages; MCDA return (undiscounted sum of the weighted reward of section 3, computed with the MCDA weights for every method); steps to reach 900 (first training step at which the 3-point moving average of the validation profit reaches 900, roughly the level of the tuned base-stock policy).

Baselines ([`invrl/baselines.py`](invrl/baselines.py)):

| Baseline | Rule |
|---|---|
| Random | uniform integer orders in $[0, 40]$ on every link |
| Constant order | order the mean demand (20) on every link in every period |
| Base-stock, newsvendor levels | every stage orders up to a level $S_i$ on its inventory position; $S_i$ is the $b/(b+h_i)$ quantile of demand over $L_i + 1$ periods |
| Base-stock, tuned | same rule, $S_i$ found by grid search on 30 validation episodes, once for the MCDA objective and once for profit |

There is no fixed ordering cost in this environment, so an $(s, S)$ policy reduces to the base-stock rule ($s = S - 1$). The tuned levels are $S = (125, 145, 35)$ for the MCDA objective and $(125, 135, 35)$ for profit.

### 5.2 Reward design: MCDA weights vs plain profit

![Reward design](figures/reward_design.png)

*Solid bars: MCDA-weighted reward (ours). Light bars: plain profit reward. Mean and std across 5 seeds; the y-axes of the first two panels do not start at zero.*

<!-- TABLE:components -->
| Method | Revenue | Procurement | Holding | Backlog penalty | Profit |
|---|---|---|---|---|---|
| Base-stock (tuned, MCDA objective) | 1193.7 | 200.7 | 86.9 | 1.6 | 904.5 |
| DQN (5-step) | 1198.6 | 136.9 | 107.5 | 1.7 | 952.5 |
| PPO | 1187.3 | 106.3 | 94.6 | 1.1 | 985.2 |
| DQN, profit-only reward | 1201.8 | 186.7 | 114.5 | 2.5 | 898.1 |
| PPO, profit-only reward | 1183.6 | 105.9 | 87.9 | 2.3 | 987.5 |
<!-- /TABLE:components -->

The table shows the average money flows per episode, the figure the resulting metrics. All four variants were trained with 5 seeds.

**PPO.** The weights cost no measurable profit (985.2 ± 5.3 with MCDA weights, 987.5 ± 8.6 with plain profit) and buy service: the share of periods with backlog drops from 6.5% to 2.7% and the backlog penalty paid per episode halves (2.3 → 1.1). The agent pays for this with slightly more stock (average inventory 106 instead of 98 units).

**DQN.** The weighted reward is also the more reliable training signal. With plain profit, DQN ends at 898 ± 38 and buys far more raw material than it needs: 362 units per episode against 265 with the weighted reward (about 200 are needed on top of the initial stock). Its backlog numbers are not distinguishable between the two rewards given the spread across seeds. We did not isolate the cause of the profit gap. One difference is the size of the reward: plain-profit rewards are about 1.7 times larger per step, and section 5.3 shows that this DQN setup is sensitive to value overestimation.

The MCDA return in section [5.5](#55-all-ablations-in-one-table) is computed with the MCDA weights for all four variants, so it is comparable across them.

### 5.3 DQN target: 1-step vs n-step, vanilla vs double

![DQN targets](figures/dqn_targets.png)

With the standard 1-step target DQN does not learn this task: 466 ± 157 profit, below the random policy (587). The middle panel shows why. The predicted value of the start state keeps growing to 68, while the return the greedy policy actually achieves is about 13 (right panel). The network has drifted to a solution in which every state looks valuable. Differences between actions are small compared with these inflated values and get lost, and the greedy policy over-orders (fill rate 1.0, low profit). Only one transition in 30 is terminal, so the one place where the target contains no bootstrap term is too weak an anchor.

Double DQN reduces the overestimation (48 instead of 68) and helps (664 ± 101), but does not fix it.

With 5-step targets every sample contains five real rewards, and one sample in six reaches the end of the episode. The values still overshoot early in training (peak of 46 at 35,000 steps, which is the collapse visible in the learning curve), but then fall back and match the realized return (24.8 predicted, 24.8 realized at the end of training). The profit reaches 952.5 ± 3.4. Adding the double estimator on top of 5-step targets changes nothing measurable (948.5 ± 22.1), so we kept the simpler variant.

### 5.4 Exploration and action grid

![Ablations](figures/ablations.png)

**ε schedule (left).** All three schedules show the same temporary collapse; the faster ε decays, the earlier the agent recovers (around 45,000, 55,000 and 100,000 steps). Final profits are 967.6 ± 19.5 (decay over 5% of training), 952.5 ± 3.4 (30%, ours) and 927.0 ± 35.4 (70%). The fast schedule has the highest mean profit but more backlog (12.7% of periods against 5.4%) and a larger spread between seeds; measured by the MCDA return the agents are trained on, it is on par with ours (28.24 vs 28.30). The slow schedule is worse: with 150,000 steps, too little time is left to refine the policy once exploration is low.

**PPO policy noise (middle).** PPO is not sensitive to these settings. An entropy bonus of 0.01 keeps the policy wider (final std 16.0 instead of 12.6 units) and ends slightly lower (980.8 ± 6.2). Starting with a narrow Gaussian (std 4.5 units) is slightly better than our default (990.9 ± 2.4 vs 985.2 ± 5.3). The likely reason is the starting point: the untrained mean policy already orders the mean demand, which is a reasonable policy, so a local search around it is enough here. We kept the wide default for the main comparison because it was fixed before this ablation was run.

**Action grid (right).** Three order levels per link (27 joint actions) learn about as fast as five levels (125 actions) but end lower (928.7 ± 22.3 vs 952.5 ± 3.4): with only {0, 20, 40} the agent cannot fine-tune quantities. PPO, which is not restricted to a grid, is better than both.

### 5.5 All ablations in one table

<!-- TABLE:ablations -->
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
<!-- /TABLE:ablations -->

## 6. Results

![Learning curves](figures/learning_curves.png)

<!-- TABLE:main -->
| Method | Profit | Fill rate | Periods with backlog | Avg. inventory | MCDA return | Steps to reach 900 |
|---|---|---|---|---|---|---|
| Random | 587.2 | 0.916 | 0.512 | 276.7 | 11.80 | n/a |
| Constant (q=20) | 755.0 | 0.994 | 0.119 | 247.9 | 22.01 | n/a |
| Base-stock (newsvendor levels) | 777.0 | 0.860 | 0.623 | 77.7 | 16.75 | n/a |
| Base-stock (tuned, MCDA objective) | 904.5 | 0.993 | 0.047 | 93.9 | 26.46 | n/a |
| Base-stock (tuned, profit objective) | 905.2 | 0.988 | 0.072 | 89.9 | 26.31 | n/a |
| **DQN (5-step)** | 952.5 ± 3.4 | 0.997 ± 0.003 | 0.054 ± 0.054 | 137.9 ± 6.7 | 28.30 ± 0.27 | 92k ± 8k |
| **PPO** | 985.2 ± 5.3 | 0.988 ± 0.004 | 0.027 ± 0.006 | 105.5 ± 5.3 | 29.26 ± 0.15 | 26k ± 11k |
<!-- /TABLE:main -->

![Final comparison](figures/final_comparison.png)

- **Both agents beat every baseline on profit.** PPO earns 80.7 more per episode than the tuned base-stock policy (+8.9%), DQN 48.0 more (+5.3%). The ranking PPO > DQN > base-stock holds for every one of the 5 seeds (per-seed values in [`results/summary_main_per_seed.csv`](results/summary_main_per_seed.csv)).
- **Where the profit comes from.** Revenue is almost the same for all three (about 1,190 per episode, because nearly all demand is served; see the money-flow table in section 5.2). The difference is procurement. Serving 30 periods needs about 200 units on top of the initial stock. PPO buys 205 units of raw material per episode, DQN 265, the tuned base-stock policy 390 and the constant policy 600.
- **Service.** PPO has backlog in 2.7% of the periods, base-stock in 4.7%, DQN in 5.4% (with a large spread across seeds). PPO's fill rate (0.988) is still slightly below base-stock (0.993) and DQN (0.997): three quarters of PPO's backlog periods are among the last three periods of the episode, where it deliberately runs out of stock (7.6 units of demand are unserved at the end on average).
- **MCDA return.** On the weighted objective the order is the same: PPO 29.26, DQN 28.30, tuned base-stock 26.46.
- **Speed and stability.** PPO passes a profit of 900 after 26k ± 11k steps, DQN after 92k ± 8k. PPO's curve rises almost monotonically; DQN goes through the collapse described in section 4.3. A run of 150,000 steps took 1.5 to 2.5 minutes for PPO and 2 to 3.5 minutes for DQN (two runs in parallel on a 2-core CPU).

### What the learned policies do

![Episode traces](figures/episode_traces.png)

One test episode, replayed with the final agents of seed 0.

- The **base-stock policy** keeps every stage at its target level until the last period. It still orders 17 to 18 units of raw material in periods 22 to 29, which can no longer reach a customer in time, and it ends the episode with 71 units on hand and 148 in transit.
- Both **agents** learned what this horizon demands: build stock early, then stop. PPO places its last raw-material order in period 17 and DQN in period 21 in this episode (on average over all test episodes: period 18 and period 21). Raw material needs at least 8 periods to reach the retailer, so later orders could not be sold before the horizon ends.
- **PPO** moves its stock downstream to the retailer in the second half and ends with 4 units in the whole chain. **DQN** can only choose multiples of 10, keeps more stock at the distributor, and ends with 51 units at the retailer, which explains its higher holding cost and lower profit.

## 7. Videos

Each clip replays the same test episode (same demand) with the agent as it was after 5%, 35% and 100% of training (seed 0; the 100% clip is the final model that is evaluated in section 6). Solid bars are stock on hand, light bars stock in transit to that stage, the red bar is unmet customer demand, and the line is the cumulative profit. The label above each bar reads "on hand + in transit", and the small text below each stage is the order it placed in the previous period.

### PPO

<table>
<tr><th width="50%">GIF (plays automatically)</th><th width="50%">Video (player, can go full screen)</th></tr>
<tr>
<td><img src="videos/ppo_stages.gif" alt="PPO after 5%, 35% and 100% of training"></td>
<td><video src="https://github.com/user-attachments/assets/f640eec8-219a-4adf-aa7c-44d3b7007004" controls muted></video></td>
</tr>
</table>

<table>
<tr><th width="33%">After 5% of training</th><th width="33%">After 35% of training</th><th width="33%">After 100% of training</th></tr>
<tr>
<td><video src="https://github.com/user-attachments/assets/297773e2-24c2-4823-ad91-d716963ff32e" controls muted></video></td>
<td><video src="https://github.com/user-attachments/assets/7e56d2a9-3c8a-4b43-8338-878f3def1d82" controls muted></video></td>
<td><video src="https://github.com/user-attachments/assets/2e57355c-7b74-4f5b-871e-a2cf7c562576" controls muted></video></td>
</tr>
<tr>
<td>Profit 789. The untrained policy orders the mean demand on every link: every customer is served, but too much is bought.</td>
<td>Profit 919. The agent has learned to stop buying raw material in the second half.</td>
<td>Profit 942. Factory and distributor run empty just as the horizon ends.</td>
</tr>
</table>

### DQN

<table>
<tr><th width="50%">GIF (plays automatically)</th><th width="50%">Video (player, can go full screen)</th></tr>
<tr>
<td><img src="videos/dqn_stages.gif" alt="DQN after 5%, 35% and 100% of training"></td>
<td><video src="https://github.com/user-attachments/assets/823448e7-a33a-4df8-bfa2-5e3ffa5ad38b" controls muted></video></td>
</tr>
</table>

<table>
<tr><th width="33%">After 5% of training</th><th width="33%">After 35% of training</th><th width="33%">After 100% of training</th></tr>
<tr>
<td><video src="https://github.com/user-attachments/assets/4e02ee9b-c2db-4d52-a097-c68f2aab82e9" controls muted></video></td>
<td><video src="https://github.com/user-attachments/assets/fcce02f1-ae1c-4762-82d1-04ff2b9b71bb" controls muted></video></td>
<td><video src="https://github.com/user-attachments/assets/a536d7a6-2632-4901-9c9c-a2ef22a4e279" controls muted></video></td>
</tr>
<tr>
<td>Profit −113. The agent orders far too little, demand piles up as backlog and the fill rate is 0.49.</td>
<td>Profit 789. All demand is served, but the agent still orders more than it needs.</td>
<td>Profit 910. Orders stop in time; more stock is left at the retailer than with PPO.</td>
</tr>
</table>

PPO's early clip already looks reasonable because its untrained policy orders the mean demand; what it learns afterwards shows in the upstream stages, which it runs empty towards the end of the horizon.

The same clips are on the [project website](https://yigitdagidir.github.io/cmp4501-inventory-rl/#videos) and as files in [`videos/`](videos) (`<agent>_early.mp4`, `<agent>_middle.mp4`, `<agent>_final.mp4`, `<agent>_stages.mp4`, `<agent>_stages.gif`).

## 8. How to run

Tested with Python 3.13 on Linux, CPU only (no GPU needed). One training run takes 2 to 3 minutes on a 2-core CPU.

### Install

```bash
git clone https://github.com/yigitdagidir/cmp4501-inventory-rl.git
cd cmp4501-inventory-rl
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer is required. `requirements-lock.txt` lists the exact versions behind the reported numbers (they need Python 3.12 or newer).

`ffmpeg` must be on the PATH to render the videos.

### Train and evaluate one agent

```bash
python -m invrl.train --algo ppo --seed 0          # PPO, MCDA-weighted reward
python -m invrl.train --algo dqn --seed 0          # DQN with 5-step returns
python -m invrl.train --algo dqn --seed 0 --reward profit --exp reward_profit

python -m invrl.evaluate --model results/runs/main/ppo_s0/model_final.zip
```

A run writes its learning curve (`curve.csv`), the per-episode test results (`final_eval.csv`), a summary and the model to `results/runs/<experiment>/<algo>_s<seed>/`. To keep the repository small, trained models are committed for the main comparison only (`results/runs/main/`); curves and test results are committed for all 60 runs. `python -m invrl.train --help` lists all options (ε schedule, n-step length, order levels, entropy bonus, ...).

### Reproduce everything in this README

```bash
python -m pytest -q tests            # sanity checks (reward decomposition, spaces)
python -m invrl.mcda                 # entropy + AHP weights -> configs/reward_weights.yaml
python -m invrl.run_baselines        # heuristics, incl. base-stock grid search (~2 min)
python -m invrl.run_experiments      # all 60 training runs (1 to 1.5 hours with 2 workers)
python -m invrl.video                # videos/*.mp4, *.gif and poster images
python -m invrl.report               # figures/*.png, the tables in this README, and the copies in report/ and docs/
```

`run_experiments` skips runs that are already finished, so it can be interrupted and restarted. Use `--only main` to run just the main comparison and `--workers N` to change the parallelism.

With the same machine and library versions, a run with the same seed reproduces the stored numbers exactly (checked by re-running PPO with seed 0). Other hardware or library versions can give slightly different numbers.

### Repository layout

```
invrl/
  envs.py             wrappers: reward design, finite horizon, observation scaling, action mappings
  agents.py           Double DQN
  baselines.py        random, constant, base-stock, newsvendor levels, grid search
  mcda.py             entropy + AHP reward weights
  train.py            training entry point (DQN, Double DQN, PPO)
  evaluate.py         evaluation on fixed test episodes
  run_baselines.py    evaluates all heuristics
  run_experiments.py  runs every experiment of the README
  report.py           figures and tables
  video.py            episode videos at different training stages
configs/              AHP matrix and the resulting reward weights
results/              per-run curves, test results and models; aggregated tables
figures/  videos/     everything shown in this README
report/               the same work as a PDF report (LaTeX source, course template)
docs/                 the project website (GitHub Pages)
tests/                sanity checks
```

## 9. Limitations and references

- **One scenario.** All results are for stationary Poisson demand, one product and a 30-period horizon. We did not test seasonal or shock demand, real demand data, or the larger `MultiEchelon-v0` network.
- **End-of-horizon effect.** Part of the agents' advantage comes from knowing that the episode ends at period 30 and that leftover stock is worthless. That is correct for this environment, but a real retailer keeps operating. A stationary base-stock rule cannot use this information; a time-dependent heuristic would be a stronger baseline.
- **The weights are a judgment.** The AHP matrix is our own assessment, and the entropy weights depend on which candidate policies are in the decision matrix. Other choices give other weights and therefore other trade-offs.
- **Fill rate definition.** Backlogged demand that is delivered later counts as sold, so the fill rate only drops for demand that is still unserved at the end.
- **DQN needs care.** It only works with n-step returns, goes through a collapse during training, and its hyperparameters come from nine short pilot runs with a single seed. The n-step target has no off-policy correction, so it is biased while ε is large. PPO was run with library defaults apart from rollout length and batch size.
- **Five seeds.** Standard deviations over 5 seeds are rough estimates; differences of a few profit units between variants (for example between the PPO variants) should not be over-interpreted.

**References**

- R. Barati, Q. V. Hu, "gym-invmgmt: An Open Benchmarking Framework for Inventory Management Methods", arXiv:2605.11355, 2026. Code: https://github.com/r2barati/gym-invmgmt
- V. Mnih et al., "Human-level control through deep reinforcement learning", *Nature*, 2015.
- H. van Hasselt, A. Guez, D. Silver, "Deep Reinforcement Learning with Double Q-learning", AAAI 2016.
- R. Sutton, A. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018 (n-step returns, chapter 7).
- J. Schulman et al., "Proximal Policy Optimization Algorithms", arXiv:1707.06347, 2017.
- J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", ICLR 2016.
- A. Raffin et al., "Stable-Baselines3: Reliable Reinforcement Learning Implementations", JMLR, 2021.
- T. L. Saaty, *The Analytic Hierarchy Process*, McGraw-Hill, 1980.
- C. E. Shannon, "A Mathematical Theory of Communication", *Bell System Technical Journal*, 1948 (entropy; the entropy weight method builds on it).
