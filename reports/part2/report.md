# Part 2: Learned rigid-body simulator

## 1. Model and representation

The simulator predicts each dynamic body's next centre-of-mass position and unwrapped angle from four past poses and the scene description. I use a shared body encoder with three rounds of message passing. This lets each body combine its own motion with information about nearby bodies and attachments. In a matched 30,000-update comparison, increasing history from two to four reduced validation E1 from 0.26146 to 0.20290 on the same 20,000 windows from 200 episodes.

There are four dynamic slots and up to four static slots for the ground, walls and ramp. Masks remove absent bodies from features, messages, predictions and loss. A shared encoder maps 39 features per body to a 96-dimensional embedding. Its inputs include shape geometry and material properties, mass and inertia, current position and orientation sine/cosine, three consecutive pose differences, and pin information. Static bodies have fixed poses and zero motion differences. Positions are scaled by 4 m; motion differences by 0.02 m and 0.05 rad. Dynamic initial velocities, future trajectories, episode seeds and quality statistics are excluded.

A directed edge from a neighbour to a dynamic body contains both embeddings and 19 relation features: relative pose, contact geometry and relative velocity, hinge anchors and current hinge gap. Contact descriptors include a signed separating-axis gap, proximity, normal direction and relative normal/tangential centre velocity. For separated polygons, this gap is not a general Euclidean distance. A shared message MLP maps 211 inputs to 96 outputs. Messages are weighted by proximity, with full weight for hinges, and summed over valid neighbours. A shared update MLP combines this sum with the body's embedding through a residual update and LayerNorm. The three rounds reuse weights; static embeddings remain fixed.

A shared head outputs three corrections per dynamic body. Each MLP has one 96-unit SiLU hidden layer. The complete network has 80,451 trainable parameters. Writing a pose as q, its raw prediction is

$$
\begin{aligned}
\widetilde{\mathbf{q}}_{t+1}
&=2\mathbf{q}_t-\mathbf{q}_{t-1}
 +(0,-10\Delta t^2,0),\\
\widehat{\mathbf{q}}_{t+1}
&=\widetilde{\mathbf{q}}_{t+1}
+\operatorname{diag}(0.01\,\mathrm{m},0.01\,\mathrm{m},0.05\,\mathrm{rad})
 f_\phi(\mathcal{H}_t,\mathcal{S}),
\qquad \Delta t=1/60\,\mathrm{s}.
\end{aligned}
$$

Here H denotes pose history and S the scene description. The output is unbounded; angles are never wrapped. The output layer starts at zero, so training begins from constant motion plus gravity. Predicting poses preserves rigid shapes; particles define the loss and metrics.

Inference then corrects hinge and pin positions. With predicted angles fixed, a small simultaneous solve minimizes mass-weighted squared translations subject to chosen anchor offsets. Gaps up to 5 mm are retained; larger gap vectors are capped at 5 mm along their original directions. This position correction uses only predicted poses and scene geometry. It provides no collision response and calls no physics engine.

## 2. Training and selection

The Part 1 data contains 90,000 training, 5,000 validation and 5,000 test episodes, each with 300 frames at 60 Hz across seven scene types. Training samples uniformly with replacement from all training episodes, using input-ending frames 3 through 298. These 296 windows per episode support matched two- and four-frame experiments. Targets are the next true poses.

The loss averages particle displacement equally within each body, then equally across dynamic bodies and scenes:

$$
\mathcal{L}_r=
\frac{1}{B}\sum_{s=1}^{B}\frac{1}{D_s}
\sum_{b=1}^{D_s}\frac{1}{|P_{sb}|}\sum_{p\in P_{sb}}
\left\|
\frac{R(\widehat{\theta}_{sb})p+\widehat{\mathbf{x}}_{sb}
      -R(\theta_{sb})p-\mathbf{x}_{sb}}
     {0.01\,\mathrm{m}}
\right\|_2^r.
$$

P contains the Part 1 boundary and interior particles; particle masses do not weight the loss. The first 40,000 updates use squared distance (r = 2), computed exactly from particle moments. Later updates use ordinary distance (r = 1), computed from masked particle coordinates. This matches the distance used by E1 more closely. Both objectives use raw network poses before attachment correction; validation and inference include the correction. The change also changes gradient magnitudes, so the experiment does not isolate metric alignment from optimization effects.

AdamW uses batch size 128, weight decay 0.000001 and gradient-norm clipping at 1. The learning rate is 0.0003 through update 30,000 and 0.0001 thereafter. Initialization uses seed 4281 and training sampling seed 4282. Continuations restore optimizer moments and random-generator states. The selected checkpoint is update 47,500: 40,000 squared-distance updates followed by 7,500 ordinary-distance updates, totaling 6.08 million sampled windows.

Every 500 updates, monitoring uses 2,000 fixed windows and 32 rollouts from the first 200 validation episodes. Retained candidates also receive comparisons on 20,000 common windows and all 200 rollouts. A broader comparison uses 100,000 windows and all remaining 4,800 validation episodes:

| Objective and checkpoint | Update | Validation E1 | Validation ER (%) |
|---|---:|---:|---:|
| Squared-distance reference | 38,500 | 0.177348 | 8.9093 |
| Ordinary-distance continuation | 42,000 | 0.141151 | 8.1760 |
| Selected continuation | 47,500 | 0.132224 | 8.1767 |
| Final continuation | 50,000 | 0.129316 | 9.3577 |

These broader validation episodes had also been used in earlier development and are not an untouched holdout. I selected update 47,500 for its E1 margin below one sixth and rollout error almost equal to update 42,000. The final checkpoint had slightly lower E1 but higher ER. Weights, inference settings and evaluation code were frozen before this model's test evaluation. H4 checkpoint comparisons used validation only; its final test score was not used for further tuning.

## 3. Own-test evaluation

Body error is the mean Euclidean distance between corresponding particles transformed by predicted and true poses. Scene error averages equally over dynamic bodies. Metric reductions use float64.

E1 uses 20,000 episode/time pairs sampled uniformly with replacement from all 5,000 test episodes, seed 4281, with input-ending frames 9 through 298. Each call receives four true poses. E1 divides total model error by total baseline error on the same windows, including resting objects. The baseline always uses two true frames and gravity.

For ER, every episode begins with true frames 6 through 9 and predicts frames 10 through 299. Predictions enter the four-frame history immediately, with no subsequent true-pose correction. Each episode's mean scene error is divided by the 8 m arena width and converted to percent. ER is the median across the 5,000 episode scores.

| Test quantity | Result |
|---|---:|
| E1 | 0.132769 |
| Rollout ER | 7.9956% |
| Mean one-frame model error | 0.40320 mm |
| Mean one-frame baseline error | 3.03682 mm |

E1 is 20.34% below one sixth on this test split. The previous two-frame MLP achieved E1 0.321452 and ER 12.1937% on the same test protocol. This test split had already been evaluated for the MLP, so it is a reused own-data test. The new result reflects changes in architecture, history, training duration and objective together. These own-data scores do not establish hidden-grader performance or ranking.

![Own-test rollout particle error over time.](figures/rollout_error.png)

*Figure 1. Per-frame mean and median scene errors across 5,000 rollouts, timed from episode frame 0. Scoring starts at frame 10. ER separately uses the median of per-episode time means.*

![Own-test scores by scene type.](figures/test_by_scene.png)

*Figure 2. Scores grouped by scene type. The dotted line marks E1 = 1/6; this threshold applies to aggregate E1. Group ER values are separate medians and do not average to overall ER.*

Ramp has the lowest scene E1, 0.06502. Articulated and pinned scenes remain harder, at 0.20952 and 0.17080. Articulated also has the highest grouped ER, 11.6381%.

## 4. Runtime and limitations

The standalone Simulator declares history four, loads weights once and supports batches of 1 through 256. Calls receive scenes with trajectories removed and carry no motion information between calls. Dependencies are NumPy and PyTorch; the tested Linux environment used Python 3.12.3, NumPy 1.26.4 and PyTorch 2.7.1+cu126. Isolated checks blocked project and physics-engine imports and tested padding, input preservation, interleaved calls, batch reordering and prediction feedback. Final testing loaded the exported submission itself.

On one TITAN V with 11.77 GiB and one CPU thread, batch-256 calls averaged 0.03070 s for mixed scenes and 0.03415 s for four-body scenes. Each measurement used five warm-ups and 50 synchronized calls, including CPU feature processing and transfers. Peak allocated/reserved PyTorch memory was 28.77/48 MiB; sampled process memory reached 426 MiB. These measurements satisfy the tested one-second and 24 GB limits.

At frame 299, mean particle error is 1.75970 m and median error is 0.90256 m. Averaged over episodes, 37.22% of rollout frames have floor penetration above 2 cm; this diagnostic measures y=0 only. The final-frame mean is slightly worse than the previous MLP's 1.67995 m despite improved ER, so improvement is uneven. Attachment correction controls joint separation but cannot restore collision response or swing timing. Training uses true-history single-step windows and does not directly penalize errors accumulated through prediction feedback.
