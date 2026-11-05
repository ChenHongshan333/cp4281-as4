# Part 2 — Learned rigid-body simulator

## 1. Model and representation

The simulator predicts the next centre-of-mass position and unwrapped angle of each dynamic object from its last two poses and the scene description. I use history length two because it is the shortest history that provides a finite-difference estimate of linear and angular velocity. This keeps the input small; longer histories were not compared in the reported experiments.

Each scene has four dynamic-object slots and up to four static-body slots for the ground, walls and ramp. Boolean masks exclude absent objects from features, predictions and losses. The scene description includes shape geometry, density, friction, restitution, mass, inertia, static poses, hinge anchors and pin locations. Current dynamic poses come from the supplied history. Future trajectories, episode seeds, quality statistics and initial dynamic velocities are not network inputs.

The network combines three groups of features:

- Current positions and orientation sine/cosine values, together with differences between consecutive poses. Positions are divided by 4 m; translation and angle differences are scaled by 0.02 m and 0.05 rad.
- Fixed scene descriptors, including directed hinge relationships and world-space pin targets.
- Geometric interaction descriptors for each dynamic body against the dynamic and static body slots: pair validity, signed separating-axis gap, proximity, normal direction, relative normal/tangential centre-of-mass velocity and relative angular velocity. These gaps describe contact geometry; for separated polygons they are not general Euclidean distances.

The resulting 564-dimensional vector enters a fully connected network with widths 564–128–128–12 and SiLU activations after the two hidden layers. It has 90,380 trainable parameters. The twelve outputs provide three pose corrections for each of four objects. Predicting rigid-body poses preserves each shape through a single translation and rotation. Particle coordinates are used for the loss and evaluation.

The network corrects the assignment's constant-motion-plus-gravity baseline. For body position x, angle θ and a frame interval of one sixtieth of a second:

$$
\begin{aligned}
\widetilde{\mathbf{x}}_{t+1}
&=2\mathbf{x}_t-\mathbf{x}_{t-1}+\mathbf{g}\Delta t^2,\\
\widetilde{\theta}_{t+1}&=2\theta_t-\theta_{t-1}.
\end{aligned}
$$

Here gravity is 10 m/s² downward. Writing a pose as q, the raw prediction is:

$$
\widehat{\mathbf{q}}_{t+1}
=\widetilde{\mathbf{q}}_{t+1}
+\operatorname{diag}(0.01\,\mathrm{m},\,0.01\,\mathrm{m},\,0.05\,\mathrm{rad})\,f_\phi(\mathbf{z}_t).
$$

Here z is the concatenated feature vector and φ contains the learned network weights. The linear output is unbounded; the diagonal factors set its scale. Angles are never wrapped. The residual formulation gives the network a free-flight starting point and lets it learn corrections for contacts and attachments.

At inference, a position-only correction also handles hinges and pins. With neural angles fixed, mass-weighted body translations enforce chosen anchor offsets: discrepancies up to 5 mm are retained, while larger discrepancies are capped at that radius along their original directions. The hinge forest and at most one pin give a small simultaneous linear solve. This operation reads only current predictions and scene descriptions. It supplies no collision response and calls no physics engine.

## 2. Training and model selection

My Part 1 dataset contains 90,000 training episodes, 5,000 validation episodes and 5,000 test episodes, each with 300 frames at 60 Hz across the seven scene types. Parameter updates use only the training split. With two history frames and one target frame, each training episode provides 298 windows. Windows are sampled uniformly with replacement from the complete training split.

The loss measures squared distances between corresponding particles under the predicted and true poses. It averages equally over particles within a body, bodies within a scene and scenes within a batch:

$$
\mathcal{L}=\frac{1}{B}\sum_{s=1}^{B}\frac{1}{D_s}
\sum_{b=1}^{D_s}\frac{1}{|P_{sb}|}\sum_{p\in P_{sb}}
\left\|R(\widehat\theta_{sb})p+\widehat{\mathbf{x}}_{sb}
-R(\theta_{sb})p-\mathbf{x}_{sb}\right\|_2^2.
$$

Here B is batch size, D is the number of dynamic bodies and P contains the Part 1 boundary and interior particles. Particle masses do not weight this loss. Local particle means and second moments compute the squared-distance average exactly without expanding every particle in each training batch. For optimization, this value is converted to square centimetres. It is computed on raw network poses; attachment correction is applied during validation and inference. E1 uses unsquared distances.

The final run used AdamW with constant learning rate 0.0003, weight decay 0.000001, gradient-norm clipping at 1 and batch size 128. Seed 4281 controlled initialization and sampling. Training ran for 30,000 optimizer updates on a TITAN V, drawing 3.84 million windows with replacement.

Every 500 updates, validation used the same 2,000 windows from the first 200 validation episodes; rollout monitoring used 32 of those episodes. All 60 checkpoints were retained, with separate best-E1 and best-ER records. Four fixed candidates were subsequently compared on the other 4,800 validation episodes, using 100,000 common single-frame windows and complete rollouts:

| Candidate | Update | Validation E1 | Validation ER (%) |
|---|---:|---:|---:|
| Earlier constant-rate run | 10,000 | 0.366666 | 12.4698 |
| Best monitored E1 | 26,000 | 0.316782 | 12.2543 |
| Best monitored ER | 21,000 | 0.378522 | 11.5963 |
| Final update | 30,000 | 0.328611 | 11.6817 |

The 30,000-update model had lower rollout error than the 26,000-update model, but less margin below the E1 threshold of one third. I selected update 26,000 and froze its weights and inference settings before test evaluation. No candidate was selected or retuned using test scores.

## 3. Own-test evaluation

Evaluation follows section 2.3 of the assignment. Body error is the mean Euclidean distance between corresponding transformed particles; scene error averages equally over dynamic bodies. All metric reductions use float64.

For E1, 20,000 episode/time pairs are drawn uniformly with replacement from the full 5,000-episode test split, using seed 4281 and input-ending frames 9–298. Each prediction receives true history. E1 is the ratio of total model error to total baseline error over those same windows, including resting objects. The baseline uses two true frames and gravity.

For ER, each of the 5,000 episodes starts with true frames 8 and 9, followed by 290 predictions through frame 299. Predictions enter the history immediately, without subsequent ground-truth correction. Each episode's mean scene error is divided by the 8 m arena width and converted to percent; ER is the median of these episode scores.

| Test quantity | Result |
|---|---:|
| E1 | 0.321452 |
| Rollout ER | 12.1937% |
| Mean one-frame model error | 0.97619 mm |
| Mean one-frame baseline error | 3.03682 mm |

The model's E1 is below one third on this own-test split, with a margin of 0.01188. These scores describe my dataset and do not establish performance or ranking on the grader's internal episodes.

![Own-test rollout particle error over time.](figures/rollout_error.png)

*Figure 1. Per-frame mean and median scene particle errors across 5,000 test rollouts. Time is measured from episode frame 0; scored predictions start at frame 10. ER separately takes the median of per-episode time means.*

![Own-test E1 and rollout ER by scene type.](figures/test_by_scene.png)

*Figure 2. Scores grouped by scene type using the same test predictions. The dotted line marks E1 equal to one third. Scene-specific ER values are medians within each type and do not average to overall ER.*

Single-frame performance is strongest on ramp and stack scenes, with E1 values 0.19144 and 0.22852. Chain, articulated and pinned scenes have E1 values 0.40400, 0.37819 and 0.39312. Chain nevertheless has the lowest grouped rollout ER, 7.7287%, while collide has the highest, 16.0205%. The two metrics therefore favour different aspects of the motion.

## 4. Runtime and limitations

The standalone submission loads its trained weights once and returns one pose per dynamic object through `Simulator.step()`. It supports batches of 1–256, receives scenes with trajectories removed, and retains no motion information between calls. Runtime dependencies are NumPy and PyTorch; the tested Linux environment used Python 3.12.3, NumPy 1.26.4 and PyTorch 2.7.1+cu126. Independent bundle checks blocked project and common physics-engine imports and tested masks, input preservation, interleaved calls and prediction feedback.

On one TITAN V with 11.77 GiB memory and one CPU thread, batch-256 calls averaged 0.03009 s for mixed scenes and 0.03386 s for four-object scenes. Each measurement used five warm-up and 50 GPU-synchronized calls, including CPU feature processing and transfers. Peak PyTorch allocated/reserved memory was 15.84/26 MiB; process GPU-memory samples reached 404 MiB. These measurements satisfy the tested one-second and 24 GB limits.

Long-horizon errors remain substantial despite the small one-frame distance. At frame 299, mean particle error is 1.67995 m and median error is 1.46416 m. Averaged over episodes, 45.70% of rollout frames have predicted floor penetration above 2 cm; this diagnostic measures the y=0 floor only. Attachment correction limits joint separation but cannot prevent floor penetration or recover the correct swing and collision dynamics. Training uses true-history single-step windows and supplies no direct penalty for errors accumulated through repeated predictions. The fixed-slot MLP also has no explicit mechanism enforcing contact response. These limitations leave rollout stability as the main weakness of the submitted model.
