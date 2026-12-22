# Learning how far to look ahead at a crossing

A choice at the intersection can look sensible now and implausible two frames later. Can we learn to use that future evidence without branching over every combination of future labels?

## Results

We trained on 512 simulated crossings with localization standard deviation 0.075. We scored the full distribution of all 256 paths on 512 new crossings per noise level. Total variation (TV) is half the sum of absolute differences between proposal and exact probabilities. Lower is better. The last column asks a different question, how much exact posterior mass would eight independent proposals cover on average at the higher noise level?

| Proposal | Mean TV, 0.075 | Mean TV, 0.150 | Mass in 8 draws, 0.150 |
|---|---:|---:|---:|
| Current frame only | 0.2226 | 0.3743 | 79.00% |
| Exact next frame | 0.0541 | 0.1383 | 88.82% |
| Average three future contributions | 0.0683 | 0.0808 | 90.43% |
| Learned combination | **0.0263** | **0.0708** | 90.05% |
| Joint lookahead over three frames | 0.0250 | 0.0248 | 90.41% |

The learned proposal reduces TV relative to looking one frame ahead. At training noise, its difference from the joint three-frame calculation is +0.0013 (paired 95% interval −0.0015 to +0.0042). At doubled noise the gap grows to +0.0460 (+0.0418 to +0.0504). Joint lookahead remains the stronger reference. Similar mass coverage can hide very different probability errors.

## Model and controls

- Two detections in each of nine frames, with labels fixed in frame one. The teacher uses the [demo Kalman model](../src/sbulm/inference.py) with initial velocity SD 0.6 and acceleration SD 0.08. The sum of both tracks is independent of the assignment. Their difference has twice the innovation variance of one track, which lets us score paths in batches. The tests compare the result with independent track-by-track enumeration.
- At each step compute the log odds of the two assignments using the past and present. For each of the next three frames separately, propagate both candidate Kalman states, skipping intermediate updates. Sum over both possible labelings of that future frame. Its log likelihood ratio gives one feature. Missing future features are zero.
- Use logistic regression without an intercept to combine these four features. Minimize forward KL from the exact posterior by weighting each path's negative log probability by its teacher probability. Fitted coefficients are **0.931, 0.739, 0.526, 0.034**. The averaging control uses 1 for the current frame and 1/3 for each future contribution. The joint control sums over all future assignments within the horizon, retaining correlations.
- Generating a path uses a linear number of future-frame comparisons per decision in the chosen horizon. Enumeration is reserved for training and evaluation. No wall-clock speedup has been established. Expected mass is computed exactly as $\sum_h p_h[1-(1-q_h)^8]$ for teacher $p$ and proposal $q$.
- Seeds 45100–45611 train the model. Seeds 46100–46611 provide paired noise realizations at the two test levels. The filter knows the correct noise level in both cases. Intervals use 2,000 paired scene bootstrap resamples conditional on the fitted coefficients.

This is an offline proposal for a small fixed-cardinality problem. It has no missed detections, clutter or births. These results concern agreement with a model, not biological identity accuracy. The crowded-scene sampler and WP8 holdout are untouched. A useful next test would measure importance-weight variance at equal compute on three-bubble sequences before adapting the proposal to clutter.

## Reproduce on CPU

From the repository root with the package installed, run

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_learned_proposal.py -v
python -m sbulm.learned_proposal
```

To sample without enumerating, pass an array of detection differences with shape (scenes, frames, 2).

```python
import json
from pathlib import Path
import numpy as np
from sbulm.learned_proposal import run, scenes

report = json.loads(Path("results/learned_proposal/metrics.json").read_text())
w = np.array(report["weights"]["learned"])
paths, scores, features = run(scenes(60000, 1, .075), .075,
                              weights=w, draws=8, rng=np.random.default_rng(42))
```

[Implementation](../src/sbulm/learned_proposal.py) · [Tests](../tests/test_learned_proposal.py) · [Metrics and coefficients](../results/learned_proposal/metrics.json)
