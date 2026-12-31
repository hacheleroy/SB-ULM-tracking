# Does the delay between orthogonal views change identity recovery?

Prospective flow-phantom study. The [timing plan](../results/long_bridge/rca_pairs.csv) is a randomized design in microseconds, not a scanner program. No paired RCA acquisition or independent optical tracks have been collected here.

## Primary comparison

Compare the per-crossing Brier score for the correct routing of two bubbles at 0.25 and 4 ms, averaged over both firing orders. A binary score is the squared error for the probability of crossing versus turning back. A prediction of 0.5 scores 0.25. Predefine a second binary outcome for physically leaving the acoustic slab versus remaining inside with an undetected echo. Report ambiguous optical labels and acquisition failures separately. The two outcomes require different denominators.

## Bench and reference

1. Start with a stationary wire or bead at known 3D positions. Characterize receive phase, polarity, position bias and the joint point response of the two views across the field. Repeat after each run. Measure the actual timing of both triggers on the same clock as the cameras. Keep an independent static reflector in view where feasible.
2. Use a transparent flow phantom with two channels whose projections cross at different elevations. Include a trajectory that exits the acoustic slab inside the optical field. Avoid a geometry where channel membership alone reveals identity to the tracker. Vary the direction of flow across runs. Keep the channel map and optical tracks out of inference.
3. Record two calibrated optical views and both ultrasound triggers. Register using fixed fiducials, then check on separate moving targets. Interpolate optical positions at each actual firing time. Propagate timing uncertainty via speed times timing error. Require the combined reference uncertainty to be smaller than one quarter of the separation used for a labelled pair. Archive uncertain cases separately. A disappearing optical signal alone does not establish physical destruction.
4. Adjust density by optical occupancy. Use empty and single-bubble bursts first. Then target two visible bubbles within the ambiguity region. Separate single, paired and higher occupancy cases using optics alone. Include multiple flow speeds. Confirm the same identities remain in the optical field across a burst. Score missed acoustic detections explicitly.

## Timing plan

The proposed elementary pair consists of row transmit with column receive and column transmit with row receive. RC means row transmit first. CR reverses the order. Save uncombined channel data and per-shot timestamps. Keep waveform, gain and focusing fixed across delay arms. Check pulse duration, two-way travel time, time to switch and acquisition limits on the actual platform before adopting this timing. If 250 microseconds cannot be achieved, document the attainable minimum and regenerate the plan before collection.

| Parameter | Planned value |
|---|---|
| Inter-event delays | 0.25, 0.5, 1, 2, 4 and 8 ms |
| Time between first events | 20 ms, no intervening pulses inside a pair |
| Burst | 13 consecutive pairs at one delay and order |
| Block | All 12 combinations in a random order |
| Planning run | 10 blocks, 120 bursts, 1,560 pairs, 31.2 s excluding overhead |

The plan keeps the sampling interval of the trajectory and the number of emissions constant across delays. Use separate runs for optical registration, phase fitting, model choice and blinded evaluation. A burst spans 240 ms between first events. Verify that the selected flow speed and field of view permit following one crossing. If a shorter span is required, redesign every arm together. The ten blocks are a pilot allocation. Estimate variance between runs before fixing replication for the primary comparison.

## Analysis

- For a reference target, form normalized complex cross-correlation at each lag and record magnitude, phase and real component. Learn a phase correction using independent calibration runs, with no optical identities at inference. Evaluate frozen correction, zero correction and unit-coherence assumption. Compare unpaired bursts and matched single-view measurements.
- For crossings, run the same detector and motion prior at each delay. Use the same uncertain observation model for each order, with measured timestamps. Report uncorrected and motion-compensated scores. Include an optical motion compensation diagnostic only as an oracle. Compare to a tracker using amplitudes alone.
- Report Brier, routing accuracy, coverage and abstentions by delay, orientation, speed and optical occupancy. A classifier forced to abstain assigns equal probabilities in the primary score. Report the paired delay contrast within randomized blocks, with uncertainty clustered by independent flow run. Avoid treating adjacent frames as independent trials.
- Archive run ID, probe geometry, TX and RX orientation, times, sampling and carrier frequencies, transmit waveform, gains, phase reference, beamforming settings, flow setting, registration covariance, optical identity and visibility, and all exclusion flags.

## Why these delays?

[Measured matrix results](../results/long_bridge/rca_delays.json) show rapid, tube-dependent loss of complex coherence. This motivates the design. Split receive groups from a matrix transmitting a common waveform cannot reproduce the two transmit fields of an RCA probe. The matrix correlation is an ensemble statistic and cannot be substituted for the single-bubble amplitude correlation in the [ideal RCA model](../results/long_bridge/rca_pair.json).

For published RCA acquisition context see [Wu et al., IEEE Transactions on Biomedical Engineering 73, 1112–1123 (2026)](https://doi.org/10.1109/TBME.2025.3598693). The two-event timing comparison proposed here is a separate phantom experiment.
