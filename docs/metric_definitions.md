# Optimization metrics and fixed-horizon comparisons

## Recorded optimization metrics

For a physical case, let `J_ref` denote the solver reference
objective and `J_t` the objective recorded at optimization step `t`.

- **IOG:** Initial objective minus `J_ref`.
- **Recorded COG:** Sum of `J_t - J_ref` over the recorded
  optimization trajectory.
- **FOG:** Last recorded objective minus `J_ref`.

The number of recorded optimization steps may differ between
warm starts, even when they share the same maximum-iteration
configuration.

## Fixed-horizon cumulative gap

The archived Beams2D `k200` metric extends a shorter
trajectory by holding its final objective gap constant:

    COG_200 = COG_recorded + (200 - n) * FOG

Here, `n` is the number of recorded optimization steps.

This construction was verified against all 108 archived
trajectories from the 36 matched configurations with three
warm starts each. Ninety trajectories were shorter than
200 steps and therefore required extrapolation.

The same rule was verified for all six archived `k20`
values whose trajectories ended before 20 steps.

## Interpretation and limitations

A fixed-horizon value is not evidence that the optimizer
executed that many steps. Values beyond the recorded
trajectory are extrapolations, not observed objective values.

The constant-final-gap assumption may affect rankings,
especially when the terminal gap is negative. Results
should therefore be interpreted alongside recorded COG,
FOG, actual trajectory lengths, and sensitivity to the
chosen horizon.

These checks reproduce calculations from archived data.
They do not rerun finite-element simulations or MMA.
