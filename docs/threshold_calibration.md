# Threshold Calibration

The thresholds in `lab_2d_decaying.yaml` are conservative placeholders for the
first vertical slice. They are intended to distinguish synthetic fixtures and
obvious failure modes only:

- nonfinite values;
- orders-of-magnitude enstrophy or energy growth;
- collapse of enstrophy toward zero.

They must be recalibrated against known-good, blow-up, die-down, under-resolved,
and corrupted lab runs before being treated as production scientific criteria.
