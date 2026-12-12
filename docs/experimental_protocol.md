# Experimental protocol

M0 uses goals only; M1 and M2 observe the same historical shots and goals.
M1's independent goal parameters make its goal predictions identical to M0 when its goal specification and priors match.
M2 uses Poisson shot intensity and Binomial conversion; the marginal goal distribution is Poisson(lambda_shots * p) for fixed parameters.
Use a direct Negative Binomial control for Gamma–Poisson misspecification.
Forecast from pre-match information only. Joint held-out likelihood is a separate diagnostic and is not a pre-match forecast conditioned on observed shots.
Audit duplicates, missing values, goals > shots, promoted-team cold starts and season completeness. Compare on common rows; document exclusions.
