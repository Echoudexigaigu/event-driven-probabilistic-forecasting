# Study protocol

1. Problem & hypothesis: separate information, dependence and distributional flexibility. A null result is informative.
2. Baseline: Gamma-Poisson and Beta-Binomial exact posteriors; Poisson thinning.
3. Model design & data prep: M0/M1/M2G/M2/M3/M4; Gaussian-prior GLMs, chronological splits, training vocabulary, unknown effects zero.
4. EDA & treatment: training data only; synthetic sample size, heterogeneity, overdispersion; common simulated datasets across models.
5. Execution & tracking: batched MAP and optional diagonal Gaussian BBVI. Adam is an engineering optimizer, not a new statistical model. Track seeds, data hashes, priors, runtime, gradient norms and ELBO.
6. Evaluation: common match-level goal and outcome log likelihood; replicated discrepancy checks; PPN-style comparisons on common observables. MAP checks are plug-in checks, not posterior predictive checks. VI approximates parameter uncertainty.

Course alignment: Ch. 2, 3, 7, 9, 10 and Appendix A. The course draft is not redistributed. Football model design, thinning demonstration, and synthetic grid are project-specific extensions. M2G cannot identify shot/conversion components from goals alone. M3/M4 have matched marginal distribution families but different mean parameterizations. PPN-style comparisons are not formal nested-model tests.

Pilot: 2 sample sizes x 2 heterogeneity levels x 2 count mechanisms x 8 replicates x 6 conditions x 2 priors = 768 synthetic fits, batched. Full: 4 x 3 x 2 x 20 x 6 x 3 = 8640. Full is conditional on pilot convergence and runtime. Priors selected on validation goal likelihood; test opened only with explicit final-test flag after protocol freeze. Cold-start effects fixed at prior mean. Home/away independent conditional on parameters; check this assumption separately. Aggregate goals/shots may not perfectly represent shot conversion due to own goals and recording conventions.

Use goal likelihood as primary score. Outcome likelihood, Brier, joint shot-goal likelihood (only joint models) are secondary. Report omitted outcome grid mass, numerical failures and paired differences on common synthetic replicates. No causal or IID significance claims for EPL.
