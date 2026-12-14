These tests close the gaps left after #296's end-to-end oracle tests. Each one compares the package with an independent float64 calculation written from the documented definitions in NumPy or SciPy, never with the package's own kernels or transition classes. No changes to `src/`.

## Added
- **Clusterless NoSpikeContFrag, MultiEnvironment and Decoder:** compared against the clusterless KDE reference in all four modes (dense or structured transitions, on the dense or checkpointed driver).
- **Clusterless encoding refit:** one EM iteration. The refit model must equal the clusterless KDE weighted by the Local state's smoothed posterior.
- **Covariate discrete transitions (`1 + speed`, known coefficients):** compared in all four modes against a forward-backward that uses one transition matrix per bin. Speed changes every bin, so each three-bin checkpoint chunk, and each boundary between chunks, crosses a change.
- **Fused operator on a 2-D grid with a hole:** forward, backward and pair products, with the separable Gaussian path forced on. The reference is a Sinkhorn-balanced Gaussian built in NumPy. Track graphs have no structured Gaussian block (they fall back to dense), so there's nothing structured to test there.
- **Clusterless diffusion hand reference:** it now builds its heat kernel as `scipy.linalg.expm` of a Laplacian written from its definition, instead of using the package's eigenbasis. The old version could not catch an operator mistake: a wrong track conductance (1/length² instead of 1/length) passed it, and fails the new version by about 1 nat. The new kernel agrees with the package's to 3e-15.

## Fixed in an existing test
The MultiEnvironment test from #296 never exercised the rule that splits a spike between environments by share. With the switch at 2.0 s, no encoding spike fell between samples from different environments, so removing the rule still passed. The switch now falls between the 2.00 s and 2.02 s samples, so the spike at 2.011 s straddles it. Removing the rule now fails 8 detector tests and both refit tests.

## Results
- The package matches every reference within float32 rounding. The largest share of a tolerance used is 0.26.
- **Mistakes injected:** 17, at least one per component, each reverted afterwards. Every one is caught. One, the transposed per-step weights in the fused operator, is stopped by the package's own row check before the covariate test's reference sees it; the 2-D operator test catches the same mistake through its reference.
- **Tolerances:** no existing tolerance changed. One new one, `FIELD_RTOL = 1e-6`, applies to the 2-D operator products, against a measured 2.3e-7, with its float32 justification in a comment.
- **Tests:** 119 pass in the four touched files, 18 of them new. The run takes 56 s with the JAX cache off and 21 s warm. Each new test takes under 1.7 s cold.
- ruff, ruff format and mypy are clean.

The covariate test sets `discrete_transition_coefficients_` after fit to fix known coefficients, as other tests in the suite already do.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
