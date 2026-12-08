# Probabilistic circuits as the clusterless mark density, and exact marginalisation of bad contacts

Folder `/cumulus/edeno/lowocc/benchmark/priors/circuits/`. Cores 52–55, one GPU (breeze 6, released). Stop rules in
`STOP_RULE.md`, written before any decoder-level score. All tables regenerate with `scripts/make_results.py` into
`out/RESULTS_DRAFT.md`. Pre-reboot state, 2026-12-08; the unattended runner `scripts/run_all.sh` finishes the rest
(see `STATUS.md`).

## Answer in brief

1. **The circuit works and marginalises exactly, but it is a worse mark density than a full-covariance GMM.** On
   whole-shank amplitudes, every circuit I tried scores below the GMM on held-out mark log likelihood (6 shanks, RS58
   and RS45): −0.5 to −5.1 nats/spike for plain circuits, −0.2 to −0.9 for the best configuration with a
   common-mode noise factor (2 shanks so far). Cause, measured: product nodes make contact groups independent given the latent path, but the measured
   noise is correlated across the whole shank (top eigenvector 41–61% of the variance). Ignoring the cross-group
   noise correlation alone costs 3–7 nats/spike at 8 groups; one shared common-mode factor recovers most of it.
   **Rule A: PARKED.** The best circuit, cm2, is −0.53 on the mean of 2 shanks and −0.86 at worst; the rule needs
   ≥ −0.2 mean and ≥ −0.5 on every shank. The other 20 shanks run after the reboot, and the script recomputes the
   verdict.
2. **Exact marginalisation does not need the circuit.** A Gaussian mixture is the shallow circuit; its marginal over any
   contacts is closed-form. I applied it inside the stored pilot probe-mixture fits (no refit) and decoded RS58 fold 0
   with one corrupted contact on every decoder shank:
   - noisy contact (noise SD ×4) costs −115 nats/s identity-while-running and −68 rate-adjusted full; integrating the
     flagged contact out recovers 97%;
   - dead contact costs −304 / −202; integrating it out recovers 99%;
   - what is left equals the cost of losing that contact on clean data: −2.9 / −2.0 nats/s.
   **Rule B: FAIL, on the flag criterion only.** The flag rule found the noisy target on one of 11 electrodes in 83% of
   windows (rule: ≥ 90%). Every score criterion passed by a wide margin. Per the rule, folds 2/4 and SFA03 were not run.
3. **A hot contact that adds spurious detections is only partly repaired by marginalisation** (reported; not part of the
   pre-stated rule): −20 / −25 nats/s → −5.0 / −7.9 after marginalising (70–75% recovered). The rest is the spurious
   spikes' count. Restricting the observation region to spikes detected on a good contact (with each component's rate
   scaled by its probability of being detected there) fixes more of the count but discards many real spikes, and it
   loses non-local events: 668 of 785 kept, against 762 with marginalisation alone. Not recommended as built.

## 1. What was built

- **Circuit** (`scripts/circuit.py`, JAX, float64). D contacts sorted by depth, split into R = 2^d contiguous groups
  (R = 8 is about 4 contacts = 104 µm on a 26 µm-pitch shank).
  - Leaves: L full-covariance Gaussians per group, N(m_G; μ, Σ), with Σ ≥ the measured noise covariance of the group.
    The floor is applied as an eigenvalue clamp at 1 in noise-whitened coordinates, the exact constrained MLE, as in
    the probe mixture.
  - Internal regions: a balanced binary tree; a region with children (a, b) has S sum nodes,
    n_s(m) = Σ_ij W[s,i,j] n_a,i(m) n_b,j(m) (einsum layer, Peharz et al. 2020).
  - Root: K sum nodes g_k(m), the component mark densities; p(m) = Σ_k π_k g_k(m), with π_k → λ_k(x)/Σλ in a decoder.
  - R = 1, L = K is exactly a full-covariance GMM.
  - Fit by EM. Expected counts come from autodiff of the log likelihood with respect to the log leaf values and log
    weights; the M-step is closed form.
  - Marginalisation: a leaf's Gaussian marginal on its observed contacts (a leaf with none observed = 1). One forward
    pass.
- **Circuit + common-mode factor** (`scripts/circuit_cm.py`): m = a w + s, with a ~ N(0,1), w = √(0.95 λ₁) v₁ from the
  measured noise covariance, s ~ circuit with leaf floor Ψ = C − w wᵀ. The integral over a uses per-spike adaptive
  Gauss–Hermite quadrature: Q = 24 nodes, centred on the noise-only posterior from noise-dominated contacts
  (|m_c| < 3 SD), or on the median of m_c/w_c during common-mode events; width 3× the noise-only posterior SD.
  EM runs on (spike, node) rows.
- Configurations are named `pc<R>_<L>_<S>_<K>` (plain) and `cm…` (with the factor). All have K = 64; `gmm<K>` is
  R = 1.

## 2. Checks on simulated data (`out/sim_checks.json`, `out/sim_checks_cm.json`)

Simulated shank: 32 contacts at 26 µm, the measured RS58 sg3 noise covariance, and 25 units with footprints
A·h²/(h² + dz²), A 80–400 µV. Per-spike scale is lognormal (SD 0.15); detection is any contact ≤ −60 µV. 158k spikes
train, 40k test.

| check | result |
|---|---|
| R = 1 circuit vs scipy GMM density, same parameters (full; contacts 5–6 marginalised) | max abs Δlog 2.4e−13; 1.4e−13 |
| EM monotone (smallest per-iteration increase, nats/spike) | GMM 4.5e−6, circuit 1.5e−4, cm 5.7e−5 |
| all contacts marginalised → log p | 4e−15 |
| 1-D marginals integrate to 1 (5 contacts) | 1 ± 3e−15 (cm: 0.995–1.0004, see caveats) |
| exact marginal vs brute-force integration over the spike's peak contact (10 spikes) / peak + neighbour (4) | ≤ 1.4e−14 / ≤ 1.4e−14 (cm: ≤ 2.7e−5) |
| cm quadrature vs dense 4001-point grid, 20 spikes | Q16 / scale 2: 5e−7; Q24 / scale 1.5: 2.7e−6 |
| marginalise contact 22 vs refit without it (held-out ll, nats/spike) | GMM −108.28 vs −108.34 (seed spread 0.07); circuit −114.97 vs −115.45 (0.18); cm −112.36 vs −112.28 / −112.30 |
| held-out ll, nats/spike | GMM K=32 −111.31; circuit R8 L8 S8 −118.07; cm −115.45 |

On real spikes the cm quadrature vs a dense grid is 7e−6 to 6e−5 for 32-contact and 31-contact marginals; cm32 is
worse, 2.8e−3. An early version (Q16, centred on quiet contacts only) erred by up to 5 nats on common-mode spikes; it
was fixed before any reported cm number.

**Reproduction:** our GMM K=64 equals the stored pilot `probe_l10` amplitude fit's position-free mark density on the
same held-out spikes. RS58 sg3: −112.734 stored vs −112.723 ours. sg6: −97.786 vs −97.787.

## 3. Held-out mark log likelihood (fold 0, 60 µV, whole-shank amplitudes, µV)

Paired difference vs gmm64, nats/spike, with 95% CI (10-s blocks):

| model | RS45 sg2 | RS45 sg7 | RS45 sg10 | RS58 sg3 | RS58 sg6 | RS58 sg10 |
|---|---|---|---|---|---|---|
| gmm128 | −0.004 | +0.034 | −0.012 | +0.020 | +0.025 | −0.001 |
| pc2_32_32_64 | −0.68 | −0.54 | −1.34 | −1.52 | −0.67 | −0.88 |
| pc4_32_32_64 | −1.02 | −0.87 | −2.65 | −2.42 | −1.72 | −2.83 |
| pc8_16_16_64 | −2.01 | −1.45 | −5.11 | −4.16 | −4.40 | −4.82 |
| cm2_32_32_64 | | −0.20 | | −0.86 | | |
| cm4_32_32_64 | | −0.32 | | −1.09 | | |
| cm8_16_16_64 | | −0.52 | | −1.75 | | |
| cm32_8_16_64 (one contact per leaf) | | −2.83 | | −3.75 | | |

CIs are ±0.01–0.1 (all in `RESULTS_DRAFT.md`).

- The loss tracks the number of groups, as the noise model predicts. Treating the measured noise as block-diagonal
  costs 1.4–3.5 nats/spike at R = 4 and 2.7–7.0 at R = 8 (KL, Gaussian). With one common-mode factor this falls to
  0.35–1.3 and 0.4–2.6.
- RS45 noise is less correlated across groups, and the circuits lose less there.
- **Inferred:** the rest of the gap is the shared amplitude scale of a unit across groups, which product nodes can only
  discretise.

## 4. Mark-only preview (RS58 sg3, fold 0; `out/robust_rs58_06_r3_thr60_s3_f0.json`)

The measure is KL(clean ‖ corrupted) between component posteriors, in nats/spike. The flag rule caught the target in
100% of windows, with a 0.1% false-flag rate.

| model | drop target (clean) | noisy ×2 | noisy ×4 | dead | any, marginalised |
|---|---|---|---|---|---|
| gmm64 | 0.12 | 2.18 | 17.4 | 19.1 | 0.12 |
| pc2 | 0.07 | 0.59 | 1.60 | 1.92 | 0.07 |
| pc8 | 0.03 | 0.17 | 0.36 | 0.67 | 0.03 |

Unflagged, circuits are damaged far less than the GMM: a bad contact only reaches its own leaf. Part of this is that
their posteriors are less sharp; their drop cost is also smaller. Marginalising repairs every model.

## 5. Decoder-level robustness (RS58 fold 0, stored `thr60_amp_probe_l10_f0`, no refit; `scripts/robdecode*.py`)

- **Setup:** checks2 common-events scores, probe_l10 judge, both split directions summed, paired against the same
  decoder on clean marks. Nats/s with 95% CI from 10-s blocks.
- **Target:** the contact with the most training peak detections on each decoder shank.
- **Flag rule** (position-free): the robust SD of the contact's reading over spikes peaking ≥ 4 contacts away, per
  10-s window, divided by the training value; flagged if > 1.4 or < 0.5. A contact flagged in ≥ 50% of windows is
  integrated out for the whole span.
- **Rebuild check:** the rebuilt marginal mixtures with nothing dropped reproduce the stored model's per-bin log
  likelihood to 1.4e−6 relative, and its scores exactly.

| condition | identity running | identity still | rate-adjusted full | count |
|---|---|---|---|---|
| drop target (clean) | −2.88 [−4.04, −1.76] | −1.50 | −2.02 [−3.11, −1.05] | −0.18 |
| noisy ×4, full | −115.2 [−130.5, −97.9] | −35.0 | −68.3 [−78.5, −58.5] | −6.1 |
| noisy ×4, marginalised | −2.84 | −1.55 | −2.00 | −0.18 |
| dead, full | −303.9 [−348.9, −256.2] | −106.7 | −202.3 [−231.0, −174.0] | −24.9 |
| dead, marginalised | −2.88 | −1.50 | −2.02 | −0.18 |
| hot, full | −20.2 [−25.8, −15.0] | −9.5 | −25.4 [−29.0, −22.1] | −15.6 |
| hot, marginalised | −5.0 [−6.6, −3.4] | +3.4 | −7.9 [−9.9, −5.9] | −10.9 |
| hot, marginalised + restricted | −4.2 [−6.4, −1.7] | −5.9 | −5.8 [−9.2, −2.6] | −7.7 |
| restricted on clean marks | −4.3 | −7.7 | −5.7 | −7.5 |

- **Recovery:** noisy ×4 0.975 (identity running) and 0.971 (rate-adjusted full); dead 0.991 / 0.990; hot,
  marginalised 0.75 / 0.69; hot, marginalised + restricted 0.79 / 0.77.
- **Non-local events of the clean decode (785):**

  | condition | kept | supported lost |
  |---|---|---|
  | drop | 756 | 13 |
  | noisy ×4, full | 728 | 32 |
  | noisy ×4, marginalised | 755 | 15 |
  | dead, full | 747 | 20 |
  | dead, full: P(non-local) while running | 0.85, against 0.54 clean | |
  | hot, full | 733 | 28 |
  | hot, marginalised | 762 | 11 |
  | hot, restricted | 668 | 59 |

- **Hot contact setup:** noise SD ×2, plus near-threshold noise detections at 50 Hz per decoder shank: 133k spikes in
  all, like RS45 contact 228.
- **The flag rule is the weak link.** In the hot run it caught the target on electrode 9 in only 8% of windows, and on
  electrode 5 in 76%. In noisy ×4 it caught electrode 9 in 83%, which is why rule B failed.
  - **Inferred cause:** "far" spikes are selected by their peak contact, and a corrupted contact often becomes the
    peak. That removes exactly the spikes that show its noise.

## 6. Caveats

- Rule B counts a whole-span flag as one contact set; a per-window implementation would decode the unflagged windows
  with the corrupted contact (here 0–24% of windows on some electrodes).
- Injected artifacts are synthetic. The common-mode event artifact was not tested.
- Density comparisons cover 6 shanks for plain circuits and 2 for cm so far (the runner adds all 22); only fold 0.
- cm single-contact marginals carry ≤ 0.5% normalisation error from the quadrature (only relevant when nearly all
  contacts are flagged).
- RS45 decoder-level robustness (the real sg7 noise change) was not run. checks2 has no RS45 judge
  (`checks2/out/ft/` holds j16, RS58 and SFA03 only), and the pilot has no stored RS45 thr60 amplitude fit. The
  cross_epoch fits are 100 µV.

## 7. What's next

- After the reboot, run `scripts/run_all.sh`. It completes the density table on all 22 shanks, adds the RS45 sg7
  mark-only preview and the marginal-vs-refit on real shanks, and writes `out/RESULTS_DRAFT.md` with both verdicts.
- Improve the flag rule as a new, pre-registered rule: choose "far" spikes by their peak among the other contacts,
  and flag per window, not per span.
- For the real case, decode RS45 epoch 8 with the epoch-6 fit (the cross_epoch harness), marginalising the flagged
  sg7 contacts.
- Circuits: parked as a density. The one property worth keeping is the smaller damage before any flag (§4). Test it
  at the decoder only if flagging stays unreliable.
