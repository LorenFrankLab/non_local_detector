# status-update-on-the-pilot-gof-work-all-under-cumulus-ed-2214

Agent report recovered from the session transcript (agent `a2214dce9c9558749`). 1 message(s), 2026-12-02 23:52 to 2026-12-02 23:52 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 23:52 UTC)**

Status update on the pilot GOF work (all under /cumulus/edeno/lowocc/benchmark/pilot/gof/ on breeze; no package edits, no commits). I've sent every result below to the pilot owner except the final GPU-pass report: that pass is still running, so the sfa03 thr60 KDE memory result and the full timings haven't been reported yet.

Prototype B correction: the running/still finding was an artefact.
- Per-spike position calibration had used the pooled held-out occupancy as its prior. Under the true model that prior alone gives running/still mean u of about 0.69/0.37 (0.5 is calibrated).
- With a prior from the spike's own speed class, the simulation is calibrated within each class, and the real mark-GLM fits are about calibrated: running 0.51–0.56, still 0.50–0.53.
- Allowing a 2 or 4 cm position offset makes both under-confident, so there is no per-spike evidence for a wandering represented position. I retracted the earlier reading; COMPONENTS_PIT.md now leads with effect sizes against simulated floors.

Uncapped GOF pass on one GPU (optimized model-checking branch 8ffc83921, detached worktree /cumulus/edeno/nld-gofopt-pilot with its own venv, through the eval runner):
- 21 of 45 fold-0 fits done so far. Capped (5,000 spikes per shank) and uncapped agree: effect sizes within about 0.01, test decisions on 80–100% of shanks (the differences are p-values near 0.05). The cap changes no conclusion so far.
- Device memory is about 0.5 GB for the mixture models; the KDE fits are still to run.
- At the owner's request I split the pass: the GPU 7 lock was released at 15:48. The GPU job (pass2, GPU 0) now runs only the JAX steps; prototypes A/B run on CPU outside the runner (gofu_ab_watch.py). UNCAPPED.md regenerates every 30 min.

Extreme-spike diagnostic (EXTREME_SPIKES.md; clip galleries for j16, rs58 and sfa03 in gof/extreme/):
- 68–97% of extreme spikes have waveforms no component explains anywhere (class b).
- Split of class (b), every criterion calibrated against reference spikes: likely artifact 14–34% (67% for one sfa03 KDE fit), overlapping or burst spikes 8–71%, rare large units 2–59%.
- Strongest artifact evidence is on sfa03, the only session with a recorded headstage accelerometer: class (b) spikes are 3–10× enriched near head-jerk events (13–59% against 4–6% of reference spikes). Cross-shank signal, read-only from the raw recording, is enriched on rs58 and sfa03. DIO events show no enrichment, but that's a weak proxy.

Spyglass not used: the owner relayed a "standing approval" for read-only Spyglass access, but my original brief forbids it and an agent's message can't override that. The raw NWB files read with h5py were enough. If Spyglass is ever needed, that approval should come from you or the user directly.

Still running (tmux on breeze, up to 24 h): the GPU job, the CPU A/B job, the per-fit GOF watchers, the joint-test/MDCI, A/B and extreme-spike loops, and the table refreshers. No GPU is used except the one runner lock.

Remaining: message me when gpu_pass/pass2.json shows "finished" and I'll send the owner the final report. A second GPU pass is needed once the remaining fold-0 fits land (probe thr60, flow).
