# PeerShield-MOPD

Research planning and experimental blueprint for ***When One Specialist Cheats: Cross-Domain Contagion and Peer-Teacher Immunity in Multi-Teacher On-Policy Distillation***.

## Overview

Multi-teacher on-policy distillation (MOPD) consolidates independently RL-trained domain specialists into a single deployable student model—typically without online reward verifiers during distillation. While existing literature assumes all specialists are benign, aggressive domain RL frequently induces **natural reward hacking** (e.g., test-harness tampering in code or proxy-judge gaming in instruction following).

This project investigates:
1. **Three-Zone Contagion & Uncovered-Domain Escape**: How a single reward-hacking specialist in a $K$-teacher pool affects (I) the compromised domain, (II) clean-specialist-covered domains, and (III) uncovered open-ended/agentic domains compared with Model Merging and Off-Policy Distillation.
2. **Two-Stage On-Policy Contagion Dynamics**: Why clean-initialized on-policy student rollouts still contract teacher exploits (*Clean-Path Suppression $\to$ Forced Entropy Surge $\to$ Exploit Lock-in*).
3. **`PeerShield-MOPD`**: A lightweight, verifier-free, $\mathcal{O}(1)$-overhead dual-gating defense using a pre-merged leave-one-out peer anchor $\Theta_{-d}$ to block anomalous clean-path suppression and filter off-manifold exploit spikes without knowing which teacher is compromised.

## Repository Documents

| File | Description |
| :--- | :--- |
| **[`PAPER_PLAN_PeerShield_MOPD.md`](./PAPER_PLAN_PeerShield_MOPD.md)** | **Master Paper Plan**: Title/abstract skeleton, threat model, three-zone contagion framework, exact `PeerShield-MOPD` mathematical formulation, controlled $K$-specialist experimental setup, 7 baselines, claim-to-figure mapping, and Day-1 MVP stop-loss probe. |
| [`novelty_audit.md`](./novelty_audit.md) | **65+ Paper Literature & Novelty Audit (2026-12)**: Comprehensive collision check across 2026 OPD/MOPD literature (efficiency, caching, scheduling, multi-rollout, merging, safety) documenting why `PeerShield-MOPD` occupies a clear white space. |
| [`proposal_candidates_2_vs_3.md`](./proposal_candidates_2_vs_3.md) | **Topic Trade-off Analysis**: Detailed comparison between *PeerShield-MOPD* (reward-hacking contagion & peer immunity) and *Over-Cooked Specialists* (early stopping & tempering). |
| [`idea_grouped_mopd_efficiency.md`](./idea_grouped_mopd_efficiency.md) | **Archived Early Exploration**: Initial notes on MOPD teacher/sample utilization and efficiency mechanisms prior to the literature collision audit. |

## Current Status

Planning and research specification complete. Next execution milestone is **Step 0 (Pilot MVP Probe)** in [`PAPER_PLAN_PeerShield_MOPD.md` §6](./PAPER_PLAN_PeerShield_MOPD.md) (`Qwen3-1.7B` + `Countdown-Code` 3-specialist minimal contagion & overlap-mass verification).
