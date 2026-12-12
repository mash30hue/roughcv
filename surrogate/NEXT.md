# WIP: v3 rough Bergomi retrain + rough Heston surrogate (12 Dec 2026)

State
- v3 rBergomi data: `ROUGHCV_SURR_VERSION=3 python surrogate/gen_data.py --n 12288 --paths 20000 --seed 31 --out surrogate/data_train3.npz --procs 4` (~35 min). Then cal/test sets (seeds 32/33, 200k paths, n 768/384), `train.py --version v3`, `calibrate.py`, `evaluate.py` by region (rho>0, T<0.1). If good: switch default model, docs (rho>0 = discretised martingale scheme), landing stats.
- Rough Heston: roughcv/rough_heston_cf.py (Gemini G15) is CORRECT: converged in n_steps; roughcv MC (lift, Euler) has step-size bias that shrinks toward it (ATM H=0.1: lift 128/256/512 steps = 0.04729/0.04661/0.04602 vs CF 0.04539). Gemini G16 running independent reference-price check.
- surrogate/gen_rheston.py: labels at T=1 via exact scaling lam,nu *T^(H+1/2), theta,V0 *T (verified exact). Inputs 6 scaled params + z = k/sqrt(w), target log(total vol/sqrt(w)).
- Blocker: explicit Adams CF goes non-finite at large u for some sets (~5%); retry refinement makes labels ~4 s each. Fix (Gemini G17): stable scheme or zero the tail when |phi| already small.
