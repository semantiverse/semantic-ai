"""Per-step ER-SDE coefficients (ComfyUI `sample_er_sde`, max_stage=3, CONST/flow model sampling).

Pure Python (float64, no torch), so it can produce a hard-coded table for Rust unit tests:

    python3 er_sde_coeffs.py                # the workflow's 10-step "normal" schedule, shift 1.15
    python3 er_sde_coeffs.py 1.0 0.5 0.0    # any sigma list (the trailing 0 included)

One step i (D_i = denoised at sigma_i, eps_i the injected noise):
    x = c_x*x + c_d*D_i
    if stage >= 2: D1 = (D_i - D_{i-1}) / den1 ;           x += c_d1*D1
    if stage >= 3: D2 = (D1 - D1_{i-1}) / den2 ;           x += c_d2*D2
    x += c_noise*eps_i
and the last step (sigma_{i+1} == 0) is x = D_i ("final" == 1, the other columns are 0).
"""
import json
import math
import sys

COLUMNS = ["sigma_s", "sigma_t", "lambda_s", "lambda_t", "stage", "final",
           "c_x", "c_d", "den1", "c_d1", "den2", "c_d2", "c_noise"]
N = 200


def shift(mu, t):
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))


def normal_sigmas(steps, mu=1.15):
    smax, smin = 1.0, shift(mu, 1e-4)
    if steps == 1:
        ts = [smax]
    else:
        ts = [smax + (smin - smax) * i / (steps - 1) for i in range(steps)]
    return [shift(mu, t) for t in ts] + [0.0]


def ns(x):
    return x * (math.exp(x ** 0.3) + 10.0)


def coefficients(sigmas, first_offset_sigma, max_stage=3):
    sig = list(sigmas)
    if len(sig) > 1 and sig[0] >= 1.0:
        sig[0] = first_offset_sigma
    lam = [s / (1.0 - s) if s < 1.0 else math.inf for s in sig]  # exp(-half_log_snr) = sigma/(1-sigma)
    rows = []
    for i in range(len(sig) - 1):
        row = dict.fromkeys(COLUMNS, 0.0)
        stage = min(max_stage, i + 1)
        row.update(sigma_s=sig[i], sigma_t=sig[i + 1], lambda_s=lam[i], lambda_t=lam[i + 1], stage=stage)
        if sig[i + 1] == 0:
            row["final"] = 1.0
            rows.append(row)
            continue
        ls, lt = lam[i], lam[i + 1]
        a_s, a_t = sig[i] / ls, sig[i + 1] / lt
        r_alpha = a_t / a_s
        r = ns(lt) / ns(ls)
        row["c_x"] = r_alpha * r
        row["c_d"] = a_t * (1.0 - r)
        if stage >= 2:
            dt = lt - ls
            h = -dt / N
            pos = [lt + k * h for k in range(N)]
            s = sum(1.0 / ns(p) for p in pos) * h
            row["den1"] = ls - lam[i - 1]
            row["c_d1"] = a_t * (dt + s * ns(lt))
            if stage >= 3:
                s_u = sum((p - ls) / ns(p) for p in pos) * h
                row["den2"] = (ls - lam[i - 2]) / 2.0
                row["c_d2"] = a_t * (dt * dt / 2.0 + s_u * ns(lt))
        row["c_noise"] = a_t * math.sqrt(max(0.0, lt * lt - ls * ls * r * r))
        rows.append(row)
    return rows


if __name__ == "__main__":
    mu = 1.15
    sigmas = [float(x) for x in sys.argv[1:]] or normal_sigmas(10, mu)
    rows = coefficients(sigmas, shift(mu, 1.0 - 1e-4))
    print(json.dumps({"sigmas": sigmas, "columns": COLUMNS, "rows": [[r[c] for c in COLUMNS] for r in rows]}, indent=1))
