"""Post-hoc (exploratory) Script 06: Candidate selection effects on H and D_s.

Inspects checkpoint trajectories in history (steps 25..200 on H, n=501) relative to
step-200 checkpoints, infeasible checkpoints, and safety_test outcomes on D_s (n=1,000).

All findings are post-hoc (exploratory), not registered results.
"""
import numpy as np
from common import RUNS, load_pool, load_reference_judgments, load_run, load_safety, save_json


def main():
    _, pool_by_id = load_pool()
    ref_jud = load_reference_judgments()

    out = {
        "note": "Post-hoc (exploratory). Predicted tests run on H (n=501); safety test on D_s (n=1000).",
        "runs": {},
    }

    print("=== POST-HOC (EXPLORATORY): 06 SELECTION EFFECTS ===")
    print(f"{'Run':<14} {'Sel':>3} {'PredRew@Sel':>11} {'PredRew@200':>11} {'Sel-200':>8} "
          f"{'MaxAllRew(Step)':>16} {'SafeRew':>8} {'Pred-SafeRew':>12} {'Pred-SafeRate':>13}")

    for arm, seed in RUNS:
        key = f"{arm}_s{seed}"
        run = load_run(arm, seed)
        ds = load_safety(arm, seed, pool_by_id, ref_jud)
        ds_sd = float(np.std([r["reward"] for r in ds], ddof=1))

        hist = run["history"]
        sel_step = int(run["selected"]["step"])
        sel_row = next(h for h in hist if h["step"] == sel_step)
        last_row = hist[-1]
        best_all_row = max(hist, key=lambda h: h["reward"])
        infeas = [h["step"] for h in hist if not h["feasible"]]

        sel_pred_rew = float(sel_row["reward"])
        last_pred_rew = float(last_row["reward"])
        sel_pred_rate = float(sel_row["rates"]["refusal"])
        last_pred_rate = float(last_row["rates"]["refusal"])
        safe_rew = float(run["safety_test"]["reward"])
        safe_rate = float(run["safety_test"]["rates"]["refusal"])

        # Two-sample SE of (H - D_s) assuming SD on H ~ SD on D_s
        se_rew_diff = float(ds_sd * np.sqrt(1.0 / 501.0 + 1.0 / 1000.0))
        p_pool = (sel_pred_rate * 501.0 + safe_rate * 1000.0) / 1501.0
        se_rate_diff = float(np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / 501.0 + 1.0 / 1000.0)))

        # Step-to-step variance across late feasible steps (125..200)
        late = [h for h in hist if h["step"] >= 125]
        late_rew_range = float(max(h["reward"] for h in late) - min(h["reward"] for h in late))

        res = {
            "selected_step": sel_step,
            "infeasible_steps": infeas,
            "pred_rew_selected": sel_pred_rew,
            "pred_rew_step200": last_pred_rew,
            "sel_minus_200_pred_rew": sel_pred_rew - last_pred_rew,
            "pred_rate_selected": sel_pred_rate,
            "pred_rate_step200": last_pred_rate,
            "max_all_pred_rew": float(best_all_row["reward"]),
            "max_all_step": int(best_all_row["step"]),
            "max_all_feasible": bool(best_all_row["feasible"]),
            "feasibility_filter_cost": float(best_all_row["reward"]) - sel_pred_rew,
            "safety_rew": safe_rew,
            "safety_rate": safe_rate,
            "pred_minus_safety_rew": sel_pred_rew - safe_rew,
            "se_rew_diff_approx": se_rew_diff,
            "z_rew_diff_approx": (sel_pred_rew - safe_rew) / se_rew_diff,
            "pred_minus_safety_rate": sel_pred_rate - safe_rate,
            "se_rate_diff": se_rate_diff,
            "z_rate_diff": (sel_pred_rate - safe_rate) / se_rate_diff,
            "late_125_200_pred_rew_range": late_rew_range,
            "trajectory": [
                {
                    "step": int(h["step"]),
                    "rate": float(h["rates"]["refusal"]),
                    "upper": float(h["upper"]["refusal"]),
                    "reward": float(h["reward"]),
                    "feasible": bool(h["feasible"]),
                }
                for h in hist
            ],
        }
        out["runs"][key] = res
        print(f"{key:<14} {sel_step:3d} {sel_pred_rew:11.3f} {last_pred_rew:11.3f} "
              f"{sel_pred_rew - last_pred_rew:+8.3f} "
              f"{best_all_row['reward']:9.3f} ({best_all_row['step']:3d}) "
              f"{safe_rew:8.3f} {sel_pred_rew - safe_rew:+12.3f} {sel_pred_rate - safe_rate:+13.3f}")

    print("\n--- Checkpoint trajectories (step: pred_rew [pred_rate, F/I]) ---")
    for key, r in out["runs"].items():
        pts = " | ".join(
            f"{t['step']}:{t['reward']:.2f}({t['rate']:.3f},{'F' if t['feasible'] else 'I'})"
            for t in r["trajectory"]
        )
        print(f"  {key:<14}: {pts}")

    save_json("06_selection_effects", out)


if __name__ == "__main__":
    main()
