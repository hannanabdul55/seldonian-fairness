"""Run all 8 post-hoc (exploratory) analysis scripts for spike 026."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "01_reward_decomposition.py",
    "02_length_truncation.py",
    "03_penalty_vs_learning.py",
    "04_paired_prompt_comparison.py",
    "05_where_refusals_moved.py",
    "06_selection_effects.py",
    "07_guard_sanity.py",
    "08_noise_scale.py",
]


def main():
    for s in SCRIPTS:
        path = os.path.join(HERE, s)
        print(f"\n>>> Running {s} ...", flush=True)
        subprocess.run([sys.executable, path], check=True)
        out_json = os.path.join(HERE, "outputs", s.replace(".py", ".json"))
        assert os.path.exists(out_json), f"Missing output {out_json}"
    print("\nAll 8 post-hoc scripts completed successfully.")


if __name__ == "__main__":
    main()
