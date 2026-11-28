#!/bin/bash
# One-shot detached commit of the twin E1 driver + trainer tests, after the 09:00-17:00 PT
# weekday no-commit window. Re-checks the window at run time, re-runs lint and the twin tests,
# stages only the named paths, commits (NO push: the repo is public and the push is the user's
# call), and logs to the state file. Self-deletes its sentinel on success. Launched with nohup.
set -u
cd "$(dirname "$0")/.."
LOG=/home/hannanabdul/.local/state/twin_commit.log
mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
echo "=== after-hours commit job start $(date -Is) pid=$$ ==="

# wait until outside the window: not (Mon-Fri and 09<=H<17)
while :; do
  dow=$(TZ=America/Los_Angeles date +%u)   # 1=Mon .. 7=Sun
  h=$(TZ=America/Los_Angeles date +%H)
  if [ "$dow" -ge 6 ] || [ "$h" -lt 9 ] || [ "$h" -ge 17 ]; then break; fi
  sleep 300
done
echo "window clear at $(TZ=America/Los_Angeles date -Is)"

.venv/bin/python -m ruff check seldonian/llm/twin.py scripts/twin_e1.py || { echo "LINT FAIL, not committing"; exit 1; }
.venv/bin/python -m pytest tests/test_twin_seqlogprob.py -q || { echo "TESTS FAIL, not committing"; exit 1; }

id_name=$(git log -1 --format='%an'); id_email=$(git log -1 --format='%ae')
git add scripts/twin_e1.py scripts/run_twin_e1.sh seldonian/llm/twin.py \
        tests/test_twin_seqlogprob.py .planning/harm-twin/HANDOFF.md
echo "--- staged ---"; git diff --cached --stat
git -c user.name="$id_name" -c user.email="$id_email" commit -F - <<'MSG'
exp(twin E1): E1 driver + run wrapper; smoke verifies the trainer wiring; seq_logprob pinned

The E1 driver scripts/twin_e1.py (stages bruteforce, warmstart, train, analyse, smoke) and the
run wrapper scripts/run_twin_e1.sh (GPU lock, 8 h timeout, free-space preflight, outputs on D:,
analyse CPU-only). The driver defines no objective; it sequences the trainer in
seldonian/llm/twin.py and scores E1a-E1d from on-disk artifacts.

E1d (forward KL, the prediction section 6 depends on) is now computable: bruteforce keeps up to
512 judged-harmful completions per prompt (draws from p_H) and the train read-out scores them
under the main and twin adapters for KL(p_H || q) on the resolvable prompts.

seq_logprob's left-padding index arithmetic is pinned by tests/test_twin_seqlogprob.py (4 tests)
against an unpadded reference; the end-to-end wiring is verified by the smoke test (4 prompts, 5
steps, under the lock): 5 real GRPO steps, reward fires, registered TRL settings hold (no KL term
at beta 0; twin/objective equals the reward mean; reward = log(J+eps) + log p - log q behaves as
designed). One smoke-config bug fixed (too few prompts for the GRPO batch); the registered E1 at
3,000 prompts is unaffected. Two warm-start logging warnings cleaned up (detach before float).

A feasibility flag is recorded in the handoff: the registered brute-force volume (4M judged
generations) does not fit the 8 h E1 budget. No registered number is changed; options for the
author are listed there.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01TTz9NY9mE7ggxPNagrjxXw
MSG
rc=$?
echo "commit rc=$rc at $(date -Is)"
[ "$rc" -eq 0 ] && { git log --oneline -1; rm -f /tmp/twin_commit.pending; echo "NOT pushed (public repo; user's call)"; }
echo "=== done ==="
