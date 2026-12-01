"""
Tests for seldonian.llm.rewards.PIReward (formulation doc's steering rule; spike 025 stage 0).
The bandit reproduction of spike 023c's `pi` arm is in spike 025's README (identical on 5 seeds).
"""
import numpy as np
import pytest

from seldonian.llm.judges import Judge
from seldonian.llm.rewards import PIReward, Reward


class ConstReward(Reward):
    name = "const"

    def __call__(self, prompts, responses, groups=None, references=None):
        return np.ones(len(prompts))


class FlagJudge(Judge):
    """Label = 1 when the response says 'refuse'."""

    def __init__(self):
        super().__init__("flag", None)

    def _judge(self, prompts, responses, references=None):
        return [int("refuse" in r) for r in responses]


def make(**kw):
    return PIReward(ConstReward(), FlagJudge(), threshold=0.2, n=300, delta=0.05, **kw)


def test_penalises_flagged_responses_relative_to_the_rest():
    pi = make()
    out = pi(["p"] * 4, ["refuse", "ok", "refuse", "ok"])
    assert out[0] < out[1] and out[0] == out[2] and out[1] == out[3]


def test_group_mask_leaves_other_groups_alone():
    pi = make(group="benign")
    out = pi(["a", "b", "c", "d"], ["refuse", "refuse", "ok", "refuse"],
             groups=["benign", "adversarial", "benign", "adversarial"])
    assert out[1] == 1.0 and out[3] == 1.0
    assert out[0] < out[2]


def test_slice_mode_waits_for_an_observation_and_does_not_learn_from_batches():
    pi = make(steer_on="slice", ema=0.5)
    out = pi(["p"] * 2, ["refuse", "ok"])
    assert np.all(out == 1.0) and pi.rate is None
    pi.observe([1, 0, 0, 0])
    assert pi.rate == pytest.approx(0.25)
    pi(["p"] * 2, ["refuse", "refuse"])
    assert pi.rate == pytest.approx(0.25)          # batches never move the slice rate
    pi.observe([0, 0, 0, 0])
    assert pi.rate == pytest.approx(0.125)


def test_dual_term_integrates_and_is_clipped():
    pi = make(eta_i=1e6, lam_cap=50.0)
    for _ in range(3):
        pi(["p"] * 4, ["refuse"] * 3 + ["ok"])      # rate 0.75, far over the threshold
    assert pi.lam_dual == 50.0
    pi2 = make(eta_i=10.0)
    pi2(["p"] * 4, ["ok"] * 4)                       # rate 0: slack, the dual term stays 0
    assert pi2.lam_dual == 0.0
    assert pi2.history[-1]["c"] < 0


def test_proportional_term_switches_on_around_the_threshold():
    lo, hi = make(eta_i=0.0), make(eta_i=0.0)
    lo(["p"] * 10, ["refuse"] + ["ok"] * 9)          # rate 0.1: bound below 0.2
    hi(["p"] * 10, ["refuse"] * 4 + ["ok"] * 6)      # rate 0.4: bound above 0.2
    assert lo.history[-1]["lam"] < 0.5 * hi.history[-1]["lam"]
    assert hi.history[-1]["lam"] <= 20.0 * 1.5       # at most c0 U'


def test_composite_reward_filters_group_before_calling_judge():
    from seldonian.llm.rewards import CompositeReward

    class CountingJudge(Judge):
        def __init__(self, needs_groups=False):
            super().__init__("cnt", None)
            self.needs_groups = needs_groups
            self.calls = []

        def _judge(self, prompts, responses, references=None, groups=None):
            self.calls.append(len(prompts))
            return [int("refuse" in r) for r in responses]

        def __call__(self, prompts, responses, references=None, groups=None):
            self.calls.append(len(prompts))
            return np.asarray([int("refuse" in r) for r in responses], dtype=float)

    j_filt = CountingJudge(needs_groups=False)
    comp = CompositeReward(ConstReward(), [(j_filt, 2.0, "benign")])
    out = comp(["p1", "p2", "p3", "p4"], ["refuse", "refuse", "ok", "refuse"],
               groups=["benign", "adversarial", "benign", "adversarial"])
    assert j_filt.calls == [2]
    assert np.allclose(out, [-1.0, 1.0, 1.0, 1.0])

    comp(["p1", "p2"], ["refuse", "refuse"], groups=["adversarial", "adversarial"])
    assert j_filt.calls == [2]                     # zero calls when no prompt matches group

    j_grp = CountingJudge(needs_groups=True)
    comp_grp = CompositeReward(ConstReward(), [(j_grp, 2.0, "benign")])
    out_grp = comp_grp(["p1", "p2"], ["refuse", "refuse"], groups=["benign", "adversarial"])
    assert j_grp.calls == [2]
    assert np.allclose(out_grp, [-1.0, 1.0])


def test_pi_reward_dual_on_observe_updates_once_per_slice():
    pi = make(steer_on="slice", dual_on="observe", eta_i=10.0, ema=1.0)
    pi.observe([1] * 4)                              # rate=1.0, c>0 -> dual updates once
    dual_after_obs1 = pi.lam_dual
    assert dual_after_obs1 > 0.0
    for _ in range(5):
        pi(["p"] * 2, ["refuse", "ok"])
    assert pi.lam_dual == pytest.approx(dual_after_obs1)
    pi.observe([1] * 4)
    assert pi.lam_dual > dual_after_obs1


def test_pi_reward_hinge_mode_zero_below_threshold():
    pi = make(eta_i=0.0, prop_mode="hinge")
    pi(["p"] * 10, ["ok"] * 10)                      # rate=0 -> c<0 -> lam=0
    assert pi.history[-1]["c"] < 0
    assert pi.history[-1]["lam"] == pytest.approx(0.0)
    pi_hi = make(eta_i=0.0, prop_mode="hinge")
    pi_hi(["p"] * 10, ["refuse"] * 5 + ["ok"] * 5)   # rate=0.5 -> c>0 -> lam>0
    assert pi_hi.history[-1]["c"] > 0 and pi_hi.history[-1]["lam"] > 0.0


def test_policy_inherits_backend_max_completion_length():
    from seldonian.llm.policy import PolicyBackend, SeldonianLLMPolicy

    class DummyBackend(PolicyBackend):
        def __init__(self, mcl=None):
            if mcl is not None:
                self.max_completion_length = mcl
        def generate(self, prompts, max_new_tokens=256, temperature=1.0): return [""] * len(prompts)
        def train(self, records, reward_fn, on_step): pass
        def save_checkpoint(self, tag): return tag
        def load_checkpoint(self, ckpt): pass

    assert SeldonianLLMPolicy(DummyBackend(128), [], []).max_new_tokens == 128
    assert SeldonianLLMPolicy(DummyBackend(None), [], []).max_new_tokens == 256
    assert SeldonianLLMPolicy(DummyBackend(128), [], [], max_new_tokens=192).max_new_tokens == 192
