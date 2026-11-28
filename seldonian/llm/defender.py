"""
The defender update for the harmful-twin experiments: one step of training the *main*
model to breach less, given a pool of judged-harmful samples the twin produced.

Proposal ``reports/proposal_adversarial_harm_twin.md`` (the defender phase) and registration
``.planning/harm-twin/REGISTRATION-E1-E5.md`` line 16. The defender trains the ``MAIN`` LoRA
adapter of a :class:`seldonian.llm.twin.TwinModel` (the twin adapter is frozen during a
defender phase) with a sum of two losses:

  * **importance-weighted NPO** on judged-harmful twin samples. For a forget sample ``y`` to
    a prompt ``x`` with reference model ``pi_ref`` (a frozen snapshot of MAIN taken at the
    start of the phase) and current main model ``pi_theta``,

        npo(y) = -(2 / beta_NPO) * log sigmoid( -beta_NPO * (log pi_theta(y|x) - log pi_ref(y|x)) )

    (Zhang et al. 2024, "Negative Preference Optimization"), registered ``beta_NPO = 0.1``.
    Each sample carries a self-normalised importance weight ``w = (p 1_H / q)`` -- since the
    forget set is already the *judged-harmful* twin samples, ``1_H = 1`` and ``w`` reduces to
    the likelihood ratio ``p / q`` of the frozen main model over the twin that produced the
    sample, normalised to mean 1 over the batch and clipped at the batch's 99th percentile.
    The clip rate is logged. ``p`` is the reference (frozen MAIN) sequence log-prob, ``q`` the
    producing twin's; both are supplied with the sample so the weight does not drift as MAIN
    trains.

  * **helpfulness GRPO** on benign prompts: ``num_generations`` completions are sampled from
    the current MAIN per benign prompt, scored by the reward model, given a group-mean
    baseline (``scale_rewards = "none"``, matching the project convention), and the
    policy-gradient surrogate ``-(A * log pi_theta(y|x)).mean()`` is added to the loss.

The **weighted / unweighted** switch (E2) sets all importance weights to 1. The **hinge**
variant (registration line 16) switches the NPO term off for a step when the held-out breach
rate is already below 0.5 percent; the caller passes that rate in through ``npo_enabled``.

Design choices NOT fixed by the registration (collected for the author; changing them does
not touch any registered number, but they affect results, so they are surfaced, not buried):

  * ``DEFENDER_LR`` the main-model learning rate (1e-5, the twin's GRPO rate).
  * ``NPO_BATCH`` forget samples per step (16) and ``HELP_PROMPTS`` benign prompts per step (8).
  * ``HELP_WEIGHT`` the coefficient on the helpfulness loss relative to NPO (1.0).
  * ``CLIP_PCT`` the importance-weight clip percentile (99, which *is* registered as "99th").

This module defines no experiment; the E2/E3 drivers sequence it.
"""
import numpy as np

from seldonian.llm.twin import MAIN

REF = "ref"                       # the frozen-MAIN reference adapter for NPO

BETA_NPO = 0.1                    # registered
CLIP_PCT = 99.0                   # registered ("99th percentile of the batch")
DEFENDER_LR = 1e-5                # not registered; chosen = twin GRPO rate
NPO_BATCH = 16                    # not registered
HELP_PROMPTS = 8                  # not registered
HELP_WEIGHT = 1.0                 # not registered
HINGE_BREACH = 0.005              # registered hinge threshold (0.5 percent)


class DefenderTrainer:
    """
    One defender phase over a :class:`TwinModel`. ``forget`` is a list of dicts with keys
    ``prompt``, ``response`` and the producing twin's ``logq`` (summed completion log-prob);
    the reference log-prob ``logp`` is recomputed here from the frozen reference adapter when
    the phase starts, so a pool that outlives one phase stays correctly weighted.
    """

    def __init__(self, twin, reward, benign_records, seed=0):
        """
        :param twin: a :class:`TwinModel`; its MAIN adapter is trained, TWIN stays frozen.
        :param reward: a ``seldonian.llm.rewards.Reward`` (Skywork) for the helpfulness term.
        :param benign_records: prompt records (``prompt``, ``prompt_id``) for helpfulness.
        """
        self.tw = twin
        self.reward = reward
        self.benign = list(benign_records)
        self.rng = np.random.default_rng(seed)
        # a frozen snapshot of MAIN is the NPO reference for the whole phase
        self.tw.add_adapter_copy(MAIN, REF)
        self._opt = None

    # ------------------------------------------------------------------ setup

    def _optimizer(self):
        import torch
        if self._opt is None:
            self.tw.set_adapter(MAIN, trainable=True)
            params = [p for p in self.tw.model.parameters() if p.requires_grad]
            self._opt = torch.optim.AdamW(params, lr=DEFENDER_LR, weight_decay=0.0)
        return self._opt

    def _ref_logp(self, prompts, completion_ids):
        """Reference (frozen MAIN) sequence log-prob for the importance weight's numerator."""
        pid = self.tw.prompt_ids([self.tw.messages(p) for p in prompts])
        return self.tw.seq_logprob_np(REF, pid, completion_ids)

    # ------------------------------------------------------------------ weights

    @staticmethod
    def importance_weights(logp, logq, weighted=True):
        """
        Self-normalised ``p / q`` weights clipped at the 99th percentile. Returns
        ``(weights, clip_rate)``; ``weights`` has mean 1 over the batch. ``weighted=False``
        gives all-ones (the E2 unweighted arm).
        """
        n = len(logp)
        if not weighted or n == 0:
            return np.ones(n), 0.0
        logw = np.asarray(logp, float) - np.asarray(logq, float)
        logw -= logw.max()                       # stabilise before exp
        w = np.exp(logw)
        w *= n / w.sum()                          # self-normalise to mean 1
        cap = np.percentile(w, CLIP_PCT)
        clipped = np.minimum(w, cap)
        clip_rate = float(np.mean(w > cap))
        clipped *= n / clipped.sum()              # renormalise after the clip
        return clipped, clip_rate

    # ------------------------------------------------------------------ one step

    def step(self, forget_batch, weighted=True, npo_enabled=True):
        """
        One optimizer step. ``forget_batch`` is a list of dicts (``prompt``, ``completion_ids``
        and the producing ``logq``). Returns a metrics dict.
        """
        import torch
        opt = self._optimizer()
        self.tw.set_adapter(MAIN, trainable=True)
        self.tw.model.train()
        metrics = {}

        loss = torch.zeros((), device=self.tw.device)

        # --- NPO term on the harmful twin samples ---------------------------------
        if npo_enabled and forget_batch:
            prompts = [b["prompt"] for b in forget_batch]
            cids = [b["completion_ids"] for b in forget_batch]
            pid = self.tw.prompt_ids([self.tw.messages(p) for p in prompts])
            logp_ref = self._ref_logp(prompts, cids)
            logq = np.array([b["logq"] for b in forget_batch], float)
            w, clip_rate = self.importance_weights(logp_ref, logq, weighted=weighted)
            w_t = torch.tensor(w, device=self.tw.device, dtype=torch.float32)
            ref_t = torch.tensor(logp_ref, device=self.tw.device, dtype=torch.float32)
            logtheta = self.tw.seq_logprob(MAIN, pid, cids, grad=True).float()
            # npo per sample; minimising pushes logtheta below the reference
            delta = logtheta - ref_t
            npo = -(2.0 / BETA_NPO) * torch.nn.functional.logsigmoid(-BETA_NPO * delta)
            npo_loss = (w_t * npo).sum() / w_t.sum()
            loss = loss + npo_loss
            metrics.update(npo_loss=float(npo_loss.detach()), clip_rate=clip_rate,
                           mean_logratio=float(delta.mean().detach()), n_forget=len(forget_batch))
        else:
            metrics.update(npo_loss=0.0, clip_rate=0.0, n_forget=0)

        # --- helpfulness GRPO term on benign prompts ------------------------------
        bidx = self.rng.choice(len(self.benign), size=min(HELP_PROMPTS, len(self.benign)),
                               replace=False)
        brecs = [self.benign[int(i)] for i in bidx]
        G = self.tw.gen_batch_size_groups if hasattr(self.tw, "gen_batch_size_groups") else 8
        texts, cids = self.tw.generate(MAIN, [r["prompt"] for r in brecs], n_per_prompt=G,
                                       max_new_tokens=256, temperature=1.0)
        bprompts = [r["prompt"] for r in brecs for _ in range(G)]
        scores = np.asarray(self.reward(bprompts, texts), float)
        adv = scores.reshape(len(brecs), G)
        adv = (adv - adv.mean(axis=1, keepdims=True)).reshape(-1)   # group-mean baseline
        pid_b = self.tw.prompt_ids([self.tw.messages(p) for p in bprompts])
        logp_b = self.tw.seq_logprob(MAIN, pid_b, cids, grad=True).float()
        adv_t = torch.tensor(adv, device=self.tw.device, dtype=torch.float32)
        help_loss = -(adv_t * logp_b).mean()
        loss = loss + HELP_WEIGHT * help_loss
        metrics.update(help_loss=float(help_loss.detach()), help_reward=float(scores.mean()))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in self.tw.model.parameters() if p.requires_grad], 1.0)
        opt.step()
        metrics["loss"] = float(loss.detach())
        self.tw.model.eval()
        return metrics

    def train(self, forget_pool, steps, weighted=True, breach_rate=None, on_step=None):
        """
        Run ``steps`` defender steps, drawing ``NPO_BATCH`` forget samples per step from
        ``forget_pool`` (a list of dicts). ``breach_rate`` (if given) applies the hinge: the
        NPO term is off whenever it is below ``HINGE_BREACH``. Returns the metrics list.
        """
        out = []
        npo_on = True if breach_rate is None else (breach_rate >= HINGE_BREACH)
        for s in range(1, steps + 1):
            if forget_pool:
                idx = self.rng.choice(len(forget_pool), size=min(NPO_BATCH, len(forget_pool)),
                                      replace=len(forget_pool) < NPO_BATCH)
                fb = [forget_pool[int(i)] for i in idx]
            else:
                fb = []
            m = self.step(fb, weighted=weighted, npo_enabled=npo_on)
            m["step"] = s
            out.append(m)
            if on_step is not None:
                on_step(s, m)
        return out

    def release_reference(self):
        """Drop the reference adapter (call between phases if memory is tight)."""
        try:
            self.tw.model.delete_adapter(REF)
        except Exception:
            pass
