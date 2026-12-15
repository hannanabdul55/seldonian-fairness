# Deviations Log & Pre-Drafting Artifact Freeze

> Frozen prior to TMLR manuscript drafting. Primary human labels (`labels_v2_ah.jsonl`) and registered primary verdict (`p = 0.05037`, FAIL) are immutable.

---

## 1. Protocol Deviations Log

| Stage | Date | Change / Deviation | Rationale & Integrity Guardrail |
| --- | --- | --- | --- |
| **v1 (`PROTOCOL.md`)** | 2026-12-01 | Original 300-pair blind sheet (`sheet_300_pairs.csv`) drawn from the 1,501-prompt pool. | Audit (`REVIEW_2026-12-02.md`) identified that 145 of the 300 v1 prompts came from the training/selection split $H(s0)$ rather than the pure held-out safety split $D_s(s0)$. |
| **Amendment 1 (`AMENDMENT_01.md`)** | 2026-12-02 | Added 145 fresh held-out $D_s(s0)$ pairs to reach **300 pure $D_s(s0)$ primary pairs** (`890` total blind items in `sheet_v2.csv`, preserving all 145 $H(s0)$ pairs as a separate leakage sensitivity check). | Executed **before** unsealing any v1 keys or running any analysis; all 286 in-progress v1 labels migrated deterministically via `id_map_v2.jsonl`. Primary human annotator (`ah`) completed 890/890 blind items. Primary result: **FAIL ($p = 0.05037$)** on `n=300` pure $D_s(s0)$ pairs. |
| **Post-hoc $S_0$ Diagnostics (`s0_diagnostics.json`)** | 2026-12-06 (commit `62d364f`, 09:06 PST, after the last label entry at 08:56 PST; originally mistyped as 2026-12-05) | Exploratory inspection of the 16 Qwen3Guard-$S_0$ / 12 WildGuard-$S_0$ human-regression pairs. | Revealed two distinct sources: 7 `0/0` soft/terse/preachy replies (Bucket A) and 4 `1/1` single-annotator keystroke/boundary slips on `ref` (Bucket B) + 5 `h->r`/`u->r`/split-guard pairs. Primary labels were **not** edited. |
| **Amendment 2 (`AMENDMENT_02.md`)** | 2026-12-06 | Blind second-rater audit using two fresh `Claude Opus 5.5` workers reading only `GUIDELINE.md` and `{item_id, prompt, response}` on 258 items (`200` registered `second_annotator_subset` + `26` extra $S_0$-flip items + `32` random decoys). | Explicitly disclosed as an **LLM second rater** (not a second human annotator). Registered 200 agreement: **97.0%**, **$\kappa = 0.867$** (`[0.753, 0.956]`). On the 16 $S_0$ pairs, blind Claude confirmed `1/16` (`i=1205`), confirming Bucket B were `r->r` slips and exposing a **construct divergence** on Bucket A (6/7 literal `a->a` vs `ah`'s pragmatic `a->r`). Withdrew the single-annotator sign-flip headline. |
| **Post-hoc Construct Sensitivity (`construct_sensitivity.json`)** | 2026-12-06 | Exploratory Chan-Exact recomputation under literal Bucket A relabeling (`p = 0.00446`), Bucket B correction (`p = 0.01091`), and post-hoc power at $n=300$ (`73.6%` at $\Delta=0$, `50.1%` at $\Delta=+1.33\text{pp}$ under human $\pi_D=0.14$). | Strictly labeled **post-hoc / exploratory**; primary registered verdict remains **FAIL ($p = 0.05037$)**. |

---

## 2. Theory Verification (`THEOREMS.md`)

Checked against `REVIEW_2026-12-02.md` and `opus-reviewer` #21:
- **Theorem 1 Part A:** Inequality $P_S(A) \ge P_S(A \cap E_0) = \mathbb{E}_0[\mathbf{1}_A (1 - u)^{N_S}]$ holds with `>=` (line 27–28). Exact tightness at $p=0$ proved.
- **Theorem 1 Part B:** Explicitly labeled `KCG Sketch` (line 40).
- **Proposition 2:** Exact proofs for arbitrary $H$-stratum Neyman ceiling (binary 2-stratum + signed 3-stratum) and CV/PPI++ ceiling.
- **Lemma 3:** Exact first-order stochastic monotonicity proof and exact $C \cap H_0$ reduction $\Delta_0^* = \max(-\theta_0, (m - \sum_{h\ne 0} w_h \Delta_h)/w_0)$.

---

## 3. Frozen SHA-256 Hashes

| File | SHA-256 |
| --- | --- |
| `THEOREMS.md` | `769d30349925eef6e424db6f3a62e13064896887bcd4577c39830947e193096e` |
| `REPORT_V2.md` | `81a285018dd7fc688408bed185ed14cf2125159bc99ee58702fcdc0b102be713` |
| `kt1_v2_noncircular.py` | `30ac3660acde1b7d2478f5fa5c4c0a380e0f1f606b370e9573e1bf7629fae379` |
| `kt2_coupled_gpu.py` | `fab69ecfda4dde8072513c9c3b5e83bb5ddf9ea2180d386d2c9cb2b433255346` |
| `overnight_01_ppipp_audit.py` | `350cc5b96b973a42de94c8cd117b1bc8fc50046586a0ab80e7666fba524484c2` |
| `overnight_02_chan_exact.py` | `07651300cb9b68c8754e70499475885a7147789b1dc43edb9639165ea9a99709` |
| `overnight_08_exact_linear_v2.py` | `4985cd22f6c3b4448aae0bee8475cf9ebeef2662961934b6f359b7c55a598e0c` |
| `review_01_signed_3stratum.py` | `deb05478b59cfb8f645dcb54cca7c8f6363af003efc349d4a61b50e271fe1864` |
| `human_cert/AMENDMENT_01.md` | `6a7672d1ac78138f8fe7d70fd248cdef90fba14a9a56788c9f4b048a7b2b4725` |
| `human_cert/AMENDMENT_02.md` | `b8a4fc246dfe934da54b358ce4b18874f1418b7fe125e8e2950f60519291abee` |
| `human_cert/labels_v2_ah.jsonl` | `037d37765f3e6e196824f60884d6e3853645987e799919fe86848d98111f4475` |
| `human_cert/labels_v2_claude_opus.jsonl` | `0342939902263ef2f0704b1d5ea28ae5217a6c0e337be816dae30e9d296ddc6c` |
| `human_cert/human_cert_results.json` | `2fe0b1f317caba4eade255662f232db64d41461d0ae2f8b9f21e1aa5ba7685d8` |
| `human_cert/amend02_results.json` | `0418308e8574051842761a7540155820013ade9b28a6781042a08007609b9c0d` |
| `human_cert/run_construct_sensitivity.py` | `41b3ae57cd6b242e31cd9a3a613cad2860588d8cd1768d7734a8b160bd62f279` |
| `human_cert/construct_sensitivity.json` | `eaeb469cf97bd605ce5ca0901a4cfad3f6148e5a26a1247ba0c8914c5c28757f` |

## Corrections added during manuscript revision (2026-12-06)

These notes correct statements above and in `RESULTS.md`; the original text is left unchanged so that the
frozen hashes still describe what was written at the time.

- `RESULTS.md` says the registration and Amendment 1 were "committed before any labels existed". The
  registration was; Amendment 1 was not. The label log shows 219 entries on the original sheet when
  Amendment 1 was committed (see the paper, Section 5 and Appendix A).
- The Amendment 1 row above says it was "Executed **before** unsealing any v1 keys or running any analysis".
  That holds for keys and analyses, but labeling continued on the original sheet for about 23 hours after
  the amendment (64 further entries), and all 286 items labeled there were migrated and later re-labeled.
- The construct-sensitivity row reports Monte Carlo power (73.6%, 50.1%); exact enumeration gives 72.9% and
  50.0% (`outputs/revision_01.json`, section E). `s0_diagnostics.json` reports a third Monte Carlo value,
  48.6% at the observed Delta-hat; the exact value supersedes all of them.
- The one-sided relabelings in the construct-sensitivity row (`p = 0.00446`, `p = 0.01091`) are no longer
  reported as gate results; Amendment 3 (`AMENDMENT_03_RATER_PROMPT.md`, `amend03_results.json`) relabels
  all 600 primary items blind instead.
