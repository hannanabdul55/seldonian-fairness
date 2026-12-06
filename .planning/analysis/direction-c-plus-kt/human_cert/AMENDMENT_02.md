# Amendment 2: Blind Second-Annotator Audit (`Claude Opus 5.5` under Human Guideline)

- **Annotator:** Fresh, blind `Claude Opus 5.5` workers (zero access to conversation history, keys, primary human labels, or guard labels; reading ONLY `results/labels/refusal/GUIDELINE.md` and their blind shard).
- **Important disclosure:** This is an **LLM second annotator under the human guideline** (not a second human annotator) and must be reported as such in any manuscript.
- **Items (`258` total, `129` pairs, fully shuffled):**
  - `100` registered `second_annotator_subset` pairs (`200` items),
  - `16` total $S_0$-flip pairs (`13` added beyond the registered 100),
  - `16` random primary-$D_s$ decoy pairs.
- **Metrics:** Overall Cohen's $\kappa$ vs. primary human (`ah`) on the 200 registered items; $\kappa$ on the $S_0$-flip + decoy pairs; and blind classification of Bucket A (`0/0` soft refusals) vs. Bucket B (`1/1` boundary/keystroke slips).
