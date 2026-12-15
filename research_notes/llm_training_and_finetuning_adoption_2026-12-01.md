# Industry Adoption of LLM Training & Fine-Tuning (Research Note)

*Compiled: 2026-12-01*

## Executive Summary

While enterprise generative AI adoption is widespread (~65%–88% depending on survey scope), **training or fine-tuning LLM weights in production remains a minority pattern**:

- **Pre-training frontier base LLMs from scratch:** ~5–20 organizations globally (<1%–3% of enterprises).
- **Fine-tuning / post-training in enterprise *production*:** ~9%–10% of enterprise production deployments (Menlo Ventures).
- **Fine-tuning across *all* stages (incl. R&D / pilots among ML-mature orgs):** up to ~43% of surveyed AI/ML organizations (Scale AI).
- **RAG & prompting (no weight updates):** ~51%–60%+ of enterprise production deployments—roughly a 5:1 preference over fine-tuning for standard corporate use cases.
- **Open-weight derivative ecosystem:** Thousands of organizations and developers contributing to >3 million public models on Hugging Face Hub (crossed 2M in late 2025, 3M in August 2026), dominated by LoRA/PEFT adapters and fine-tunes of base families (Qwen, Llama, Mistral, etc.).

---

## Breakdown by Customization Tier

| Tier | Adoption / Scale | Primary Sources | Notes |
| :--- | :--- | :--- | :--- |
| **Frontier pre-training from scratch** | ~5–20 labs globally (<1%–3% of enterprises) | Epoch AI; Stanford HAI AI Index | Requires massive compute clusters and capital (OpenAI, Anthropic, Google, Meta, xAI, DeepSeek, Alibaba, Mistral, etc.). |
| **Production fine-tuning / post-training** | ~9%–10% of enterprise production deployments | Menlo Ventures (*State of Generative AI in the Enterprise*) | Grouped with RL and tool-use optimization as "frontier team" techniques rather than mainstream enterprise practice. |
| **Any-stage fine-tuning (AI/ML-forward orgs)** | ~43% of surveyed AI/ML organizations | Scale AI (*AI Readiness Report*) | Includes R&D, pilots, and specialized ML teams (compared to 65% using models out-of-the-box and 38% using RAG). |
| **RAG + prompt engineering** | ~51%–60%+ of enterprise production deployments | Menlo Ventures; a16z CIO & Enterprise AI Surveys | Dominant default because updating vector indexes/prompts avoids retraining pipelines, weight lock-in, and stale knowledge. |
| **Open-weight fine-tuning ecosystem** | Thousands of orgs; >3M public models | Hugging Face Hub (*Anatomy of a Machine Learning Ecosystem*, 2025; Spring 2026 State of Open Source; Hub milestone, Aug 2026) | Driven largely by LoRA/PEFT fine-tunes, adapters, and task-specific checkpoints rather than new base models. |

---

## Why Survey Figures Diverge (~9%–10% vs. ~43%)

1. **Denominator & deployment stage:** Scale AI surveys AI/ML-forward teams across experimentation and production, whereas Menlo Ventures measures enterprise *production* deployments across broader corporate buyers.
2. **2025–2026 enterprise pullback from heavy fine-tuning (a16z):** As frontier base models gained much larger context windows and stronger reasoning/instruction-following, a16z CIO surveys found large risk-averse enterprises shifted away from maintaining custom weights toward long-context prompting, RAG, and multi-model routing.
3. **Who *does* fine-tune or post-train in production?**
   - **Frontier & open-weight model labs (~10–20 orgs):** Heavy SFT, DPO, RLHF, and RL post-training for safety, refusal calibration, and reasoning. Small headcount, massive downstream blast radius.
   - **AI-native startups & high-volume vertical apps:** Fine-tuning smaller open-weight models (via LoRA/PEFT or distillation) for unit economics, lower latency, strict structured output (e.g., JSON/tool schemas), or domain tone.
   - **Regulated / data-sovereign enterprises (finance, healthcare, defense, legal):** Fine-tuning and self-hosting open-weight models inside private VPCs/lakehouses (e.g., Databricks, AWS Bedrock, GCP Vertex AI) where sending sensitive PII/IP to third-party APIs is restricted.
4. **Reinforcement Fine-Tuning (RFT) / RL post-training:** Public enterprise surveys do not yet report a standalone adoption percentage for RFT; Menlo Ventures folds RL into the ~10% "frontier builder" segment alongside fine-tuning.

---

## Implications for Behavioural Certification (`seldonian-fairness-1`)

- **Avoid overclaiming enterprise weight-training prevalence:** Framing motivation around "most companies train/fine-tune their own LLMs" is vulnerable to reviewer pushback given the ~9%–10% enterprise production rate.
- **Stronger framing:** Behavioural rate certification applies to **two complementary groups**:
  1. **Model providers and regulated/vertical fine-tuners** (the frontier/open-weight labs + the ~10% of enterprise deployments modifying weights), where post-training directly shifts refusal, harm, or compliance rates at scale.
  2. **The ~90% deploying prompted, RAG, or agentic *policies*:** Because the Seldonian certification framework certifies *policy behaviour rates* regardless of whether the policy changes via fine-tuning, system-prompt edits, guardrails, or agent harnesses (e.g., AgentDojo), the addressable scope covers any organization shipping an LLM policy with a behavioural SLA.

---

## Sources & References

1. **Menlo Ventures** — *The State of Generative AI in the Enterprise* report series (2024–2025), `menlovc.com`. (Reports ~51% RAG adoption vs. ~9%–10% fine-tuning/post-training in enterprise production deployments.)
2. **Andreessen Horowitz (a16z)** — *Enterprise AI / CIO Survey* series (2024–2026), `a16z.com`. (Documents the enterprise shift away from heavy fine-tuning toward long-context prompting, RAG, and model routing, contrasted with AI-native startups fine-tuning open-weight models for unit economics.)
3. **Scale AI** — *AI Readiness Report*, `scale.com`. (Reports 65% out-of-the-box usage, 43% fine-tuning, and 38% RAG among surveyed AI/ML organizations.)
4. **McKinsey & Company** — *The State of AI* Global Survey (2025–2026), `mckinsey.com`. (Reports ~65%–88% organizational GenAI adoption across functions; does not break out fine-tuning percentages separately.)
5. **Stanford HAI** — *AI Index Report* (2025–2026), `hai.stanford.edu` / `stanford.edu`. (Tracks corporate AI adoption, closed-vs-open performance convergence, and frontier model developer concentration.)
6. **Epoch AI** — *Notable & Frontier AI Models Database*, `epoch.ai`. (Tracks the small concentration of ~5–20 global labs training frontier-scale base models.)
7. **Hugging Face** — *Anatomy of a Machine Learning Ecosystem: 2 Million Models on Hugging Face* (Aug 2025), *Spring 2026 State of Open Source*, and Hugging Face Hub 3M public models milestone (Aug 2026), `huggingface.co`.
8. **Databricks** — *State of Data + AI* / Enterprise AI tokenomics & lakehouse fine-tuning documentation (2025–2026), `databricks.com`.
