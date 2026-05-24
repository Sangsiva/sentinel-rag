# Investigation Agent v2 — What I Didn't Have Time For

Main design: `investigation_agent_v2_design.md`. This page: assumptions, pushback, open questions, LLM use.

## Assumptions

- **Scope is TM alerts.** Plans, typologies (structuring / layering / pattern deviation), and `required_topics` are TM-shaped. Name-screening, KYC, and adverse-media-driven alerts need their own plans. Architecture generalizes (plan = typed DAG); catalogues don't.
- **One design-partner bank** — we co-design the analyst UX, not just the agent.
- **Tool latency dominates the 4–7 min** — must be confirmed before sizing the parallelization budget.
- **Detection-time features available as `DetectionEvidence`** — inline on the alert, or behind an explainability API (one extra plan node, ~50ms). Else an upstream change request.
- **Hundreds of labelled historical alerts** exist for shadow replay.

## What I'd push back on

- **Re-deriving features detection already computed.** Two numbers for the same fact in one investigation is a regulator-facing failure mode. Consume the detection payload; reserve on-the-fly work for what investigation *discovers* (new counterparties, post-alert activity).
- **Live web search as an agent tool.** Adversarial by default (prompt injection in content), non-reproducible, unstructured, citation-fragile. Right answer: vendor APIs (LexisNexis / Refinitiv) for adverse media; ad-hoc OSINT surfaced to the analyst, not improvised by the agent.
- **"Drive fabrication to near-zero."** Achievable for cited factual claims; not for tone or inferential bridging. Define what counts as fabrication before measuring it.
- **Removing the analyst.** MVP target is *reducing analyst time*, not removal. Removal is v3+ with regulator engagement, not an engineering call.
- **Multi-agent**, if proposed. The cost is auditability; this domain cannot pay it.
- **"$3 is too expensive."** Only after we know what an analyst hour costs.

## Questions I'd investigate further

- **Where the 4–7 minutes actually goes.** LLM-bound is a different architecture problem than tool-bound.
- **Whitelist auto-close + tiered investigation for FP economics.** ~90–95% of TM alerts are false positives; v2 pays full investigation cost on every one. Two additions worth scoping: (a) **whitelist auto-close** — deterministic rules close low-risk alerts (long-tenured customer, sub-threshold amount, no sanctions/PEP hit) with a templated cited summary, audit trail, and analyst-sampling backstop; (b) a **lighter LLM application** for low-risk-but-triggered alerts (shorter plan, fewer tools, smaller models). Both are deterministic decision systems with their own MRM treatment — analyst-sampling backstop sized to bound whitelist FN rate (placeholder target <0.1%, quarterly re-validated). Complexity is acceptable because the new tiers are change-controlled like rules engines, not like prompts. Compounds on top of the per-investigation savings in §3.1.
- **Per-stage Haiku vs Sonnet cost/quality curve** — measured, not asserted.
- **Multi-typology alerts.** v2 picks one `plan_id`; real alerts can fire multiple typologies at once. Composite plans vs parallel-converging DAGs — neither shipped.
- **MRM operationalization with the bank** — validator-≠-builder sign-off, re-validation triggers, the `b'` judge as a model in its own right, escalation path separate from engineering on-call.
- **Reviewer automation bias.** Analyst sign-off as backstop fails if the agent trains analysts to rubber-stamp. Fix is product/UX (active disposition, override-rate as leading indicator, forced re-review sampling); thresholds need live data.

## LLM use

I used an LLM as a thinking partner — pressure-testing the eval taxonomy, brainstorming the structural fix for fabrication, drafting prose I then edited. Architectural choices, depth allocation, and tradeoff calls are mine. One significant suggestion I rejected: a multi-agent orchestrator with sub-agents per evidence type — auditability cost outweighed modularity benefit.
