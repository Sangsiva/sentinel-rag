# Investigation Agent v2 — Technical Design Proposal

**Author:** Siva
**Date:** 2026-05-19
**Status:** Draft for review

## TL;DR

- V2 is a **constrained workflow** with LLM steps at decision and synthesis nodes — not a multi-agent system and not a free-running ReAct loop.
- Investigations decompose into **four stages** with parallelized tool calls in stage 2. Target: **<90s and <$0.50 per investigation**, down from 4–7 min / $3.
- **Citation-enforced synthesis** drives fabrication toward zero. No claim appears in the summary without a tool-output span backing it, enforced both at decode time and post-hoc.
- **Versioned, immutable audit trail** keyed by investigation ID. Every prompt, model version, tool call, and analyst action is reproducible months later.
- **Layered evaluation**: component → process → outcome → shadow replay. Process-level evals unblock us from waiting on SAR ground truth, which arrives months late.

---

## 1. Agent architecture and tool design

### 1.1 The choice: workflow with LLM steps

An AML investigation has a known shape — gather evidence, screen parties, enrich context, synthesize, recommend. The variability is in the *contents* of each step, not the *order*. Free-form agentic reasoning buys little here and costs three things we cannot afford in this domain: **latency** (extra LLM turns to decide what to do next), **cost** (larger context, more tool indirection), and **auditability** (a regulator cannot reason about "the agent decided to skip BO this time").

A multi-agent architecture compounds those costs without solving the underlying problem. Inter-agent messaging is its own audit-trail problem, and the failure modes — one agent hallucinating an instruction to another — are strictly worse than the single-agent versions.

**Decision:** v2 is a workflow with four stages, with LLM calls at two of them (Stages 3 and 4). The control flow is code; the reasoning is LLM. Everything else — Stage 1 routing (typology→plan lookup), Stage 2 tool execution, entity normalization inside each tool, conflict detection at Stage 4 — is deterministic code, not an LLM step.

**Cost named:** less adaptive to genuinely novel alert types. Mitigation: a "non-standard" branch in stage 1 that short-circuits to analyst review rather than improvising a new investigation plan.

### 1.2 Stage decomposition

```
        V2 DESIGN — TM plan-based                    ALTERNATIVE — LLM tool selection
        (typologies + bounded LLM authority)         (open ReAct loop)

         ┌───────────────────┐                        ┌───────────────────┐
         │       Alert       │                        │       Alert       │
         └─────────┬─────────┘                        └─────────┬─────────┘
                   │                                            │
         ┌─────────▼─────────┐                        ┌─────────▼─────────┐
  [det.] │ 1. Intake & Rout. │                  [LLM] │   1. Decompose    │◄────────┐
         │ typology_id →     │                        │  LLM picks tools  │         │
         │ plan_id (lookup)  │                        │  from full catalog│         │
         └─────────┬─────────┘                        └─────────┬─────────┘         │
                   │                                            │                   │
         ┌─────────▼─────────┐                        ┌─────────▼─────────┐         │
  [det.] │ 2. Evidence DAG   │                  [det.]│    2. Execute     │         │ fail
         │ parallel, plan-   │                        │  selected tools   │         │ (unbounded —
         │ driven            │                        │                   │         │  LLM re-picks
         └─────────┬─────────┘                        └─────────┬─────────┘         │  tools)
                   │                                            │                   │
         ┌─────────▼─────────┐                        ┌─────────▼─────────┐         │
  [LLM]  │   3. Synthesis    │◄──┐              [LLM] │   3. Synthesis    │         │
         │   cites by ev_id  │   │                    │   writes summary  │         │
         └─────────┬─────────┘   │                    └─────────┬─────────┘         │
                   │             │ fail                         │                   │
         ┌─────────▼─────────┐   │ (≤1 repair)         ┌─────────▼─────────┐         │
         │ 3b. Validation    │───┘                     │ 3b. Validation    │─────────┘
         │   (a) (b) (c)     │ 2nd fail → analyst      │   (a) (b) (c)     │
         └─────────┬─────────┘                         └─────────┬─────────┘
               pass│                                         pass│
         ┌─────────▼─────────┐                        ┌─────────▼─────────┐
  [LLM]  │ 4. Recommendation │                  [LLM] │ 4. Recommendation │
         └─────────┬─────────┘                        └─────────┬─────────┘
                   ▼                                            ▼
            Analyst review                              Analyst review

    LLM authority: none in routing       LLM authority: picks tools every iteration
    Loop start: validation gate          Loop start: validation gate
    Loop target: Synthesis (rewrite)     Loop target: Decompose (re-pick tools)
    Loop bound: ≤1 repair, then analyst  Loop bound: unbounded — LLM keeps trying
    Audit answer: "typology X → plan_v3" Audit answer: "LLM picked tools across K iterations"
```

Stages 3 and 4 use an LLM. Stage 1 is a deterministic lookup (`alert.typology_id → plan_id`). Stage 2 is pure tool orchestration; tools are typed code and can depend on other tools' outputs via the plan DAG. Each stage has typed inputs and outputs and can be evaluated in isolation.

**Where each "reconciliation" job lives.** Combining evidence into facts (entity normalization, cross-tool comparisons, conflict detection) is not a separate LLM stage in this design — each job has a deterministic home:

| Job | Where it lives |
|---|---|
| Entity normalization | Inside the tool that returns the entity |
| Ratio / velocity / threshold features | `DetectionEvidence` from the alert payload (see one-pager) |
| Cross-tool comparisons | Themselves tools, declared `depends_on` in the plan |
| Conflict detection | Typed rule in Stage 4 recommendation logic |

This keeps the LLM's prose responsibility on one stage (Synthesis) — the structural argument in §4.1.

### 1.3 Tool surface

Default to **narrow, single-purpose tools** with structured outputs. They are cheaper to evaluate, cheaper to debug, and easier to version independently. The cost is more tool calls per investigation — accepted, because stage 2 runs them in parallel.

Composite tools only where they save a hot-path round-trip and the composition is stable. One named example: `screen_party` wraps sanctions + PEP + adverse-media for a single entity, because these are always called together and the inputs are identical.

Every tool returns **typed evidence objects** — not free text — with `source`, `source_version`, `timestamp`, `entity_resolved_to`, and a `raw_excerpt` field for citation. This shape is what makes downstream citation enforcement possible.

### 1.4 Stopping condition and ambiguity

The loop is bounded by stage, not by LLM self-assessment. Stage 4 always runs. The agent does not decide "I'm done"; the workflow does.

**"Not sure" is a first-class output.** The agent emits `not_sure → analyst review` when it cannot make a confident recommendation. Two triggers:

- A tool call that the plan declared as required returns `unavailable` (the evidence is missing and cannot be backfilled deterministically).
- A `ConflictMarker` exists in the evidence ledger that no typed rule resolves.

In both cases the agent surfaces what is missing or in conflict and routes to the analyst — it does not silently pick a direction.

### 1.5 Where the LLM has authority — and where it does not

A common alternative gives the LLM open tool-selection authority. That works for general-purpose assistants; it's the wrong tradeoff here, for three reasons:

- **Auditability.** *"Why didn't the agent fetch BO for this alert?"* must have a workflow answer, not an LLM-disposition answer.
- **Eval surface.** Pinning what runs collapses (alert × LLM-selection) into (alert × plan) — stratified calibration becomes tractable.
- **Drift.** Prompt-only selection drifts silently across model updates. A missed sanctions hit is not an acceptable drift mode.

The design therefore removes the LLM from routing entirely. Stage 1 is a deterministic lookup: `alert.typology_id → plan_id`, or `plan_non_standard` (escalates to analyst). No LLM, no judgment, no drift.

```
plan_individual_structuring_v3:
  required_topics: [structuring_typology]
  always:      KYC, Tx, Sanctions, BO, Adverse-media, Typology
  conditional: deep_bo         (if bo.missing_entries > 0)
               bo_pep_overlap  (depends_on: bo, sanctions)
               osint_request   (if entity not in vendor records →
                                surface to analyst, no auto web call)
```

A plan is a typed, versioned DAG; predicates and dependencies are code, not LLM judgment. `required_topics` are enforced at the validation gate (§4.1). The plan registry plus the `typology_id → plan_id` lookup table are versioned artifacts pinned in the manifest. The audit answer is mechanical: *"alert fired with typology X, lookup mapped to plan_v3, here is plan_v3 — eval-gated and version-controlled."*

A plan is a DAG, not a sequence — the executor runs every node whose dependencies are met concurrently, preserving the ~10× fan-out (§3.1). Flexibility lives in adding new plans (peer-reviewed, eval-gated), not in runtime improvisation.

**Cost named:** new typology types without a plan fall through to analyst review. The alternative — letting the LLM improvise — is the v1 failure mode we are leaving behind.

### 1.6 State, evidence accumulation, and context injection

The four stages exchange one typed state object with three regions — immutable inputs, accumulating ledger, session-only context:

```
┌─ Immutable inputs ────────────────────────────────────────┐
│  alert {                                                  │
│    alert_id, subject_customer, triggered_rule,            │
│    pre_computed_signals  ← sanctions/adverse-media etc.   │
│  }                                                        │
│  plan_id   ← chosen at stage 1, pins the DAG to execute   │
│  manifest { prompt_versions, model_snapshot, tool_versions│
│           , plan_id, eval_release }                       │
└───────────────────────────────────────────────────────────┘
┌─ Accumulating, append-only ──────────────────────────────┐
│  evidence_ledger:  [ Evidence, DetectionEvidence,         │
│                      TypologyHit, ConflictMarker ]        │
│                                                     ← stg 2│
│  summary:          { cited_prose }                        │
│                                                     ← stg 3│
│  recommendation:   { decision, reasons, confidence }      │
│                                                     ← stg 4│
│  trace_messages:   [...]              every stage appends │
└───────────────────────────────────────────────────────────┘
┌─ Session context ─────── never enters any LLM prompt ────┐
│  context {                                                │
│    analyst_id, auth_token, investigation_id, tenant_id    │
│  }                                                        │
└───────────────────────────────────────────────────────────┘
```

Per-stage read/write contract:

| Stage | Reads | Writes | LLM sees | LLM does *not* see |
|---|---|---|---|---|
| 1. Intake & Routing | alert | plan_id | (no LLM — deterministic lookup `typology_id → plan_id`) | — |
| 2. Evidence Gathering | alert, plan_id, context | evidence_ledger | (no LLM — DAG executes tools) | — |
| 3. Synthesis | evidence_ledger | summary | evidence_ledger (typed, cited by id) | context, raw tool internals |
| 4. Recommendation | evidence_ledger, summary | recommendation | evidence_ledger, summary | context |

Two properties fall out: every region the LLM sees is reproducible from the manifest, and the evidence_ledger is append-only — no entry is edited, only added. The trail walks backwards from the final summary to the originating tool call without rewriting any node.

**Context injection at tool-call time.** Stage 2 tools execute with session context merged into plan-declared parameters:

```
     Session region              Plan node
   ┌────────────────┐         ┌──────────────┐
   │ auth_token     │         │ tool_name    │
   │ customer_id    │         │ param_a      │
   │ analyst_id     │         │ param_b      │
   │ tenant_id      │         │              │
   └────────┬───────┘         └──────┬───────┘
            │                        │
            └────────► merge ◄───────┘
                         │
                         ▼
                  tool execution

   LLM never sees the session region.
```

Plan picks *what*; session picks *who*. Prompt injection in a tool output cannot escalate to a call against another customer — `customer_id` and `auth_token` came from the session, never from a prompt or a tool output. Chained tool calls use named placeholders (`save_as: "counterparty_set"` upstream → `"$counterparty_set"` downstream); the resolver substitutes from the evidence_ledger at execute time, so the LLM inlines references, never fetched values.

**Sample evidence entry** — a `DetectionEvidence` carried in from the alert payload, not recomputed:

```json
{
  "evidence_id": "ev_000_detection",
  "source": "detection_model",
  "source_version": "tm_rule_engine_2026-05-15",
  "structured_payload": {
    "triggered_rule": "structuring_threshold_500k",
    "rule_features_used": [
      {"name": "cash_deposits_in_7d",     "value": 3,    "threshold": 3},
      {"name": "income_vs_deposit_ratio", "value": 0.80, "threshold": 0.5}
    ],
    "detection_score": 0.91
  }
}
```

Stage 3 (Synthesis) then writes a sentence such as:

> *"Subject made three cash deposits within seven days, exceeding the 75% income threshold used by the detection rule [ev_000_detection]."*

The `[ev_000_detection]` citation is the link the audit trail follows back to the exact source, version, and timestamp — the data the regulator will ask about months later.

---

## 2. Evaluation and guardrails

### 2.1 The AML eval problem

Three constraints make standard supervised eval insufficient. Labels are **scarce** (a small fraction of alerts ever become SARs), **delayed** (months between alert and confirmed outcome), and **sometimes wrong** (analysts disagree with each other; production analysts miss true positives). A v2-vs-v1 comparison that waits on SAR ground truth would block every release for a year.

The response is to evaluate at multiple levels, only one of which depends on outcome truth.

### 2.2 Four evaluation layers

| Layer | What it measures | Labels from | Cadence | Used for |
|---|---|---|---|---|
| **Component** | Each tool/extraction step in isolation | Synthetic + curated | Every commit | Unit-test equivalent |
| **Process** | Did the agent gather the right evidence and surface the right conflicts? | Analyst rubric, plus implicit signals from edits, regenerations, and overrides on the live workflow — no outcome required | Pre-release + continuous | Release gate |
| **Outcome** | Close/escalate vs. analyst decision (and, eventually, SAR result) | Production analysts; delayed SAR data | Continuous | Drift detection |
| **Shadow replay** | Run v2 on historical alerts; diff vs. v1 and analyst decisions | Historical archive | Pre-release | Release gate |

Component-level evals run in CI on every commit. Deterministic components (Stage 1 lookup, Stage 2 tools, typology detectors) use plain unit tests; LLM-emitting components (Stage 3 prose, the `b'` judge) use LLM-as-judge frameworks (G-Eval-style scoring under DeepEval or equivalent) against curated cases and planted-error fixtures, complementing the deterministic check (b) gate.

The unlock is **process evaluation**. An analyst can score "did the agent find the correct counterparty and surface the right adverse-media article" today, without knowing whether the alert is ultimately a SAR. That gives a fast, labeled signal that correlates with outcome quality without depending on it.

### 2.3 Metrics that matter

- **Citation faithfulness** — every claim in the summary resolves to a ledger entry whose source supports the claim. This is a *hard constraint*, not a quantity to optimize.
- **Evidence recall** — of the evidence an analyst would have surfaced, what fraction did the agent surface? Measured per stage.
- **Recommendation calibration** — when the agent says "close," how often does the analyst agree? Stratified by alert type and by customer segment (individual vs. corporate behave very differently), because aggregate calibration hides the failure modes that matter.
- **Conflict-surfacing rate** — when sources disagree, does the agent flag it or paper over it? Measured against a planted-conflict set.

### 2.4 Metrics to distrust

- **Raw analyst agreement** as a quality proxy. Analysts are the baseline, not ground truth — they have bias, fatigue, and miss rates of their own. An agent that perfectly matches analysts inherits all their errors.
- **Aggregate accuracy.** Alert types are not uniform. A model that does well on the most common type and badly on a rare-but-high-stakes type can look fine in aggregate.
- **Cost without a quality control.** An agent that escalates everything is cheap to operate and useless.

### 2.5 Guardrails

**Pre-deploy gates** (release blocks if any fail):

- Citation faithfulness above threshold on the held-out set
- Shadow replay diff against v1 within tolerance
- No regression on the red-team set (planted hallucinations, ambiguous-evidence cases, prompt-injection attempts in externally-sourced text)

**Runtime guardrails:**

- Schema validation on every tool output; failures degrade gracefully (mark evidence missing) rather than crash
- **Deterministic preprocessing for value-typed content** — currency normalization, date formatting, threshold comparisons — done outside the LLM. The model is never asked to format or compute numbers it does not need to reason about, which removes a frequent fabrication mode.
- PII redaction on any externally-sourced text (vendor adverse-media bodies, OSINT artifacts attached by analysts) before it enters any prompt
- Prompt-injection detection on the same — externally-sourced text is the only untrusted input class. Live web search is *not* an agent tool (see one-pager); adverse-media content from vendor APIs is treated as untrusted-by-default
- Hard model-version pin per investigation manifest

**Regression catch.** Every release runs against a versioned eval suite (DeepEval / G-Eval) in CI; the same evaluators run continuously on production LLM traces captured by Langfuse (self-hosted) — drift in citation faithfulness, in the `b'` judge's false-pass rate, or in any monitored signal is alerted before analysts complain. The continuously refreshed shadow set is sampled from those same Langfuse traces. We do not rely on smoke tests in staging.

---

## 3. Production concerns

### 3.1 Latency and cost

Current: 4–7 minutes, ~$3 per investigation. Target: **<90 seconds, <$0.50**.

How we get there:

- **Parallel evidence gathering** (stage 2). The current single-prompt ReAct loop almost certainly serializes tool calls that have no dependency on each other. KYC, sanctions, adverse media, BO, and the typology detectors can all run concurrently — on the order of ~10 concurrent fan-outs per investigation in a typical alert shape. This is likely the single largest win, and the one with the cleanest implementation cost.
- **Model right-sizing.** Use the smallest model meeting each stage's quality bar — Haiku for extraction-heavy sub-tasks inside individual tools (parsing KYC fields, scoring whether an article mentions a party negatively); reserve Sonnet for stages 3 and 4 where reasoning quality matters. Smaller models with comparable quality also bring throughput headroom when alert volume spikes. Stage 1 has no LLM at all — a typology→plan lookup is faster and cheaper than any model.
- **Tool-output caching** keyed by `(entity, source, day)`. The same customer hit by multiple alerts in a week should not re-pay for KYC lookups.
- **Provider-side prompt caching.** The static parts of every LLM call — system prompt, schema definitions, plan descriptions — don't change across investigations. Anthropic prompt caching (or equivalent) cuts their input-token cost to ~10% on cache hit and lowers time-to-first-token. With a ~3k-token static base, this compounds significantly at production scale.
- **Prompt-size reduction by decomposition + condensed views.** Today's mega-prompt stuffs everything into one context. Decomposed stages each see only what they need; aggregate token cost drops sharply. For long evidence ledgers (many counterparties, deep BO trees), Stage 3 sees a *typed condensed view* — `{evidence_id, source, key_fields}` per entry — by default, with full payloads available via citation lookup. Condensation is deterministic code, not LLM summarization, so no fabrication risk is introduced.

**Cost named:** caching introduces staleness risk. Sanctions list additions must never be served from a cached miss. Per-source TTLs handle this — sanctions ~0, KYC days, adverse-media hours — and the synthesis stage refuses to cite stale data without flagging the staleness explicitly.

### 3.2 Observability — what an SRE needs at 2 am

A per-investigation timeline view, one URL from any bad summary, showing:

- Every stage with latency and status
- Every tool call with input, output, source version, and timing
- Every LLM call with full prompt, response, model version, and token counts
- Every analyst action — viewed, edited, overridden, signed
- Manifest pinning prompt versions, model snapshot IDs, tool versions

The non-negotiable property: from a complaint at 2 am, the on-call can reach the exact bytes the LLM saw within two clicks.

Three concerns split cleanly across three pieces of infrastructure:

| Layer (substrate) | What it catches | Example signals |
|---|---|---|
| **LLM traces** — Langfuse or Phoenix (OpenTelemetry, self-hosted) | Model-level issues, eval drift, prompt anomalies | Per-stage prompts + responses, token counts, per-stage latency, `b'` judge false-pass drift, citation-faithfulness regression, prompt-version anomalies |
| **System metrics** — Prometheus-compatible TSDB | Infrastructure issues, throughput, cost | p99 latency, tool API error rate, queue depth, cost per investigation, cache hit rate, container restarts |
| **Dashboards + alerts** — Grafana | The 2am UX | One-URL-per-investigation timeline, SLO breach pages, per-tenant cost view, drift alerts wired to LLM-trace signals |

The LLM-trace and metrics layers solve different problems — *what did the model do on this request* vs *how is the system trending* — and conflating them is a common production mistake. Self-hosting both matters in a regulated context: prompts contain customer data and cannot ship to a SaaS in another region.

### 3.3 Failure modes

| Failure | Behavior |
|---|---|
| Tool timeout | Mark evidence missing in the ledger; downstream stages aware of the gap; never fabricate around it |
| Tool returns schema-violating output | Retry once with strict re-prompt; on second failure, mark as missing |
| Summary fails validation gate | One repair pass with stricter prompt naming the failing check (a/b/c); on second failure, fall to `not_sure → analyst review`. Draft and failure reason are recorded in the trace. |
| LLM returns garbage or refuses | Retry with simpler prompt; on second failure, surface "agent could not complete — analyst review required" |
| Stale upstream data source | Freshness metadata on every tool output; synthesis flags stale citations explicitly |
| Externally-sourced text contains adversarial content (vendor adverse-media body, analyst-attached OSINT) | Prompt-injection detector runs before content enters any LLM stage; live web search is not an agent tool |

The unifying principle: **the agent fails loudly to the analyst, not silently into the summary.**

### 3.4 Versioning for regulated decisions

Every investigation is pinned to a **manifest**:

```
investigation_id: INV-2026-05-19-00471
plan_id:          plan_individual_structuring_v3
prompt_versions:  {synth: v9, recommend: v3}
plan_lookup_table_version: 2026-05-12-r2
model_snapshot:   claude-sonnet-2026-04-15
tool_versions:    {kyc: 3.2, sanctions: 2026-05-18, adverse_media: 1.8,
                   bo_pep_overlap: 0.8, ...}
eval_release:     2026-05-12-r3
```

Months later, given an investigation ID, we can reproduce the exact stack that produced it. This is the answer when a regulator asks "how did the system decide this on May 19th?"

**Zero-downtime tool updates with manifest preservation.** Tool implementations are versioned and content-addressable; publishing a new version pins it in the next manifest while in-flight investigations finish on the prior version. No service restart is required to roll a tool fix, and reproducing an old investigation always loads the version recorded in its manifest. This matters because a regulated-decision system cannot tolerate the failure mode of *"we shipped a hotfix and now we can't reproduce yesterday's run."*

**Change control wraps the technical pinning.** Every manifest-field change is gated by the validator-≠-builder workflow (see one-pager MRM gap). Re-validation is triggered by: `model_snapshot` change, any prompt-version bump beyond patch, `plan_lookup_table_version` change, or `eval_release` change. Patch-level tool fixes follow normal change control but don't necessarily require full re-validation. Bit-for-bit LLM reproducibility additionally requires `temperature: 0` (or seed-pinned sampling where the provider exposes it) — pinning the model snapshot alone is necessary but not sufficient. Per-evidence `source_version` and `timestamp` pin the data dimension; per-manifest fields pin the code dimension.

### 3.5 Rollout

A regulated-decision system does not switch from "v1 in production" to "v2 in production" overnight. The architecture supports a four-phase rollout where blast radius increases only as evidence accumulates.

| Phase | Duration | Behavior | Blast radius | Produces |
|---|---|---|---|---|
| **1. Shadow** | ~4 weeks | Agent runs on every alert; output is logged, not shown to analyst | Zero | Bootstrapped process-eval label set; statistical non-inferiority vs v1 |
| **2. Canary** | ~4 weeks | Agent runs on ~5% of low-risk alert types; output shown as advisory; analyst can use or ignore. Active-disposition UX and override-rate monitoring active | Small | Validated automation-bias controls; small-scale calibration |
| **3. Limited rollout** | ~8 weeks | Expand to specific alert types where eval is strongest (e.g., TM structuring first — typology detectors most validated) | Medium | First MRM validator sign-off; eval results across an alert subset |
| **4. Full in-scope** | continuous | Across all TM alert types in scope (per companion one-pager assumption) | Full | Steady-state monitoring; quarterly MRM review |

Each phase has explicit entry criteria — eval thresholds from §2.2 met, MRM sign-off where applicable, no open citation-faithfulness regression — and explicit rollback triggers: override-rate drift, validation-gate failure spike, eval regression on the shadow set. Phase advancement is a re-validation event under MRM (see one-pager).

The shadow phase does double duty. It produces the labelled analyst-disposition data that the process-eval release gate (§2.2) requires, while proving statistically that v2 would have done at least as well as v1 on real alerts — before any analyst sees the agent's output. That is the operational answer to *"how do we know v2 > v1?"* from §2.1, executed on real data with zero exposure risk.

---

## 4. Safety, hallucination, and auditability

### 4.1 Driving fabrication toward zero

The v1 problem — the agent occasionally fabricates supporting evidence in summaries — is not a prompt problem. It is a **structural** one, and prompt-only fixes are a treadmill. The structural answer is to keep all data **typed and deterministically produced**, then constrain the only prose-writing LLM step to cite the typed data by id.

**The mechanism, end-to-end:**

1. Stage 2 produces typed evidence objects (shapes in §1.6). Nothing else.

2. Stage 3 (synthesis) reads the typed evidence_ledger and writes a *draft* narrative under a constrained output schema: every sentence in the "facts" section of the summary must carry a `[evidence_id]` citation that resolves to a ledger entry.

3. The **validation gate** sits between the draft and the persisted summary. All gating checks must pass before the summary becomes state Stage 4 reads:

   | Check | Method | Catches | Gates? |
   |---|---|---|---|
   | (a) | Decode-time structural | Missing or broken citations | **yes** |
   | (b) | Content match — deterministic | Wrong number, wrong entity in a real citation | **yes** |
   | (b′) | LLM judge — monitored | Paraphrase drift, aggregation claims | no — MRM-tracked signal only |
   | (c) | `required_topics` from plan | Grounded summary that doesn't answer the alert | **yes** |

   Check (b) works because evidence is typed JSON: extract every number / date / entity / amount from the sentence, normalize (`NT$1.44M ≡ 1,440,000`), and require each to appear in the cited evidence's payload. The LLM judge in (b′) handles residual cases without typed atoms — its measured false-pass rate is reported under MRM (see one-pager), but it does not gate. Check (c) is the difference between *"no fabrication"* and *"actually answers the alert."*

   Failure path: one repair pass naming the failing check; on second failure → `not_sure → analyst review`.


There is exactly **one** LLM step in the data path that writes prose (Stage 3). It reads typed JSON, emits cited sentences, and is bounded by schema validation. The only other LLM step (Stage 4 recommendation) emits a typed object, not free text. Stage 1 has no LLM — routing is a deterministic typology→plan lookup.

**Proof obligation.** A citation-faithfulness eval runs on every release against a held-out set that includes planted hallucinations. The numbers are tracked over time and visible to the team.

**Cost named:** the system is more brittle on evidence types it has no tool for. If we cannot source it, we cannot cite it, and we cannot say it. Accepted: in a regulated, adversarial domain, silence is better than confident error.

### 4.2 Audit trail — what regulators need

The audit record per investigation is **append-only, immutable, and tamper-evident**. It contains:

- The original alert and the upstream detection signals
- The full manifest (versions of prompts, model, tools, eval release)
- The complete tool-call log: inputs, outputs, source versions, timestamps, and any declared upstream dependencies
- The complete LLM-call log: prompts, responses, model versions
- The full evidence ledger, including entries marked unavailable and the reason
- The final summary, with each claim's citation resolvable to its ledger entry
- Every analyst interaction: viewed, edited, overridden, signed off — with timestamps and identity
- A hash chain over the above, so tampering is detectable

Storage is append-only object storage with retention matched to the bank's regulatory schedule.

### 4.3 Accountability

Stated plainly, because ambiguity here is a liability:

- The **bank** is accountable to the regulator for the investigation outcome.
- The **analyst** is accountable for the decision they sign off on.
- The **vendor** (us) is accountable for the system behaving as documented — including the citation guarantees and the audit trail.
- The **agent** is never the accountable party. This is why analyst sign-off remains in v2 even as the agent gets faster and better. The target is *reducing analyst time per alert*, not removing the analyst.

### 4.4 The tension: decisive vs. citable

The agent is **decisive about recommendations** and **conservative about facts**. "Escalate to L2" is a confident routing decision the agent should make. "X owns 23% of Y" is a fact that appears in the summary only if a sourced BO record supports it. Where evidence is missing, the summary says so — `"BO information for entity Z could not be obtained from <source> as of <timestamp>"` — rather than guess.

Decisiveness comes from confident routing over the evidence we have, not from confident assertions about evidence we do not.

---

*Caveats, assumptions, known gaps, what I'd push back on if this were a real project, and how I used an LLM — see the companion one-pager (`investigation_agent_v2_one_pager.md`).*
