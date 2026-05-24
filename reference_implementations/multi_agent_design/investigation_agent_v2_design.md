# Investigation Agent v2 — Technical Design Proposal

## TL;DR

- **Workflow, not agent loop.** LLM at the reasoning stages (3 synthesis, 4 recommendation); small models for typed extraction inside Stage 2 tools.
- **Four stages**, parallel Stage 2. Target: <90s, <$0.50 (from 4–7 min / $3).
- **Citation-enforced synthesis**; validation gate drives fabrication toward zero.
- **Versioned immutable audit trail** keyed by investigation ID; reproducible months later.
- **Four eval layers** — component, process, outcome, shadow replay — unblocking SAR-truth latency.

---

## 1. Agent architecture and tool design

### 1.1 The choice: workflow with LLM steps

An AML investigation has a known shape — gather, screen, enrich, synthesize, recommend. Variability is in the *contents*, not the *order*. Free-form agentic reasoning costs **latency** (extra LLM turns), **cost** (larger context), and **auditability** (a regulator cannot reason about *"the agent skipped BO this time"*).

The complexity exists either way; the question is where it lives. v2 puts it in deterministic, testable, version-controlled code (plan DAGs, manifests, eval layers). Multi-agent puts it in LLM control flow — the one place a regulator cannot audit.

**Decision:** v2 is a workflow with four stages, LLM at Stages 3 and 4 only. Control flow is code; reasoning is LLM. Stage 1 routing, Stage 2 execution, entity normalization within tools, and conflict detection against the ledger are deterministic; Stages 3 (synthesis) and 4 (recommendation) are LLM but emit constrained outputs — cited prose and a typed enum respectively.

**Cost named:** less adaptive to novel alert types. Mitigation: `plan_non_standard` in Stage 1 short-circuits to analyst review.

### 1.2 Stage decomposition

```
   V2 — TM, typology-routed (chosen)               Alternative — LLM tool-selection (rejected)
   ┌───────────────────┐                           ┌───────────────────┐
   │       Alert       │                           │       Alert       │
   └─────────┬─────────┘                           └─────────┬─────────┘
             │                                               │
   ┌─────────▼─────────┐                           ┌─────────▼─────────┐
[d]│ 1. Intake & Rout. │ typology_id→plan (lookup) │ 1. Tool Selection │ [LLM]
   └─────────┬─────────┘                           └─────────┬─────────┘
             │                                               │
   ┌─────────▼─────────┐                           ┌─────────▼─────────┐
[d]│ 2. Evidence DAG   │ parallel, plan-driven     │ 2. Tool Execution │ [code]
   └─────────┬─────────┘                           └─────────┬─────────┘
             │                                               │  (loop: LLM
   ┌─────────▼─────────┐                                     │   picks next
[L]│   3. Synthesis    │◄──┐ cites by ev_id                  │   tool, k× …)
   └─────────┬─────────┘   │ fail (≤1 repair;      ┌─────────▼─────────┐
             │             │  2nd → analyst)    [L]│   3. Synthesis    │◄──┐
   ┌─────────▼─────────┐   │                       └─────────┬─────────┘   │
   │ 3b. Validation    │───┘                                 │             │
   │   (a) (b) (c)     │                           ┌─────────▼─────────┐   │
   └─────────┬─────────┘                           │ 3b. Validation    │───┘
         pass│                                     │   (a) (b) (c)     │
   ┌─────────▼─────────┐                           └─────────┬─────────┘
[L]│ 4. Recommendation │ typed enum + rules              pass│
   └─────────┬─────────┘                           ┌─────────▼─────────┐
             ▼                                  [L]│ 4. Recommendation │
      Analyst review                               └─────────┬─────────┘
                                                             ▼
                                                      Analyst review

   [d]=deterministic  [L]=LLM
```

v2 is chosen because the TM alert payload carries a typology — routing has a *correct* deterministic answer and giving it to an LLM is gratuitous risk (see §1.5).

### 1.3 Tool surface

Default to **narrow, single-purpose tools** with structured outputs — cheaper to evaluate, debug, and version independently. The cost (more tool calls per investigation) is accepted because stage 2 runs them in parallel. Composite tools only where they save a hot-path round-trip and the composition is stable.

Every tool returns **typed evidence objects** — not free text — with `source`, `source_version`, `timestamp`, `entity_resolved_to`, and `raw_excerpt`. This shape is what makes downstream citation enforcement possible.

**v1's live web-search tool is removed.** Web content is adversarial by default (prompt-injection embedded in pages), non-reproducible (results change between calls), and citation-fragile (URLs rot, breaking audit). Adverse media comes from typed vendor APIs (LexisNexis / Refinitiv); ad-hoc entity research is surfaced to the analyst as an OSINT request rather than improvised by the agent. Cost named in the one-pager.

### 1.4 Stopping condition and ambiguity

The loop is bounded by stage, not by LLM self-assessment — the agent does not decide it's done. The workflow always terminates, either at Stage 4 or by short-circuit to analyst review (validation-gate second failure, required tool `unavailable`, `plan_non_standard`, or a `ConflictMarker` in the ledger with no typed resolution rule). **"Not sure" is a first-class output**, never a silent direction-pick.

### 1.5 Where the LLM has authority — and where it does not

Stage 1 is a deterministic lookup: `alert.typology_id → plan_id`, or `plan_non_standard`. A plan is a typed, versioned DAG of `always` and `conditional` tool nodes — predicates and `depends_on` are code; each plan declares `required_topics` enforced at the validation gate (§4.1). Dependency-satisfied nodes run concurrently (~10× fan-out, §3.1). Flexibility lives in adding new plans (peer-reviewed, eval-gated), not runtime improvisation.

**Cost named:** new typologies without a plan escalate to analyst review. The alternative — LLM improvisation — is v1's failure mode.

### 1.6 State, evidence accumulation, and context injection

One typed state object across stages, three regions: **immutable inputs** (`alert`, `plan_id`, `manifest`), **append-only ledger** (Evidence / DetectionEvidence / TypologyHit / ConflictMarker entries, plus `summary`, `recommendation`, trace), and **session context** never in any prompt (`analyst_id`, `auth_token`, `investigation_id`, `tenant_id`). The ledger walks backwards from any summary claim to the originating tool call without rewriting.

**Context injection at tool-call time.** Session context merges into plan-declared parameters before each Stage 2 call:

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

Plan picks *what*; session picks *who*. Prompt injection in a tool output cannot escalate against another customer — `customer_id` and `auth_token` come from the session, never from a prompt.

---

## 2. Evaluation and guardrails

### 2.1 The AML eval problem

Three constraints make standard supervised eval insufficient. Labels are **scarce** (a small fraction of alerts ever become SARs), **delayed** (months between alert and confirmed outcome), and **sometimes wrong** (analysts disagree with each other; production analysts miss true positives). A v2-vs-v1 comparison that waits on SAR ground truth would block every release for a year.

The response is to evaluate at multiple levels, only one of which depends on outcome truth.

**Eval-set composition matches the constraints.** Three complementary sources:

- **Synthetic fixtures** with planted errors — number swaps, entity swaps, conflict insertions, prompt-injection attempts in adverse-media bodies. Cheap to author, gives adversarial coverage of known failure modes.
- **Curated alerts** scored by senior analysts against a written process rubric. ~50–100 alerts per release is the realistic throughput bottleneck and is the binding constraint on release cadence — worth naming because the rest of the eval design hangs on it.
- **Production-sampled alerts** via Langfuse trace sampling, stratified by alert type and customer segment so distribution drift surfaces in the eval set automatically.

Each source covers a different failure mode; none alone is sufficient. The combined set is versioned alongside the release (see `eval_release` in §3.4).

### 2.2 Four evaluation layers

| Layer | What it measures | Labels from | Cadence | Used for |
|---|---|---|---|---|
| **Component** | Each tool/extraction step in isolation | Synthetic + curated | Every commit | Unit-test equivalent |
| **Process** | Did the agent gather the right evidence and surface the right conflicts? | Analyst rubric, plus implicit signals from edits, regenerations, and overrides on the live workflow — no outcome required | Pre-release + continuous | Release gate |
| **Outcome** | Close/escalate vs. analyst decision (and, eventually, SAR result) | Production analysts; delayed SAR data | Continuous | Drift detection |
| **Shadow replay** | Run v2 on historical alerts; diff vs. v1 and analyst decisions | Historical archive | Pre-release | Release gate |

The unlock is **process evaluation**. An analyst can score "did the agent find the correct counterparty and surface the right adverse-media article" today, without knowing whether the alert is ultimately a SAR — a fast labeled signal that correlates with outcome quality without depending on it.

### 2.3 Metrics that matter — and which to distrust

What to track:

- **Citation faithfulness** — every claim in the summary resolves to a ledger entry whose source supports it. *Hard constraint*, not a quantity to optimize.
- **Evidence recall** — of evidence an analyst would have surfaced, what fraction did the agent? Per stage.
- **Recommendation calibration** — when the agent says "close," how often does the analyst agree? Stratified by alert type and customer segment (individual vs. corporate behave differently); aggregate calibration hides the failure modes that matter.
- **Conflict-surfacing rate** — when sources disagree, does the agent flag it or paper over it? Against a planted-conflict set.

What to distrust: **raw analyst agreement** (analysts are the baseline, not ground truth — matching them inherits their misses); **aggregate accuracy** (hides regressions on rare-but-high-stakes alert types); **cost without a quality control** (an agent that escalates everything is cheap and useless).

### 2.5 Guardrails

**Pre-deploy gates** (release blocks on any fail): citation-faithfulness threshold on held-out, shadow-replay diff within tolerance, no regression on the red-team set (planted hallucinations, ambiguous evidence, prompt-injection in externally-sourced text).

**Runtime guardrails:**

- Schema validation on every tool output; failures degrade gracefully (mark missing).
- **Deterministic preprocessing** for value-typed content (currency, dates, thresholds) — the LLM never formats or computes numbers, removing a fabrication mode.
- PII redaction + prompt-injection detection on externally-sourced text (vendor adverse-media, analyst OSINT) — the only untrusted input class. Live web search is not an agent tool (see one-pager).
- Hard model-version pin per investigation manifest.

**Regression catch.** Every release runs a versioned eval suite (DeepEval / G-Eval) in CI; the same evaluators run continuously on production LLM traces captured by Langfuse (self-hosted) — drift in citation faithfulness or any monitored signal alerts before analysts complain. The continuously refreshed shadow set samples from those Langfuse traces.

---

## 3. Production concerns

### 3.1 Latency and cost

Current: 4–7 minutes, ~$3 per investigation. Target: **<90 seconds, <$0.50**.

- **Parallel evidence gathering** in Stage 2 — ~10× fan-out vs v1's serialized ReAct loop; single largest win.
- **Model right-sizing** — Haiku for extraction sub-tasks, Sonnet for Stages 3–4, no LLM at Stage 1.
- **Tool-output caching** keyed by `(entity, source, day)`; per-source TTLs (sanctions ~0, KYC days, adverse-media hours) bound staleness.
- **Provider-side prompt caching** — static system prompt, schemas, plan descriptions hit Anthropic cache at ~10% input cost.
- **Decomposition + condensed views** — Stage 3 sees typed `{evidence_id, source, key_fields}` by default, full payloads via citation lookup. Deterministic code, no fabrication risk.

### 3.2 Observability

Per-investigation timeline view, one URL from any bad summary, surfacing every stage, tool call, LLM call, analyst action, and the manifest. From a 2am complaint, on-call reaches the exact bytes the LLM saw in two clicks. Three layers, separated:

| Layer | Substrate (self-hosted) | Catches |
|---|---|---|
| LLM traces | Langfuse / Phoenix | Prompts + responses, tokens, `b'` judge drift, citation-faithfulness regression |
| System metrics | Prometheus | p99 latency, tool API error rate, queue depth, cost/investigation, cache hit rate |
| Dashboards + alerts | Grafana | Timeline URL, SLO pages, drift alerts wired to trace signals |

Self-hosted is non-negotiable — prompts contain customer data.

### 3.3 Failure modes

| Failure | Behavior |
|---|---|
| Tool timeout / unavailable / stale source | Mark evidence missing or flag stale citation; downstream aware; never fabricate around the gap |
| Tool or LLM returns garbage / schema-violating | Retry once with stricter prompt; on second failure mark missing or surface "analyst review required" |
| Summary fails validation gate | One repair pass naming the failing check (a/b/c); second failure → `not_sure → analyst review`. Draft and reason recorded. |

The agent fails loudly to the analyst, not silently into the summary.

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

Given an investigation ID we reproduce the exact stack — the answer to *"how did the system decide this on May 19th?"* LLM reproducibility additionally needs `temperature: 0` or seed-pinned sampling. Tool versions are content-addressable: new versions pin in the next manifest while in-flight runs finish on the prior. Change control (validator-≠-builder, re-validation on model/prompt/plan/eval changes) is an MRM concern — see one-pager.

**Rollout.** Shadow → canary → limited → full; each advance an MRM re-validation event. Rollback on override-rate drift, validation-gate spike, or eval regression.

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

**Proof obligation.** A citation-faithfulness eval runs on every release against a held-out set that includes planted hallucinations. The numbers are tracked over time and visible to the team.

**Cost named:** the system is more brittle on evidence types it has no tool for. If we cannot source it, we cannot cite it, and we cannot say it. The agent stays *decisive about recommendations* (escalate / close / not-sure is the agent's call) and *conservative about facts* (`"BO information for entity Z could not be obtained from <source> as of <timestamp>"` rather than guess). In a regulated adversarial domain, silence beats confident error.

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

---

*Caveats, assumptions, known gaps, what I'd push back on if this were a real project, and how I used an LLM — see the companion one-pager (`investigation_agent_v2_one_pager.md`).*
