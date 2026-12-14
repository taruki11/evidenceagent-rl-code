# EvidenceAgent-RL

[![Offline checks](https://github.com/taruki11/evidenceagent-rl-code/actions/workflows/offline-checks.yml/badge.svg)](https://github.com/taruki11/evidenceagent-rl-code/actions/workflows/offline-checks.yml)

**Deterministic evidence-checking firewall, controller-owned abstention, and zero-dependency offline replay framework for retrieval-augmented question-answering agents.**

`evidence-agent-rl` is a pure-Python (`>=3.11`, zero external runtime dependencies) harness and auditing library for tool-using retrieval agents. It enforces evidence-grounding invariants at runtime, supports bounded non-terminal repair hints and explicit abstention, and replays serialized action logs deterministically for offline testing and failure-funnel diagnostics.

> **Research notice:** Associated empirical manuscripts built on top of this harness are currently under peer review. Unpublished paper results, figures, and review artifacts are intentionally omitted from this public code repository and will be linked upon publication.

---

## Core Architecture

```text
Question + Private Scope
         │
         ▼
   Agent Tool Loop ──► search / select_evidence / answer / abstain
         │
         ▼
  Evidence Firewall ──► Checks span provenance, scope isolation, claim-support coverage,
         │              and multi-document support contracts before accepting answers
         ▼
  Bounded Repair &  ──► Returns leak-free structured hints (up to configured allowance)
  Abstention Gate       or enforces explicit abstention when exploration budget exhausts
         │
         ▼
  Deterministic     ──► Replays serialized action traces to bit-identical terminal states
  Offline Replay        and classifies failures via a closed failure-funnel audit
```

---

## Key Capabilities

1. **Enforceable Evidence Firewall (`harness.py`, `claim_support.py`, `public_contract.py`)**
   - Rejects citations referencing unseen handles, out-of-scope titles, or evidence carried over from a prior episode.
   - Verifies lexical and numeric claim-support coverage against checked evidence spans without leaking hidden task fields.
   - Enforces configurable single-document and multi-document support contracts monotonically.
2. **Bounded Repair & Explicit Abstention (`harness.py`, `sufficiency_verifier.py`, `review.py`)**
   - Converts eligible first-pass contract violations into structured, non-terminal repair hints up to a fixed hint budget without double-charging invalid arguments.
   - Separates model-side abstention from deterministic controller-owned abstention when decision or tool budgets are exhausted.
3. **Deterministic Offline Replay & Failure-Funnel Audit (`demo.py`, `scripts/audit_hv_failure_funnel.py`)**
   - Replays recorded action sequences to identical terminal states and budget balances offline on CPU.
   - Audits run logs into mutually exclusive primary and sub-bucket failure categories (retrieval miss, selection miss, support violation, budget exhaustion, protocol error) with zero unclassified residuals.

---

## Quickstart (30 Seconds, Offline)

```bash
pip install .
python -m evidence_agent_rl.demo
python -m unittest discover -s tests -v
```

- `python -m evidence_agent_rl.demo` executes a self-contained offline demonstration covering a supported multi-hop answer, an unchecked-citation rejection by the evidence firewall, and deterministic replay of serialized actions (emitting structured JSON).
- `python -m unittest discover -s tests -v` runs all 65 unit tests across six test modules (`test_harness_contract`, `test_claim_support_guard`, `test_public_support_contract`, `test_support_repair`, `test_hv_failure_funnel`, `test_demo`).

---

## Repository Layout

```text
├── .github/workflows/offline-checks.yml  # Cross-platform CI (Ubuntu & Windows, Python 3.11 & 3.13)
├── pyproject.toml                        # Zero-dependency package metadata
├── scripts/
│   └── audit_hv_failure_funnel.py        # Offline trace failure-funnel audit CLI
├── src/evidence_agent_rl/
│   ├── harness.py                        # Core EvidenceHarness, firewall, budget accounting & replay
│   ├── claim_support.py                  # Claim-to-span support guard primitives
│   ├── public_contract.py                # Multi-document support contract checks
│   ├── sufficiency_verifier.py           # Binary sufficiency verifier interface
│   ├── review.py                         # Post-answer review & snapshot branching utilities
│   ├── demo.py                           # Zero-dependency offline demonstration CLI
│   └── ...                               # Environment, metrics, policies, and evaluation helpers
└── tests/                                # 65 offline unit tests (standard-library unittest)
```

---

## Contributing & License

- See [CONTRIBUTING.md](CONTRIBUTING.md) for local testing and pull-request checks.
- Released under the [MIT License](LICENSE).
