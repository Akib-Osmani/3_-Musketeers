# 3_-Musketeers: Night Watch
BYTE CITY – AI HACKATHON (RUET CSE Fest 2K27), Mission 01.

An HTTP service that watches a bank's night: it takes each event of a session (logins, SIM swaps, transfers,
cash-outs, card payments, analyst verdicts, rule updates, ...), keeps the ledger, and decides every outgoing
payment with the risk desk's rules. The desk writes its rules in English; the service compiles them into
exact rule trees with Gemini and then runs them deterministically.

- `GET /health` → `{"status":"ok"}`
- `POST /decide` → one decision per event

Live: **https://night-watch-musketeers.onrender.com** (Render, Singapore, free plan; deployed from `main`).

## Architecture
```
POST /decide ─► parse + validate ──400──► {"error": CODE}        (no state change, takes no turn)
                     │
                     ▼
              night[session_id]: seq gate
              ├─ seq already answered ─► same reply | 409 PAYLOAD_MISMATCH
              ├─ seq already waiting  ─► wait for the same reply | 409 PAYLOAD_MISMATCH
              ├─ seq already given up ─► 409 STALE_SEQ
              └─ buffer, then drain in seq order under the night's lock
                    (after gap_timeout_ms the waiter gives up every missing seq below it)
                     ▼
              process: SESSION_START / RULES_UPDATE ─► ACK now, compile the rules in the background
                       other non-money events      ─► ACK (they feed the history)
                       money in                    ─► credit, APPROVE
                       money out ─► frozen? ─► enough balance? ─► rules ─► hold capacity ─► freeze
                                 ─► apply the money effect, store the reply
```

| File | What it does |
|---|---|
| `app/main.py` | Starlette app, request validation (all 400 codes), per-night sequencing: buffer, gap timeout, idempotency, a lock per night |
| `app/engine.py` | Pure logic, no I/O: the keyword table, ~45 history features, built-in facts, the condition evaluator, the decision pipeline, the ledger (holds, freezes, verdicts) and the reply with its explanation |
| `app/compiler.py` | English rule text → rule tree, with Gemini (REST via `urllib`, no SDK), plus a deterministic validator, one retry, model fallback, hedging and a cache |
| `tests/test_engine.py` | Offline checks (Gemini is faked): Night 0, validation, ordering, ledger, evaluator, features, compiler logic |
| `tests/replay.py` | Replays a night file against any URL and diffs every graded field |

Only two dependencies: `starlette` and `uvicorn`.

### How a payment is decided (Problem Statement §10.2)
1. Money in (salary, remittance): credit the account, APPROVE.
2. Frozen account: DECLINE `ACCOUNT_FROZEN`.
3. Available balance below the amount: DECLINE `INSUFFICIENT_FUNDS`.
4. Rules: enabled rules sorted by priority, then id. Every rule whose condition holds is recorded;
   a matching rule with `stop` ends the evaluation. No match → the ruleset's default.
5. Hold capacity: a HOLD beyond this Dhaka clock hour's capacity becomes APPROVE `HOLD_CAPACITY_EXCEEDED`.
6. Freeze: a final DECLINE where a matched DECLINE rule says freeze adds a FREEZE action and freezes the account.
7. Apply: APPROVE debits (an INTERNAL transfer also credits the receiver), HOLD reserves the money, DECLINE
   moves nothing. A FRAUD verdict releases a hold and marks the payee as confirmed fraud; LEGIT captures it.

The reply carries `facts`: every built-in or feature that an enabled rule reads, with `null` when missing.

### The rule compiler
- Starts when a SESSION_START or RULES_UPDATE arrives, so the ACK is immediate. A payment waits for its
  ruleset only within what is left of its 8 s.
- The system prompt holds the rule language, the desk's speaking conventions (Rule Language §1.7), the whole
  keyword table and worked examples.
- Texts are sent in small chunks in parallel. If a model errors (429/5xx), the next model in `GEMINI_MODELS`
  is asked; if it is slow (`GEMINI_HEDGE_AFTER`, default 3 s), the next one is asked too and the first answer wins.
  A model that wins over a slow or failing one is asked first from then on.
- A deterministic validator checks every compiled rule: grammar, operators, decisions, reasons, keyword
  names, every value appears in the text (or is a published enum), every number of the text is used.
  A rule that fails is sent back once with its problems. A rule that never compiles never matches.
- Each text is compiled once (cache by exact text; parallel requests for the same text share one call).

### Interpretations where the spec leaves a gap
- Several matching rules: the most severe decision wins (DECLINE > HOLD > APPROVE); `reason_codes` lists the
  reasons of the matched rules with that winning decision only (organizers' clarification, 10 Dec), in evaluation
  order without duplicates, `NONE` only when there is nothing else.
- Several seqs missing: after one gap timeout all of them are given up together.
- A duplicate is the same event without `received_at`; it gets the stored reply even after a rules update.
- `received_at` earlier than `ts`: `INVALID_FIELD`.
- A payment whose rules are still not compiled ~7.5 s after it arrived is dropped as timed out: no money
  effect and it stays out of history.
- A name the keyword table does not define always reads as missing (and is not echoed in `facts`).
- Invalid rulesets are never refused (no 422): they get their ACK and the rules that cannot compile never match.
- A night is kept 30 min after SESSION_END, so late duplicates still get their stored replies.

## Run, test, deploy
```
uv venv --python 3.12 && uv pip install -r requirements.txt   # or: pip install -r requirements.txt
python tests/test_engine.py                                   # offline checks
python tests/compile_eval.py                                  # compiler accuracy + latency with Gemini
uvicorn app.main:app --port 8000
python tests/replay.py tests/night0.json http://127.0.0.1:8000
```
Environment: `GEMINI_API_KEY` (required; locally it can sit in a gitignored `.env`), and optionally
`GEMINI_MODELS` (comma-separated fallback chain), `GEMINI_THINKING_BUDGET`, `GEMINI_HEDGE_AFTER`, `GEMINI_CHUNK`.

Render: Web Service, Python, build `pip install -r requirements.txt`, start
`uvicorn app.main:app --host 0.0.0.0 --port $PORT`, health check `/health`, env var `GEMINI_API_KEY`.
The free instance never sleeps: the app calls its own public `/health` every 5 min (`RENDER_EXTERNAL_URL`, set by Render), which counts as inbound traffic.

## AI assistants used
- **Claude Code (Claude Opus 5.5)**: design, coding and tests, together with the team.
- **Google Gemini (API)**: used at runtime by the service to compile the desk's English rules.
