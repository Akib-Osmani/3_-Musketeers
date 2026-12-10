"""Rule compiler: the desk's English rule texts -> exact rules of the Night Watch rule language.

One Gemini call per batch of not-yet-seen texts (free-tier quota), a deterministic validator with one
retry, and a cache keyed by the exact text that also merges compiles already in flight.

    python -m app.compiler      # self-check on the Night 0 texts (needs GEMINI_API_KEY or .env)
"""
import asyncio
import json
import logging
import os
import pathlib
import re
import time
import urllib.error
import urllib.request

from .engine import KEYWORDS

log = logging.getLogger("nightwatch")

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _env(name, default=None):
    if os.environ.get(name):
        return os.environ[name]
    env = ROOT / ".env"  # local runs; on Render the variables are set in the dashboard
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip():
                return v.strip().strip('"')
    return default


MODELS = [m.strip() for m in _env("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").split(",") if m.strip()]
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"
ATTEMPT_TIMEOUT = 15.0  # s per HTTP call (a hang guard; slow calls are hedged long before this)
HEDGE_AFTER = float(_env("GEMINI_HEDGE_AFTER", "4"))  # s without an answer -> also ask the next model
CHUNK = int(_env("GEMINI_CHUNK", "3"))  # texts per call; chunks run in parallel
THINKING_BUDGET = int(_env("GEMINI_THINKING_BUDGET", "512"))

OPS = {"eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any", "is_missing"}
DECISIONS = {"APPROVE", "HOLD", "DECLINE"}
REASONS = {"ACCOUNT_TAKEOVER", "MULE_ACTIVITY", "SOCIAL_ENGINEERING_SCAM", "CARD_TESTING", "DORMANT_REACTIVATION", "NONE"}
ENUMS = {  # values the desk may say in plain words
    "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD", "TRANSFER", "MFS_CASHOUT",
    "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN", "ANALYST_VERDICT", "NPSB", "BEFTN", "RTGS",
    "INTERNAL", "STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL", "18-25", "26-35",
    "36-45", "46-59", "60+", "ONLINE", "POS", "FRAUD", "LEGIT",
}

SYSTEM = r"""You compile the fraud rules of Byte City Bank's risk desk. Each rule arrives as one piece of English, its text, said the way a risk officer explains it out loud: what to look for and what to do when it is found. Turn each text into the exact rule it means in the JSON rule language below. Every text means exactly one rule. Enforce the text exactly: never add a check it does not say, never drop one it says, never "fix" a rule that looks like a mistake, and do not let the reason or a memo suggest extra checks.

# Output
Return JSON only: {"rules": [{"i": <number of the text>, "when": <condition>, "then": {"decision": D, "reason": R, "freeze": F}, "stop": S}, ...]}, one entry per input text.
- condition: {"fact": <keyword>, "op": <operator>, "value": <value>} | {"all": [condition, ...]} | {"any": [condition, ...]} | {"not": condition}
- D: "APPROVE" | "HOLD" | "DECLINE"
- R: "ACCOUNT_TAKEOVER" | "MULE_ACTIVITY" | "SOCIAL_ENGINEERING_SCAM" | "CARD_TESTING" | "DORMANT_REACTIVATION" | "NONE"
- F: true only if the text says "freeze the account" (only DECLINE rules freeze), otherwise false.
- S: true for "don't check any further rules", false for "keep checking the rest". Always said.

# Operators
- eq / neq: equal / not equal. The value has its own JSON type; strings compare exactly.
- gt, gte, lt, lte: numeric comparison with an integer value.
- in / not_in: the value is an array; the fact equals one / none of the elements.
- contains_any: the value is an array of strings; the fact contains at least one of them, ignoring case.
- is_missing: the fact is missing or null. Use "value": null.

# How the desk speaks (always)
- Names: a fact is never called by its code name; it is described by its meaning with enough detail that exactly one keyword of the table fits. Pick that keyword. Read the windows, the event kinds, the shared key ("same account", "same card", "same customer", "same device", "same payee account") and whether the current event counts, and choose the one keyword whose meaning matches all of them.
- Outgoing payments are always said with their four kinds: transfers, MFS cash-outs, card payments or bill payments.
- Numbers: in digits, exactly as in the rule (50000, 60, -5); "Taka" or "minutes" may follow. Copy them exactly.
- Open text values (memo words, names, places, merchant and biller categories, reset methods) are in double quotes, exactly with case, spacing and Bangla kept: "Cash", "GROCERY". Copy them exactly, without the quote marks.
- Published enum values may be said in plain words that fit exactly one value: "sent by RTGS" -> event.rail eq "RTGS"; "elderly customers" -> event.customer.segment eq "ELDERLY"; "aged 60 or more" -> event.customer.age_band eq "60+"; "a card payment" -> event.type eq "CARD_TXN". Always write the exact enum spelling.
- Types: booleans are true / false, null is null. When a value's type differs from what the fact holds, the type is named: "the number 1" -> 1 (a number, even for a boolean fact), "the string "7000"" -> "7000" (a string, even for a numeric fact). Keep exactly the type that is said.
- Boundaries: gte = "X or more", "at least X". lte = "X or less", "no more than X". gt = "more than X". lt = "less than X".
- neq = "is not equal to", "is something other than". not = "it is not the case that ...", said once over the whole group it covers. is_missing = "is missing or null".
- Lists: in = "is one of", not_in = "is none of" (also for one element: "is none of these: "BD""). "is not equal to" is only ever neq. contains_any = "contains any of these, ignoring case: ...". An empty list or group is said with what it gives: "is one of an empty list of values, which is never true" -> in with []; "all of an empty list of conditions, which is always true" -> {"all": []}; "any of an empty list of conditions" -> {"any": []}.
- Grouping: nested all/any are said as "both ... and ...", "either ... or ...", "all of these: ...", "any one of these: ...", or a spoken list ("three things: ...", "when three things come together: ..."). Mirror that nesting exactly.
- Nothing extra: every part of the condition is said, and nothing else. A phrase that is the meaning of one keyword is ONE condition: "it's a transfer to a payee they have never paid before" is only counterparty.is_new eq true (no separate event.type check).
- Outcome words, always said completely once, first or last: decision "approve it" / "hold it" (for the analysts) / "decline it" (said even when it equals the default); reason "as an account takeover" / "as mule activity" / "as a social engineering scam" / "as card testing" / "as a dormant reactivation" / "with no fraud reason" (= NONE); freeze "and freeze the account"; stop "don't check any further rules" (stop true) / "keep checking the rest" (stop false).
- A rule may, on purpose, mention something the keyword table does not define (a risk score, a window the table does not have, a field that does not exist). Then that leaf uses the fact "unknown.<short_snake_case_description>". Never substitute a similar keyword.

# Keyword table
## Event types (event.type values, with their plain names)
LOGIN login | DEVICE_CHANGE device change | SIM_SWAP SIM swap | PASSWORD_RESET password reset | BENEFICIARY_ADD beneficiary add | TRANSFER transfer | MFS_CASHOUT MFS cash-out | CARD_TXN card payment | BILL_PAY bill payment | SALARY_CREDIT salary credit | REMITTANCE_IN incoming remittance | ANALYST_VERDICT analyst verdict

## Event fields: read from the current event
event.type: the event type (above)
event.amount: the amount in whole Taka (money events)
event.account_id: the customer's own account at the bank (money events)
event.customer.id: the customer
event.customer.segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY or GENERAL
event.customer.age_band: 18-25, 26-35, 36-45, 46-59 or 60+
event.customer.account_age_days: days since the customer's account was opened
event.customer.last_active_days: days since the customer was last active before tonight
event.customer.avg_monthly_out: the customer's average monthly outgoing amount in Taka
event.customer.home_geo: the customer's usual city or district
event.geo: where this event was made (transfer, MFS cash-out, login)
event.device_id: the device used (transfer, login, password reset)
event.rail: the transfer rail: NPSB, BEFTN, RTGS or INTERNAL
event.memo: free text the customer wrote on a transfer or MFS cash-out; may be absent or null
event.counterparty.account_id: the payee's account (transfer)
event.counterparty.bank: the payee's bank (transfer)
event.counterparty.name: the payee's name (transfer)
event.counterparty.first_seen: the date this customer first paid this payee, or null if never (transfer)
event.agent_id: the MFS agent who paid the cash out
event.card_id: the card used (card payment)
event.merchant.id: the merchant (card payment)
event.merchant.category: what the merchant sells, e.g. GROCERY (card payment)
event.merchant.country: the merchant's country, e.g. BD (card payment)
event.entry_mode: how the card was used: ONLINE or POS
event.biller_category: what kind of bill, e.g. ELECTRICITY (bill payment)
event.source: who paid the salary (salary credit)
event.source_country: where the remittance came from (incoming remittance)
event.success: whether the login worked (login)
event.old_device_id: the device before the change (device change)
event.new_device_id: the device after the change (device change)
event.method: how the password was reset, e.g. SMS_OTP or CALL_CENTER (password reset)
event.beneficiary.account_id: the account saved as a payee (beneficiary add)
event.beneficiary.bank: the saved payee's bank (beneficiary add)
event.beneficiary.name: the saved payee's name (beneficiary add)
event.ref_seq: the seq of the earlier event the verdict is about (analyst verdict)
event.verdict: FRAUD or LEGIT (analyst verdict)

## Built-in facts
account.balance: what the customer could still spend from the account just before this event
txn.hour: the hour a clock in Dhaka showed when the event happened, 0-23
txn.geo_is_home: whether geo is exactly the customer's home_geo (whether the payment was made from the customer's home city/district)
txn.amount_pct_of_monthly_avg: floor(amount x 100 / max(1, avg_monthly_out)), the amount as a percentage of the customer's average monthly outgoing amount
counterparty.is_new: whether this is a transfer to a payee this customer has never paid before (first_seen is null)
counterparty.first_seen_days: how many days ago, counted on a calendar in Dhaka, the customer first paid this payee
counterparty.confirmed_fraud: whether the bank's analysts have confirmed this payee as a fraudster (a FRAUD verdict on an earlier transfer to it)
counterparty.mins_since_beneficiary_add: full minutes since this customer last added this payee as a beneficiary

## Features: computed from tonight's history
"Earlier" means before this event; "in the N minutes before this event" includes both ends of the window. "Outgoing payments" = transfers, MFS cash-outs, card payments or bill payments. Unless a line says the current event also counts, it does not.
f.agents_90m: number of different agents (agent_id) among the earlier MFS cash-outs of the same account in the 90 minutes before this event; the current event also counts if it qualifies
f.bills_20m: number of earlier bill payments of the same account in the 20 minutes before this event
f.card_30m: number of earlier card payments of the same card in the 30 minutes before this event
f.card_cnt_5m: number of earlier card payments of the same card in the 5 minutes before this event
f.card_count_10m: number of earlier card payments of the same card in the 10 minutes before this event
f.card_txn_15m: number of earlier card payments of the same card in the 15 minutes before this event
f.card_max_120m: largest amount among the earlier card payments of the same card in the 120 minutes before this event; the current event also counts if it qualifies
f.card_max_30m: largest amount among the earlier card payments of the same card in the 30 minutes before this event
f.small_card_10m: number of earlier card payments of the same card whose amount is at most 100, in the 10 minutes before this event
f.cash_count_60m: number of earlier MFS cash-outs of the same customer in the 60 minutes before this event
f.cash_max_45m: largest amount among the earlier MFS cash-outs of the same account in the 45 minutes before this event
f.cashouts_10m: number of earlier MFS cash-outs of the same account in the 10 minutes before this event
f.cp_senders_30m: number of different sending accounts among the earlier transfers to the same payee account in the 30 minutes before this event; the current event also counts if it qualifies
f.senders_15m: number of different sending accounts among the earlier transfers to the same payee account in the 15 minutes before this event; the current event also counts if it qualifies
f.senders_to_cp_60m: number of different sending accounts among the earlier transfers to the same payee account in the 60 minutes before this event; the current event also counts if it qualifies
f.payers_60m: number of different sending accounts among the earlier transfers to the same payee account in the 60 minutes before this event; the current event does NOT count
f.cust_amt_60m: sum of the amounts of the earlier transfers or logins of the same customer in the 60 minutes before this event (events without an amount are skipped)
f.dev_big_60m: number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000, in the 60 minutes before this event
f.dev_fail_30m: number of earlier failed logins (success false) of the same device in the 30 minutes before this event
f.dev_people_60m: number of different customers among the earlier logins or transfers of the same device in the 60 minutes before this event
f.devices_60m: number of different devices among the earlier logins of the same customer in the 60 minutes before this event
f.failed_25m: number of earlier failed logins of the same customer in the 25 minutes before this event
f.failed_logins_20m, f.failed_logins_30m, f.failed_logins_45m, f.failed_logins_60m: number of earlier failed logins of the same customer in the 20 / 30 / 45 / 60 minutes before this event (no other window exists; 25 is f.failed_25m)
f.out_cnt_60m: number of earlier outgoing payments of the same account in the 60 minutes before this event
f.out_count_10m, f.out_count_15m, f.out_count_20m, f.out_count_25m, f.out_count_30m: number of earlier outgoing payments of the same account in the 10 / 15 / 20 / 25 / 30 minutes before this event (no other window exists; 60 is f.out_cnt_60m)
f.out_sum_15m, f.out_sum_30m, f.out_sum_60m, f.out_sum_90m: sum of the amounts of the earlier outgoing payments of the same account in the 15 / 30 / 60 / 90 minutes before this event; the current event does NOT count (no other window exists)
f.out_sum_30m_inc: sum of the amounts of the earlier outgoing payments of the same account in the 30 minutes before this event; the current event ALSO counts
f.out_new_sum_90m: sum of the amounts of the earlier transfers of the same account to payees never paid before (first_seen missing or null) in the 90 minutes before this event
f.tr_max_60m: largest amount among the earlier transfers of the same account in the 60 minutes before this event
f.last_memo: the memo of the latest earlier transfer of the same account
f.last_out_memo: the memo of the latest earlier transfer or MFS cash-out of the same account
f.last_reset_method: the method of the latest earlier password reset of the same customer
f.new_device: the new device (new_device_id) of the latest earlier device change of the same customer
f.mins_since_device_change: whole minutes since the latest earlier device change of the same customer
f.mins_since_fail: whole minutes since the latest earlier failed login of the same customer
f.mins_since_login: whole minutes since the latest earlier successful login of the same customer
f.mins_since_out: whole minutes since the latest earlier outgoing payment of the same account
f.mins_since_reset: whole minutes since the latest earlier password reset of the same customer
f.mins_since_sim_swap: whole minutes since the latest earlier SIM swap of the same customer ("the SIM was swapped 60 minutes ago or less" = f.mins_since_sim_swap lte 60)

# Examples
Text: If the customer's SIM was swapped 60 minutes ago or less, and it's a transfer to a payee they have never paid before, and on top of both of those either the amount is 50000 Taka or more or the account has already sent 1 or more outgoing payments (transfers, MFS cash-outs, card payments or bill payments) in the 10 minutes before this one, then decline it as an account takeover, freeze the account, and don't check any further rules.
Rule: {"when": {"all": [{"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}, {"fact": "counterparty.is_new", "op": "eq", "value": true}, {"any": [{"fact": "event.amount", "op": "gte", "value": 50000}, {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]}, "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": true}, "stop": true}

Text: Decline it as an account takeover and freeze the account when three things come together: the customer's latest SIM swap was 60 minutes ago or less, it's a transfer to a payee this customer has never paid before, and either the amount is at least 50000 Taka or this account already made at least 1 outgoing payment (a transfer, MFS cash-out, card payment or bill payment) in the 10 minutes before this one. Once that matches, don't check any further rules.
Rule: the same rule as the previous example.

Text: If the customer has failed to log in 2 or more times in the 45 minutes before this event, and their SIM was swapped 60 minutes ago or less, hold it for the analysts as an account takeover, and keep checking the rest.
Rule: {"when": {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 2}, {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]}, "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": false}, "stop": false}

Text: Hold it for the analysts as a social engineering scam when three things are all true: the customer is elderly, the memo contains any of these, ignoring case: "gift", "urgent", and it is not the case that both the payee's bank is "Byte City Bank" and it is sent by RTGS. Keep checking the rest.
Rule: {"when": {"all": [{"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"}, {"fact": "event.memo", "op": "contains_any", "value": ["gift", "urgent"]}, {"not": {"all": [{"fact": "event.counterparty.bank", "op": "eq", "value": "Byte City Bank"}, {"fact": "event.rail", "op": "eq", "value": "RTGS"}]}}]}, "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": false}, "stop": false}

Text: Approve it with no fraud reason and don't check any further rules when any one of these holds: whether this is a transfer to a payee never paid before equals the number 1; the customer's risk score is more than 80; the memo of this account's latest earlier transfer is missing or null.
Rule: {"when": {"any": [{"fact": "counterparty.is_new", "op": "eq", "value": 1}, {"fact": "unknown.customer_risk_score", "op": "gt", "value": 80}, {"fact": "f.last_memo", "op": "is_missing", "value": null}]}, "then": {"decision": "APPROVE", "reason": "NONE", "freeze": false}, "stop": true}
"""

_cache = {}  # rule text -> Future[compiled rule | None]


def _problems(rule, text):
    """Deterministic checks of one compiled rule against its text -> (hard, soft) problem lists.
    hard: not a valid rule at all. soft: probably a misreading (unknown name, value not in the text)."""
    hard, soft = [], []
    if not isinstance(rule, dict):
        return ["not an object"], []
    nums = {int(n) for n in re.findall(r"-?\d+", text)} | {int(n) for n in re.findall(r"\d+", text)}

    def walk(c, depth):
        if depth > 8 or not isinstance(c, dict):
            hard.append("malformed condition")
            return
        if set(c) in ({"all"}, {"any"}):
            kids = next(iter(c.values()))
            if not isinstance(kids, list):
                hard.append("all/any needs a list")
            else:
                for k in kids:
                    walk(k, depth + 1)
        elif set(c) == {"not"}:
            walk(c["not"], depth + 1)
        elif isinstance(c.get("fact"), str) and c.get("op") in OPS:
            f, v, op = c["fact"], c.get("value"), c["op"]
            if f not in KEYWORDS and not f.startswith("unknown."):
                soft.append(f"{f} is not a keyword of the table: use the exact keyword, or unknown.<name> "
                            "if the table has nothing that fits")
            if op in ("gt", "gte", "lt", "lte") and not (isinstance(v, (int, float)) and not isinstance(v, bool)):
                hard.append(f"{op} needs a number for {f}")
            if op in ("in", "not_in", "contains_any") and not isinstance(v, list):
                hard.append(f"{op} needs a list for {f}")
            for x in v if isinstance(v, list) else [v]:
                if isinstance(x, bool) or x is None:
                    continue
                if isinstance(x, (int, float)) and x not in nums:
                    soft.append(f"the number {x} does not appear in the text")
                if isinstance(x, str) and x not in text and x not in ENUMS:
                    soft.append(f"the value {json.dumps(x, ensure_ascii=False)} does not appear in the text")
        else:
            hard.append(f"malformed condition {json.dumps(c)[:80]}")

    walk(rule.get("when"), 0)
    then = rule.get("then")
    if not isinstance(then, dict) or then.get("decision") not in DECISIONS or then.get("reason") not in REASONS:
        hard.append("then needs a valid decision and reason")
    if not isinstance(rule.get("stop"), bool):
        hard.append("stop must be true or false")
    if not hard:  # every number the desk said should be used somewhere (a value or a window)
        dumped = json.dumps(rule["when"], ensure_ascii=False)
        soft += [f"the text says {n} but the rule never uses it" for n in dict.fromkeys(re.findall(r"\d+", text))
                 if n not in dumped]
    return hard, soft


def _clean(rule):
    then = rule["then"]
    return {"when": rule["when"],
            "then": {"decision": then["decision"], "reason": then["reason"],
                     "freeze": then.get("freeze") is True and then["decision"] == "DECLINE"},
            "stop": rule["stop"]}


def _post(model, body):
    req = urllib.request.Request(URL.format(model), data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": _env("GEMINI_API_KEY", "")})
    with urllib.request.urlopen(req, timeout=ATTEMPT_TIMEOUT) as r:
        return json.loads(r.read())


async def _call(model, prompt):
    gen = {"temperature": 0, "responseMimeType": "application/json"}
    if model.startswith("gemini-3"):
        gen["thinkingConfig"] = {"thinkingLevel": _env("GEMINI_THINKING_LEVEL", "low")}
    elif "2.5" in model:
        gen["thinkingConfig"] = {"thinkingBudget": 0 if "lite" in model else THINKING_BUDGET}
    body = {"systemInstruction": {"parts": [{"text": SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": gen}
    t0 = time.monotonic()
    try:
        data = await asyncio.to_thread(_post, model, body)
        parts = data["candidates"][0]["content"]["parts"]
        out = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{model}: HTTP {e.code} {e.read()[:200]!r}") from None
    except Exception as e:  # timeout, bad JSON, empty candidate
        raise RuntimeError(f"{model}: {type(e).__name__} {e}") from None
    log.info("gemini %s answered in %.2fs", model, time.monotonic() - t0)
    return out


async def _ask(prompt):
    """Ask the first model; on an error move to the next one, and when an answer is slow also ask the
    next one (hedge). The first good answer wins. Returns the parsed JSON."""
    models, running, errors = iter(MODELS), set(), []

    def launch():
        m = next(models, None)
        if m:
            running.add(asyncio.ensure_future(_call(m, prompt)))
        return m

    launch()
    while running:
        done, _ = await asyncio.wait(running, timeout=HEDGE_AFTER, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            launch()  # slow: hedge (with none left, just keep waiting)
            continue
        for t in done:
            running.discard(t)
            if t.exception() is None:
                return t.result()  # the threads of slower calls finish on their own
            errors.append(str(t.exception()))
            log.warning("gemini failed: %s", errors[-1])
            if not running:
                launch()
    raise RuntimeError("; ".join(errors) or "no Gemini model configured")


async def _compile_batch(texts):
    """texts -> {text: compiled rule or None}; one call, plus one retry for rules that fail the checks."""
    result, todo, notes = {}, list(texts), {}
    for attempt in range(2):
        items = [{"i": i, "text": t, **notes.get(t, {})} for i, t in enumerate(todo)]
        out = await _ask("Compile each of these rule texts. Answer with {\"rules\": [...]}, one entry per text, "
                         "same i.\n" + json.dumps(items, ensure_ascii=False))
        rules = out.get("rules") if isinstance(out, dict) else out
        got = {r.get("i"): r for r in rules or [] if isinstance(r, dict)}
        retry = []
        for i, t in enumerate(todo):
            rule = got.get(i)
            hard, soft = _problems(rule, t)
            if not hard and (not soft or attempt == 1):  # after the retry, a well-formed rule is our best try
                result[t] = _clean(rule)
            else:
                notes[t] = {"your_last_answer": rule, "problems_with_it": hard + soft}
                retry.append(t)
            if hard or soft:
                log.warning("rule check (attempt %d): %s | %s", attempt + 1, hard + soft, t[:80])
        todo = retry
        if not todo:
            break
    return result


async def compile_rules(texts):
    """Compile rule texts. Returns {text: {"when", "then", "stop"} or None (never matches)}."""
    loop = asyncio.get_running_loop()
    todo = [t for t in dict.fromkeys(texts) if t not in _cache]
    for t in todo:
        _cache[t] = loop.create_future()

    async def run(chunk):
        try:
            got = await _compile_batch(chunk)
        except Exception:
            log.exception("compile failed")
            got = {}
        for t in chunk:
            fut = _cache[t]
            if got.get(t) is None:
                del _cache[t]  # don't remember failures: the next ruleset with this text tries again
            fut.set_result(got.get(t))

    await asyncio.gather(*(run(todo[i:i + CHUNK]) for i in range(0, len(todo), CHUNK)))
    return {t: await asyncio.shield(_cache[t]) if t in _cache else None for t in texts}


def _canon(c):  # child order inside all/any does not change a rule's meaning
    if isinstance(c, dict):
        if set(c) in ({"all"}, {"any"}):
            k = next(iter(c))
            return {k: sorted((_canon(x) for x in c[k]), key=json.dumps)}
        return {k: _canon(v) for k, v in c.items()}
    return c


async def _self_check():
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_engine import ATO02, ATO03, KNOWN  # the §1.7 compiled forms of the Night 0 texts

    night0 = {t: r for t, r in KNOWN.items() if r in (ATO02, ATO03)}
    t0 = time.monotonic()
    got = await compile_rules(list(night0))
    print(f"compiled {len(night0)} texts in {time.monotonic() - t0:.2f}s with models {MODELS}")
    ok = True
    for text, want in night0.items():
        same = got[text] is not None and json.dumps(_canon(got[text]), sort_keys=True) == json.dumps(_canon(want), sort_keys=True)
        ok &= same
        print("ok  " if same else "FAIL", text[:70], "" if same else f"\n  got  {json.dumps(got[text])}\n  want {json.dumps(want)}")
    return ok


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(0 if asyncio.run(_self_check()) else 1)
