"""Night Watch engine: one night's ledger, history features, built-in facts and rule evaluation.

Pure and synchronous. `app.main` owns HTTP, validation and event ordering, and calls `apply()`
once per event, strictly in seq order.
"""
import json
import unicodedata
from datetime import date, datetime

MONEY_IN = {"SALARY_CREDIT", "REMITTANCE_IN"}
MONEY_OUT = {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}  # the four "outgoing payments"
ACK = {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}
SEVERITY = {"APPROVE": 0, "HOLD": 1, "DECLINE": 2}

# Keyword table (Rule Language §2). A fact outside these reads as missing.
EVENT_FIELDS = {
    "type", "amount", "account_id", "customer.id", "customer.segment", "customer.age_band",
    "customer.account_age_days", "customer.last_active_days", "customer.avg_monthly_out",
    "customer.home_geo", "geo", "device_id", "rail", "memo", "counterparty.account_id",
    "counterparty.bank", "counterparty.name", "counterparty.first_seen", "agent_id", "card_id",
    "merchant.id", "merchant.category", "merchant.country", "entry_mode", "biller_category",
    "source", "source_country", "success", "old_device_id", "new_device_id", "method",
    "beneficiary.account_id", "beneficiary.bank", "beneficiary.name", "ref_seq", "verdict",
}
BUILTINS = {
    "account.balance", "txn.hour", "txn.geo_is_home", "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new", "counterparty.first_seen_days", "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
}


def get(obj, path):
    """Dotted-path lookup; None when absent or null (both count as missing)."""
    for k in path.split("."):
        if not isinstance(obj, dict) or k not in obj:
            return None
        obj = obj[k]
    return obj


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def same(a, b):  # "values of different types differ"
    return type(a) is type(b) and a == b


def epoch(ts):
    return int(datetime.fromisoformat(ts).timestamp())


def _failed(e):
    return e.get("success") is False


def _succeeded(e):
    return e.get("success") is True


def _feat(types, key, window, agg, field=None, flt=None, current=False):
    return (frozenset(types), key, window, agg, field, flt, current)


# name: (event types counted, shared key, window minutes or None, aggregate, field, filter, current counts)
FEATURES = {
    "f.agents_90m": _feat({"MFS_CASHOUT"}, "account_id", 90, "distinct", "agent_id", current=True),
    "f.bills_20m": _feat({"BILL_PAY"}, "account_id", 20, "count"),
    "f.card_30m": _feat({"CARD_TXN"}, "card_id", 30, "count"),
    "f.card_cnt_5m": _feat({"CARD_TXN"}, "card_id", 5, "count"),
    "f.card_count_10m": _feat({"CARD_TXN"}, "card_id", 10, "count"),
    "f.card_max_120m": _feat({"CARD_TXN"}, "card_id", 120, "max", "amount", current=True),
    "f.card_max_30m": _feat({"CARD_TXN"}, "card_id", 30, "max", "amount"),
    "f.card_txn_15m": _feat({"CARD_TXN"}, "card_id", 15, "count"),
    "f.cash_count_60m": _feat({"MFS_CASHOUT"}, "customer.id", 60, "count"),
    "f.cash_max_45m": _feat({"MFS_CASHOUT"}, "account_id", 45, "max", "amount"),
    "f.cashouts_10m": _feat({"MFS_CASHOUT"}, "account_id", 10, "count"),
    "f.cp_senders_30m": _feat({"TRANSFER"}, "counterparty.account_id", 30, "distinct", "account_id", current=True),
    "f.cust_amt_60m": _feat({"TRANSFER", "LOGIN"}, "customer.id", 60, "sum", "amount"),
    "f.dev_big_60m": _feat({"TRANSFER", "MFS_CASHOUT"}, "device_id", 60, "count",
                           flt=lambda e: is_num(e.get("amount")) and e["amount"] >= 10000),
    "f.dev_fail_30m": _feat({"LOGIN"}, "device_id", 30, "count", flt=_failed),
    "f.dev_people_60m": _feat({"LOGIN", "TRANSFER"}, "device_id", 60, "distinct", "customer.id"),
    "f.devices_60m": _feat({"LOGIN"}, "customer.id", 60, "distinct", "device_id"),
    "f.failed_25m": _feat({"LOGIN"}, "customer.id", 25, "count", flt=_failed),
    **{f"f.failed_logins_{n}m": _feat({"LOGIN"}, "customer.id", n, "count", flt=_failed) for n in (20, 30, 45, 60)},
    "f.last_memo": _feat({"TRANSFER"}, "account_id", None, "latest", "memo"),
    "f.last_out_memo": _feat({"TRANSFER", "MFS_CASHOUT"}, "account_id", None, "latest", "memo"),
    "f.last_reset_method": _feat({"PASSWORD_RESET"}, "customer.id", None, "latest", "method"),
    "f.mins_since_device_change": _feat({"DEVICE_CHANGE"}, "customer.id", None, "since"),
    "f.mins_since_fail": _feat({"LOGIN"}, "customer.id", None, "since", flt=_failed),
    "f.mins_since_login": _feat({"LOGIN"}, "customer.id", None, "since", flt=_succeeded),
    "f.mins_since_out": _feat(MONEY_OUT, "account_id", None, "since"),
    "f.mins_since_reset": _feat({"PASSWORD_RESET"}, "customer.id", None, "since"),
    "f.mins_since_sim_swap": _feat({"SIM_SWAP"}, "customer.id", None, "since"),
    "f.new_device": _feat({"DEVICE_CHANGE"}, "customer.id", None, "latest", "new_device_id"),
    "f.out_cnt_60m": _feat(MONEY_OUT, "account_id", 60, "count"),
    **{f"f.out_count_{n}m": _feat(MONEY_OUT, "account_id", n, "count") for n in (10, 15, 20, 25, 30)},
    "f.out_new_sum_90m": _feat({"TRANSFER"}, "account_id", 90, "sum", "amount",
                               flt=lambda e: get(e, "counterparty.first_seen") is None),
    "f.out_sum_30m_inc": _feat(MONEY_OUT, "account_id", 30, "sum", "amount", current=True),
    **{f"f.out_sum_{n}m": _feat(MONEY_OUT, "account_id", n, "sum", "amount") for n in (15, 30, 60, 90)},
    "f.payers_60m": _feat({"TRANSFER"}, "counterparty.account_id", 60, "distinct", "account_id"),
    "f.senders_15m": _feat({"TRANSFER"}, "counterparty.account_id", 15, "distinct", "account_id", current=True),
    "f.senders_to_cp_60m": _feat({"TRANSFER"}, "counterparty.account_id", 60, "distinct", "account_id", current=True),
    "f.small_card_10m": _feat({"CARD_TXN"}, "card_id", 10, "count",
                              flt=lambda e: is_num(e.get("amount")) and e["amount"] <= 100),
    "f.tr_max_60m": _feat({"TRANSFER"}, "account_id", 60, "max", "amount"),
}
KEYWORDS = {f"event.{p}" for p in EVENT_FIELDS} | BUILTINS | set(FEATURES)


class Night:
    """Bank state of one session. Balances are *available* balances (holds already reserved)."""

    def __init__(self, config):
        self.capacity = config["hold_capacity_per_hour"]
        self.avail = {a["account_id"]: a["balance"] for a in config["accounts"]}
        self.frozen, self.fraud_payees = set(), set()
        self.open_holds = {}  # seq -> (account, amount, INTERNAL receiver or None)
        self.holds_used = {}  # "YYYY-MM-DDTHH" (Dhaka clock) -> final HOLDs that hour
        self.processed = {}  # seq -> event
        self.history = []  # (epoch seconds, event), seq order


def feature(name, ev, t, history):
    types, key, window, agg, field, flt, current = FEATURES[name]
    kv = get(ev, key)
    if kv is None:  # current event has no value at the key -> missing
        return None
    # ponytail: linear scan of the night's history per fact; nights are small, index by key if they grow
    rows = [(pt, pe) for pt, pe in history
            if pe["type"] in types and same(get(pe, key), kv) and (flt is None or flt(pe))
            and (window is None or t - window * 60 <= pt <= t)]
    if current and ev["type"] in types and (flt is None or flt(ev)):
        rows.append((t, ev))
    if agg == "count":
        return len(rows)
    vals = [get(pe, field) for _, pe in rows] if field else []
    if agg == "distinct":
        return len({json.dumps(v, sort_keys=True) for v in vals if v is not None})
    if agg == "sum":
        return sum(v for v in vals if is_num(v))
    if agg == "max":
        nums = [v for v in vals if is_num(v)]
        return max(nums) if nums else None
    if not rows:
        return None
    pt, pe = rows[-1]  # latest earlier event
    return (t - pt) // 60 if agg == "since" else get(pe, field)


def builtin(name, ev, t, night):
    if ev["type"] not in MONEY_OUT:  # every built-in is money-out (or transfer) only
        return None
    if name == "account.balance":
        return night.avail.get(ev["account_id"])
    if name == "txn.hour":
        return int(ev["ts"][11:13])
    if name == "txn.geo_is_home":
        geo = ev.get("geo")
        return None if geo is None else geo == get(ev, "customer.home_geo")
    if name == "txn.amount_pct_of_monthly_avg":
        return ev["amount"] * 100 // max(1, get(ev, "customer.avg_monthly_out") or 0)
    if ev["type"] != "TRANSFER":
        return None
    cp = ev["counterparty"]
    if name == "counterparty.is_new":
        return cp.get("first_seen") is None
    if name == "counterparty.first_seen_days":
        fs = cp.get("first_seen")
        return None if fs is None else (date.fromisoformat(ev["ts"][:10]) - date.fromisoformat(fs)).days
    if name == "counterparty.confirmed_fraud":
        return cp["account_id"] in night.fraud_payees
    if name == "counterparty.mins_since_beneficiary_add":
        for pt, pe in reversed(night.history):
            if (pe["type"] == "BENEFICIARY_ADD" and same(get(pe, "customer.id"), get(ev, "customer.id"))
                    and same(get(pe, "beneficiary.account_id"), cp["account_id"])):
                return (t - pt) // 60
    return None


def fact(name, ev, t, night):
    if not isinstance(name, str):
        return None
    if name.startswith("event."):
        return get(ev, name[6:]) if name[6:] in EVENT_FIELDS else None
    if name in BUILTINS:
        return builtin(name, ev, t, night)
    if name in FEATURES:
        return feature(name, ev, t, night.history)
    return None


def _jtype(v):
    if isinstance(v, bool):
        return "bool"
    if is_num(v):
        return "num"
    return type(v).__name__


def _norm(s):
    return unicodedata.normalize("NFC", s).lower()


def holds(cond, val):
    """Rule Language §1.3-1.4. Every condition is exactly True or False; nothing raises."""
    if not isinstance(cond, dict):
        return False
    if "all" in cond:
        return all(holds(c, val) for c in cond["all"])
    if "any" in cond:
        return any(holds(c, val) for c in cond["any"])
    if "not" in cond:
        return not holds(cond["not"], val)
    op, x, v = cond.get("op"), val(cond.get("fact")), cond.get("value")
    if op == "is_missing":
        return x is None
    if x is None:  # missing or null: false for every other operator, neq and not_in included
        return False
    if op in ("eq", "neq"):
        return _jtype(x) == _jtype(v) and (x == v) == (op == "eq")
    if op in ("gt", "gte", "lt", "lte"):
        if not (is_num(x) and is_num(v)):
            return False
        return {"gt": x > v, "gte": x >= v, "lt": x < v, "lte": x <= v}[op]
    if op in ("in", "not_in"):
        if not isinstance(v, list):
            return False
        hit = any(_jtype(e) == _jtype(x) and e == x for e in v)
        return hit if op == "in" else not hit
    if op == "contains_any":
        if not isinstance(x, str) or not isinstance(v, list):
            return False
        return any(isinstance(e, str) and _norm(e) in _norm(x) for e in v)
    return False


def _collect(cond, out):
    if not isinstance(cond, dict):
        return
    for k in ("all", "any"):
        if k in cond:
            for c in cond[k]:
                _collect(c, out)
            return
    if "not" in cond:
        return _collect(cond["not"], out)
    f = cond.get("fact")
    if isinstance(f, str) and (f in BUILTINS or f in FEATURES) and f not in out:
        out.append(f)


def make_ruleset(spec, compiled):
    """spec: the ruleset JSON from the grader. compiled: rule text -> compiled rule (or None)."""
    rules = sorted((r for r in spec.get("rules") or [] if r.get("enabled") is True),
                   key=lambda r: (r["priority"], r["id"]))
    rules = [{"id": r["id"], "c": compiled.get(r["text"])} for r in rules]
    facts = []  # every built-in/feature an enabled rule reads (event.* are never echoed)
    for r in rules:
        if r["c"]:
            _collect(r["c"]["when"], facts)
    return {"default": spec["default"], "rules": rules, "facts": facts}


EMPTY_RULESET = {"default": {"decision": "APPROVE", "reason": "NONE"}, "rules": [], "facts": []}


def _reply(decision, reasons, ids, actions, balance, why, facts=None):
    r = {"decision": decision, "reason_codes": reasons, "matched_rules": ids, "actions": actions,
         "balance_after": balance}
    if facts is not None:
        r["facts"] = facts
    r["explanation"] = why
    return r


def money_out(night, ev, t, rs):
    acct, amt = ev["account_id"], ev["amount"]
    if acct in night.frozen:
        return _reply("DECLINE", ["ACCOUNT_FROZEN"], [], [], night.avail[acct], "DECLINE: the account is frozen.")
    if night.avail[acct] < amt:
        return _reply("DECLINE", ["INSUFFICIENT_FUNDS"], [], [], night.avail[acct],
                      f"DECLINE: available balance {night.avail[acct]} is lower than {amt}.")

    cache = {}

    def val(name):
        if name not in cache:
            cache[name] = fact(name, ev, t, night)
        return cache[name]

    matched = []
    for rule in rs["rules"]:  # enabled rules, sorted by (priority, id)
        c = rule["c"]
        if c and holds(c["when"], val):
            matched.append(rule)
            if c["stop"]:
                break
    facts = {n: val(n) for n in rs["facts"]}
    ids = [m["id"] for m in matched]
    if matched:  # most severe matched decision wins; only the rules with that decision give reasons
        decision = max((m["c"]["then"]["decision"] for m in matched), key=SEVERITY.__getitem__)
        reasons = []
        for m in matched:
            if m["c"]["then"]["decision"] == decision and m["c"]["then"]["reason"] not in reasons:
                reasons.append(m["c"]["then"]["reason"])
        if len(reasons) > 1 and "NONE" in reasons:
            reasons.remove("NONE")
    else:
        decision, reasons = rs["default"]["decision"], [rs["default"]["reason"]]
    note = ""
    if decision == "HOLD":
        hour = ev["ts"][:13]
        if night.holds_used.get(hour, 0) >= night.capacity:
            decision, reasons, note = "APPROVE", ["HOLD_CAPACITY_EXCEEDED"], "; analyst capacity this hour used up"
        else:
            night.holds_used[hour] = night.holds_used.get(hour, 0) + 1
    actions = []
    if decision == "DECLINE" and any(m["c"]["then"]["decision"] == "DECLINE" and m["c"]["then"].get("freeze")
                                     for m in matched):
        actions = [{"type": "FREEZE", "account_id": acct}]
        night.frozen.add(acct)
    receiver = ev["counterparty"]["account_id"] if ev["type"] == "TRANSFER" and ev["rail"] == "INTERNAL" else None
    if decision == "APPROVE":
        night.avail[acct] -= amt
        if receiver:
            night.avail[receiver] += amt
    elif decision == "HOLD":
        night.avail[acct] -= amt
        night.open_holds[ev["seq"]] = (acct, amt, receiver)
    who = ", ".join(ids) if ids else "the ruleset default"
    why = (f"{decision} by {who} ({', '.join(reasons)}){note}; facts: "
           + (", ".join(f"{k}={json.dumps(v)}" for k, v in facts.items()) or "none") + ".")
    return _reply(decision, reasons, ids, actions, night.avail[acct], why, facts)


def verdict(night, ev):
    ref, v = ev["ref_seq"], ev["verdict"]
    hold = night.open_holds.pop(ref, None)
    if hold:
        acct, amt, receiver = hold
        if v == "FRAUD":
            night.avail[acct] += amt  # released
        elif receiver:
            night.avail[receiver] += amt  # captured; INTERNAL receiver credited now
    target = night.processed.get(ref)
    if v == "FRAUD" and target and target["type"] == "TRANSFER":
        night.fraud_payees.add(target["counterparty"]["account_id"])


def apply(night, ev, rs):
    """Process one valid, new event in seq order and return its reply body."""
    t, typ = epoch(ev["ts"]), ev["type"]
    if typ in MONEY_IN:
        night.avail[ev["account_id"]] += ev["amount"]
        body = _reply("APPROVE", ["NONE"], [], [], night.avail[ev["account_id"]],
                      f"APPROVE: {ev['amount']} credited.")
    elif typ in MONEY_OUT:
        body = money_out(night, ev, t, rs)
    else:
        if typ == "ANALYST_VERDICT":
            verdict(night, ev)
        body = dict(ACK)
    night.history.append((t, ev))
    night.processed[ev["seq"]] = ev
    return body
