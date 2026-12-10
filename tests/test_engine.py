"""Offline checks, no network (the rule compiler is stubbed): python tests/test_engine.py"""
import asyncio
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from app import engine, main  # noqa: E402
from replay import diff  # noqa: E402

NIGHT0 = json.loads((ROOT / "tests" / "night0.json").read_text(encoding="utf-8"))

# Rule Language §1.7: what the Night 0 texts compile to
ATO02 = {"when": {"all": [
    {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
    {"fact": "counterparty.is_new", "op": "eq", "value": True},
    {"any": [{"fact": "event.amount", "op": "gte", "value": 50000},
             {"fact": "f.out_count_10m", "op": "gte", "value": 1}]}]},
    "then": {"decision": "DECLINE", "reason": "ACCOUNT_TAKEOVER", "freeze": True}, "stop": True}
ATO03 = {"when": {"all": [{"fact": "f.failed_logins_45m", "op": "gte", "value": 2},
                          {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60}]},
         "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False}, "stop": False}
KNOWN = {}
for d in NIGHT0["deliveries"]:
    rs = d["event"].get("rules") or d["event"].get("config", {}).get("rules")
    for r in (rs or {}).get("rules", []):
        KNOWN[r["text"]] = ATO03 if r["id"] == "R-ATO-03" else ATO02
# synthetic rules for the bank tests
KNOWN["decline big"] = {"when": {"fact": "event.amount", "op": "gte", "value": 10000},
                        "then": {"decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
                        "stop": False}
KNOWN["hold big"] = {"when": {"fact": "event.amount", "op": "gte", "value": 10000},
                     "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False}, "stop": False}
KNOWN["freeze huge"] = {"when": {"fact": "event.amount", "op": "gte", "value": 50000},
                        "then": {"decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": True},
                        "stop": True}
KNOWN["flag fraud payee"] = {"when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                             "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": False},
                             "stop": True}


async def stub(texts):
    return {t: KNOWN.get(t) for t in texts}


main.compile_texts = stub

CUST = {"id": "C-1", "segment": "SALARIED", "age_band": "26-35", "account_age_days": 900,
        "last_active_days": 1, "avg_monthly_out": 30000, "home_geo": "Rajshahi"}


def ts(minute):  # minutes after 22:00 Dhaka time
    from datetime import datetime, timedelta
    return (datetime.fromisoformat("2026-12-10T22:00:00+06:00") + timedelta(minutes=minute)).isoformat()


def ev(sid, seq, typ, minute, **kw):
    return {"session_id": sid, "seq": seq, "type": typ, "ts": ts(minute), "received_at": ts(minute), **kw}


def start(sid, rule_texts, cap=5, gap=200):
    rules = [{"id": f"R-{i}", "priority": i, "enabled": True, "text": t} for i, t in enumerate(rule_texts)]
    return ev(sid, 1, "SESSION_START", 0, config={
        "night_start": ts(0), "night_end": ts(300), "hold_capacity_per_hour": cap, "gap_timeout_ms": gap,
        "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                     {"account_id": "A-2", "customer_id": "C-2", "balance": 0}],
        "rules": {"version": "T", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": rules}})


def transfer(sid, seq, minute, amount, cp="X-9", rail="NPSB", **kw):
    return ev(sid, seq, "TRANSFER", minute, customer=CUST, account_id="A-1", amount=amount, rail=rail,
              device_id="D-1", geo="Dhaka", counterparty={"account_id": cp, "bank": "B", "name": "N",
                                                           "first_seen": None}, **kw)


async def send(e):
    return await main.decide_raw(json.dumps(e).encode() if isinstance(e, dict) else e)


async def test_night0():
    sid = "N0"
    deliveries, got = NIGHT0["deliveries"], {}
    for d in deliveries:
        if d["wave"] == "seq":
            got[d["event"]["seq"]] = await send({**d["event"], "session_id": sid})
            continue
        if d["event"]["seq"] in got:
            continue
        block = [x for x in deliveries if x.get("block") == d["block"]]
        by_seq = {x["event"]["seq"]: x["event"] for x in block}
        tasks = []
        for seq in NIGHT0["waves"][d["block"]]["order"]:
            tasks.append((seq, asyncio.create_task(send({**by_seq[seq], "session_id": sid}))))
            await asyncio.sleep(0.02)
        for seq, t in tasks:
            got[seq] = await t
    for d in deliveries:
        errs = diff(d["status"], d["body"], *got[d["event"]["seq"]])
        assert not errs, (d["event"]["seq"], errs)
    # a duplicate gets the stored reply; the same seq with another payload is a mismatch
    six = next(d["event"] for d in deliveries if d["event"]["seq"] == 6)
    assert await send({**six, "session_id": sid}) == got[6]
    assert await send({**six, "session_id": sid, "amount": 1}) == (409, {"error": "PAYLOAD_MISMATCH"})


async def test_validation():
    sid = "V"
    assert (await send(start(sid, [])))[0] == 200
    ok = transfer(sid, 2, 1, 100)
    cases = [
        (b"{nope", "MALFORMED_JSON"), (b"[1, 2]", "MALFORMED_JSON"),
        ({k: v for k, v in ok.items() if k != "ts"}, "MISSING_FIELD"),
        ({**ok, "seq": "2"}, "INVALID_FIELD"), ({**ok, "amount": -5}, "INVALID_FIELD"),
        ({**ok, "amount": 10.5}, "INVALID_FIELD"), ({**ok, "amount": True}, "INVALID_FIELD"),
        ({**ok, "rail": "SWIFT"}, "INVALID_FIELD"), ({**ok, "ts": "2026-12-10 22:01"}, "INVALID_FIELD"),
        ({**ok, "type": "WIRE"}, "UNKNOWN_TYPE"), ({**ok, "session_id": "nope"}, "UNKNOWN_SESSION"),
        ({**ok, "account_id": "A-404"}, "UNKNOWN_ACCOUNT"),
        ({**ok, "rail": "INTERNAL", "counterparty": {**ok["counterparty"], "account_id": "A-404"}}, "UNKNOWN_ACCOUNT"),
        ({**ok, "counterparty": {"account_id": "X-1", "bank": "B", "name": "N"}}, "MISSING_FIELD"),
        ({**ok, "customer": {**CUST, "segment": "VIP"}}, "INVALID_FIELD"),
        ({**ok, "memo": None, "customer": {k: v for k, v in CUST.items() if k != "home_geo"}}, "MISSING_FIELD"),
    ]
    for body, code in cases:
        assert (await send(body))[1] == {"error": code}, (code, body)
    status, body = await send({**ok, "memo": None})  # null memo is fine, and the 400s took no turn
    assert status == 200 and body["decision"] == "APPROVE" and body["balance_after"] == 99900, body


async def test_ordering():
    sid = "O"
    await send(start(sid, [], gap=200))
    # seq 2 never comes: seq 3 is answered after the gap timeout, and a late seq 2 is stale
    status, body = await send(transfer(sid, 3, 2, 1000))
    assert status == 200 and body["balance_after"] == 99000, body
    assert await send(transfer(sid, 2, 1, 500)) == (409, {"error": "STALE_SEQ"})
    # rush: seqs 4..13 arrive in reverse at once, each needing the previous balance
    rush = [transfer(sid, seq, 10 + seq, 10000) for seq in range(4, 14)]
    out = await asyncio.gather(*(send(e) for e in reversed(rush)))
    balances = sorted(b["balance_after"] for _, b in out if b["decision"] == "APPROVE")
    assert balances == [9000 + 10000 * i for i in range(9)], balances  # 9 fit, the 10th is declined
    assert sum(b["reason_codes"] == ["INSUFFICIENT_FUNDS"] for _, b in out) == 1


async def test_bank():
    sid = "B"
    await send(start(sid, ["freeze huge", "hold big", "flag fraud payee"], cap=1))
    s, b = await send(transfer(sid, 2, 1, 20000, cp="A-2", rail="INTERNAL"))  # HOLD (capacity 1 used)
    assert (b["decision"], b["reason_codes"], b["balance_after"]) == ("HOLD", ["MULE_ACTIVITY"], 80000), b
    s, b = await send(transfer(sid, 3, 2, 15000))  # second HOLD in the same hour -> approved
    assert (b["decision"], b["reason_codes"], b["matched_rules"]) == ("APPROVE", ["HOLD_CAPACITY_EXCEEDED"], ["R-1"]), b
    assert b["balance_after"] == 65000
    await send(ev(sid, 4, "ANALYST_VERDICT", 3, ref_seq=2, verdict="LEGIT"))  # captured, A-2 credited
    s, b = await send(ev(sid, 5, "SALARY_CREDIT", 4, customer=CUST, account_id="A-2", amount=1, source="X"))
    assert b["balance_after"] == 20001, b
    await send(ev(sid, 6, "ANALYST_VERDICT", 5, ref_seq=3, verdict="FRAUD"))  # not a hold: payee X-9 flagged
    s, b = await send(transfer(sid, 7, 6, 100))
    assert (b["decision"], b["matched_rules"]) == ("DECLINE", ["R-2"]) and b["actions"] == [], b
    assert b["facts"] == {"counterparty.confirmed_fraud": True}, b["facts"]
    s, b = await send(transfer(sid, 8, 7, 60000, cp="X-1"))  # matches freeze huge (stop)
    assert b["actions"] == [{"type": "FREEZE", "account_id": "A-1"}] and b["balance_after"] == 65000, b
    s, b = await send(transfer(sid, 9, 8, 10, cp="X-1"))
    assert b["reason_codes"] == ["ACCOUNT_FROZEN"] and "facts" not in b, b
    s, b = await send(ev(sid, 10, "REMITTANCE_IN", 9, customer=CUST, account_id="A-1", amount=5,
                         source_country="UAE"))
    assert (b["decision"], b["balance_after"]) == ("APPROVE", 65005), b


async def test_reasons():  # organizers' clarification: reasons come only from rules with the winning decision
    await send(start("RC", ["hold big", "decline big"]))
    s, b = await send(transfer("RC", 2, 1, 20000))
    assert (b["decision"], b["reason_codes"], b["matched_rules"]) == (
        "DECLINE", ["SOCIAL_ENGINEERING_SCAM"], ["R-0", "R-1"]), b
    assert b["balance_after"] == 100000, b


def test_evaluator():
    facts = {"n": 5, "s": "Invest BONUS now", "b": True, "z": None}

    def h(cond):
        return engine.holds(cond, facts.get)

    assert not h({"fact": "z", "op": "neq", "value": 1}) and not h({"fact": "z", "op": "not_in", "value": [1]})
    assert h({"not": {"fact": "z", "op": "eq", "value": 1}}) and h({"fact": "z", "op": "is_missing", "value": None})
    assert not h({"fact": "b", "op": "eq", "value": 1}) and not h({"fact": "n", "op": "eq", "value": "5"})
    assert not h({"fact": "b", "op": "gte", "value": 0}) and h({"fact": "n", "op": "gt", "value": 4})
    assert h({"fact": "n", "op": "not_in", "value": ["5"]}) and not h({"fact": "n", "op": "in", "value": []})
    assert h({"fact": "s", "op": "contains_any", "value": ["bonus"]}) and h({"fact": "s", "op": "contains_any", "value": [""]})
    assert not h({"fact": "n", "op": "contains_any", "value": ["5"]}) and not h({"fact": "s", "op": "contains_any", "value": []})
    assert h({"all": []}) and not h({"any": []})


def test_features():
    night = engine.Night({"hold_capacity_per_hour": 1, "accounts": [{"account_id": "A-1", "balance": 0}]})
    base = {"customer": CUST, "account_id": "A-1", "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka"}
    for minute, acct in ((0, "A-1"), (5, "A-3"), (10, "A-3")):
        e = {**base, "type": "TRANSFER", "ts": ts(minute), "account_id": acct, "amount": 100,
             "counterparty": {"account_id": "X-1", "first_seen": None}}
        night.history.append((engine.epoch(e["ts"]), e))
    cur = {**base, "type": "TRANSFER", "ts": ts(15), "amount": 50, "counterparty": {"account_id": "X-1", "first_seen": None}}
    t = engine.epoch(cur["ts"])
    assert engine.feature("f.senders_15m", cur, t, night.history) == 2  # A-1 (minute 0 is in, both ends) + A-3
    assert engine.feature("f.payers_60m", cur, t, night.history) == 2
    assert engine.feature("f.out_count_10m", cur, t, night.history) == 0  # only A-1's own payments count
    assert engine.feature("f.out_sum_30m_inc", cur, t, night.history) == 150
    assert engine.feature("f.tr_max_60m", cur, t, night.history) == 100
    assert engine.feature("f.mins_since_out", cur, t, night.history) == 15
    assert engine.feature("f.card_30m", cur, t, night.history) is None  # no card_id on a transfer
    assert engine.feature("f.mins_since_sim_swap", cur, t, night.history) is None


async def test_compiler():  # validator, fallback/hedge and cache, with a fake Gemini
    from app import compiler
    night0 = [t for t, r in KNOWN.items() if r in (ATO02, ATO03)]
    for t in night0:
        assert compiler._problems(KNOWN[t], t) == ([], []), (compiler._problems(KNOWN[t], t), t)
    wrong = {"when": {"fact": "f.failed_logins_40m", "op": "gte", "value": 3},
             "then": {"decision": "HOLD", "reason": "NONE", "freeze": False}, "stop": False}
    hard, soft = compiler._problems(wrong, "failed 2 times in 40 minutes")
    assert not hard and len(soft) == 2, soft  # not a keyword, 3 is not in the text
    assert compiler._problems({"when": {"fact": "x", "op": "gte", "value": "5"}}, "5")[0]

    calls = []

    async def fake(model, prompt):
        calls.append(model)
        if model == "quota":
            raise RuntimeError("HTTP 429")
        if model == "slow":
            await asyncio.sleep(2)
        items = json.loads(prompt.split("\n", 1)[1])
        return {"rules": [{"i": it["i"], **KNOWN[it["text"]]} for it in items]}

    compiler._call, compiler.MODELS, compiler.HEDGE_AFTER, compiler.CHUNK = fake, ["quota", "slow", "ok"], 0.1, 1
    got = await compiler.compile_rules(night0 + night0[:1])
    assert all(got[t] == KNOWN[t] for t in night0), got
    assert calls.count("ok") == len(night0), calls  # 429 -> next model; slow -> hedged on the next one
    assert compiler.MODELS[0] == "ok", compiler.MODELS  # the model that won is asked first from now on
    calls.clear()
    assert (await compiler.compile_rules(["hold big"]))["hold big"] and set(calls) == {"ok"}, calls
    calls.clear()
    assert (await compiler.compile_rules(night0[:1]))[night0[0]] == KNOWN[night0[0]] and not calls  # cached


async def test_slow_compile():  # rules still compiling: steps 1-3 need none; a drop is answered the same twice
    async def slow(texts):
        await asyncio.sleep(5)
        return {}
    keep, main.compile_texts, budget, main.ANSWER_BUDGET = main.compile_texts, slow, main.ANSWER_BUDGET, 0.3
    try:
        assert (await send(start("SLOW", ["hold big"])))[0] == 200
        st, body = await send(transfer("SLOW", 2, 1, 500000))
        assert st == 200 and body["reason_codes"] == ["INSUFFICIENT_FUNDS"], body
        late = transfer("SLOW", 3, 2, 100)
        assert await send(late) == (503, {"error": "TIMEOUT"})
        assert await send(late) == (503, {"error": "TIMEOUT"})  # duplicate: same answer, not STALE_SEQ
    finally:
        main.compile_texts, main.ANSWER_BUDGET = keep, budget


async def test_keep_awake():  # the self-ping reaches <RENDER_EXTERNAL_URL>/health
    import http.server
    import os
    import threading
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    os.environ["RENDER_EXTERNAL_URL"] = f"http://127.0.0.1:{srv.server_port}/"
    every, main.KEEP_AWAKE_EVERY = main.KEEP_AWAKE_EVERY, 0.05
    try:
        task = asyncio.create_task(main.keep_awake())
        await asyncio.sleep(0.5)
        task.cancel()
    finally:
        main.KEEP_AWAKE_EVERY = every
        del os.environ["RENDER_EXTERNAL_URL"]
        srv.shutdown()
    assert hits and set(hits) == {"/health"}, hits


async def run():
    test_evaluator()
    test_features()
    await test_compiler()
    await test_validation()
    await test_night0()
    await test_ordering()
    await test_bank()
    await test_reasons()
    await test_slow_compile()
    await test_keep_awake()
    print("all engine checks passed")


if __name__ == "__main__":
    asyncio.run(run())
