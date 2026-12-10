"""Compile desk-style rule texts with the real Gemini compiler and compare with the intended rules.
Needs GEMINI_API_KEY (env or .env):  python tests/compile_eval.py"""
import asyncio
import json
import logging
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from app import compiler, engine  # noqa: E402
from test_engine import ATO02, ATO03, KNOWN  # noqa: E402  (Rule Language §1.7 forms of the Night 0 texts)


def L(f, op, v=None):
    return {"fact": f, "op": op, "value": v}


def R(when, decision, reason, freeze=False, stop=False):
    return {"when": when, "then": {"decision": decision, "reason": reason, "freeze": freeze}, "stop": stop}


CASES = [(t, r) for t, r in KNOWN.items() if r in (ATO02, ATO03)] + [
    ("If the same card has made 3 or more card payments of at most 100 Taka each in the 10 minutes before this "
     "one, and the card was used online, decline it as card testing and freeze the account, and don't check any "
     "further rules.",
     R({"all": [L("f.small_card_10m", "gte", 3), L("event.entry_mode", "eq", "ONLINE")]},
       "DECLINE", "CARD_TESTING", True, True)),
    ("Hold it for the analysts as mule activity, and keep checking the rest, when the number of different sending "
     "accounts among the transfers to the same payee account in the 15 minutes before this one, this transfer "
     "included, is 4 or more.",
     R(L("f.senders_15m", "gte", 4), "HOLD", "MULE_ACTIVITY")),
    ("If the number of different accounts that sent earlier transfers to the same payee account in the 60 minutes "
     "before this one, not counting this transfer, is more than 5, decline it as mule activity and don't check any "
     "further rules.",
     R(L("f.payers_60m", "gt", 5), "DECLINE", "MULE_ACTIVITY", stop=True)),
    ("When both of these hold, the customer was last active 180 or more days before tonight and the amount, as a "
     "percentage of the customer's average monthly outgoing amount, is 300 or more, hold it for the analysts as a "
     "dormant reactivation and keep checking the rest.",
     R({"all": [L("event.customer.last_active_days", "gte", 180), L("txn.amount_pct_of_monthly_avg", "gte", 300)]},
       "HOLD", "DORMANT_REACTIVATION")),
    ("Approve it with no fraud reason and keep checking the rest when either the number of days since the "
     "customer's account was opened equals the string \"7000\" or the customer's credit score is less than 300.",
     R({"any": [L("event.customer.account_age_days", "eq", "7000"), L("unknown.credit_score", "lt", 300)]},
       "APPROVE", "NONE")),
    ("Decline it as a social engineering scam when three things come together: the merchant's country is none of "
     "these: \"BD\", the hour a clock in Dhaka showed is 2 or more, and the merchant's category is not equal to "
     "\"GROCERY\". Don't check any further rules.",
     R({"all": [L("event.merchant.country", "not_in", ["BD"]), L("txn.hour", "gte", 2),
                L("event.merchant.category", "neq", "GROCERY")]}, "DECLINE", "SOCIAL_ENGINEERING_SCAM", stop=True)),
    ("If this customer added the payee as a beneficiary 30 minutes ago or less and the amount is 20000 Taka or "
     "more, hold it for the analysts as an account takeover and keep checking the rest.",
     R({"all": [L("counterparty.mins_since_beneficiary_add", "lte", 30), L("event.amount", "gte", 20000)]},
       "HOLD", "ACCOUNT_TAKEOVER")),
    ("Decline it as mule activity and freeze the account when the bank's analysts have confirmed the payee as a "
     "fraudster. Don't check any further rules.",
     R(L("counterparty.confirmed_fraud", "eq", True), "DECLINE", "MULE_ACTIVITY", True, True)),
    ("Hold it for the analysts with no fraud reason when the transfer rail is one of an empty list of values, which "
     "is never true, and keep checking the rest.",
     R(L("event.rail", "in", []), "HOLD", "NONE")),
    ("Decline it as an account takeover, and keep checking the rest, when either the customer failed to log in 3 or "
     "more times in the 25 minutes before this event, or both the sum of the earlier outgoing payments (transfers, "
     "MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this one is more "
     "than 100000 Taka and the device used is \"D-ff02\".",
     R({"any": [L("f.failed_25m", "gte", 3),
                {"all": [L("f.out_sum_60m", "gt", 100000), L("event.device_id", "eq", "D-ff02")]}]},
       "DECLINE", "ACCOUNT_TAKEOVER")),
    ("If the customer failed to log in 3 or more times in the 40 minutes before this event, decline it as an account "
     "takeover and don't check any further rules.",
     R(L("unknown.failed_logins_40m", "gte", 3), "DECLINE", "ACCOUNT_TAKEOVER", stop=True)),
    ("Hold it for the analysts as an account takeover when all of these are true: the customer's latest password "
     "reset was 30 minutes ago or less, the method of the customer's latest password reset was \"CALL_CENTER\", and "
     "the number of MFS cash-outs by the same customer in the 60 minutes before this one is 2 or more. Keep checking "
     "the rest.",
     R({"all": [L("f.mins_since_reset", "lte", 30), L("f.last_reset_method", "eq", "CALL_CENTER"),
                L("f.cash_count_60m", "gte", 2)]}, "HOLD", "ACCOUNT_TAKEOVER")),
    ("Hold it for the analysts as a social engineering scam when the memo contains any of these, ignoring case: "
     "\"লটারি\", \"Prize\". Keep checking the rest.",
     R(L("event.memo", "contains_any", ["লটারি", "Prize"]), "HOLD", "SOCIAL_ENGINEERING_SCAM")),
]


def canon(c):
    """Same meaning, same form: child order, one-child groups and the name of an undefined fact don't matter."""
    if isinstance(c, dict) and set(c) in ({"all"}, {"any"}):
        k = next(iter(c))
        kids = [canon(x) for x in c[k]]
        return kids[0] if len(kids) == 1 else {k: sorted(kids, key=json.dumps)}
    if isinstance(c, dict) and set(c) == {"not"}:
        return {"not": canon(c["not"])}
    if isinstance(c, dict) and "fact" in c:
        f = c["fact"] if c["fact"] in engine.KEYWORDS else "unknown"
        return {"fact": f, "op": c["op"], "value": None if c["op"] == "is_missing" else c.get("value")}
    return c


async def main():
    t0 = time.monotonic()
    got = await compiler.compile_rules([t for t, _ in CASES])
    print(f"{len(CASES)} texts in {time.monotonic() - t0:.2f}s, models {compiler.MODELS}, chunk {compiler.CHUNK}")
    bad = 0
    for text, want in CASES:
        g = got.get(text)
        ok = g is not None and canon(g["when"]) == canon(want["when"]) and g["then"] == want["then"] \
            and g["stop"] == want["stop"]
        bad += not ok
        print("ok  " if ok else "FAIL", text[:90])
        if not ok:
            print("   got ", json.dumps(g, ensure_ascii=False))
            print("   want", json.dumps(want, ensure_ascii=False))
    print(f"{len(CASES) - bad}/{len(CASES)} correct")
    return bad == 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(0 if asyncio.run(main()) else 1)
