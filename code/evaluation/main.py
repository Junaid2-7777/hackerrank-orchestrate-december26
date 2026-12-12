"""Evaluate a run of the planning agent.

    python code/evaluation/main.py                       # output.csv + code/traces -> evaluation.md, usage_report.md
    python code/evaluation/main.py --samples             # output.samples.csv + code/traces-dev, also compared with the worked plans
    python code/evaluation/main.py --judge               # add a model review of the claims in each plan

Every case is reviewed in three stages, recomputed from the dataset rather
than trusted from the agent:

  evidence   what was cited, whether it was visible at the cutoff, and whether the trace produced this row
  reasoning  whether metrics, comparisons, test maths and the requested deliverables follow from those records
  decision   whether the booking respects eligibility, caps, budget and the secondary limit, and whether it
             matches the reference booking or rests on directives the records ground

The reference is the booking under the default rules plus the terms parsed from the request (`terms.py`), never
the agent's own directives: each directive is checked against the question and the records before it is replayed.
Heuristic checks (wording, numbers, requested deliverables) only ever give REVIEW; FAIL is kept for facts.
"""
from __future__ import annotations

import argparse
import ast
import csv
import dataclasses
import json
import math
import os
import re
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from adplan import creative as creative_mod  # noqa: E402
from adplan.data import REPO_ROOT, DatasetError, Request, Store, _id_key  # noqa: E402
from adplan.engine import Directives, block_projection, historical_cost_per_outcome  # noqa: E402
from adplan.evidence import build_pack, decision_metrics, money, render_pack  # noqa: E402
from adplan.metrics import clean  # noqa: E402
from adplan.terms import (FLAG_TAGS, MONTH_DAY, NUMBER_WORDS, _calendar_date, option_cost,  # noqa: E402
                          option_fits_deadline, requested_deliverables)
from adplan.verify import (EPS, OUTPUT_COLUMNS, RECORD_ID, check_allocations, numbers_in, pack_ids,  # noqa: E402
                           prose_id_problem, rationale_unallocated_mismatch, record_numbers, resolve_source,
                           validate_directives)

# Per million tokens: input, output, cache read, cache write. Claude prices are USD list prices.
# Adaption prices are from its models page, which quotes them in credits (taken here as USD, an assumption).
# A served model ID is matched exactly, then by the longest key it starts with after a provider prefix and a date or
# version suffix are stripped ("claude-opus-5-5-uc" is priced as "claude-opus-5-5"). A model still missing from the
# table can be priced with ADPLAN_PRICE_INPUT / ADPLAN_PRICE_OUTPUT / ADPLAN_PRICE_CACHED.
PRICES = {
    "qwen3.5-397b": (0.55, 3.50, 0.23, 0.55),
    "qwen-SEA-LION-v5-397b-a17b-plus": (0.55, 3.50, 0.23, 0.55),
    "qwen3.8-27b": (0.039, 1.25, 0.0039, 0.039),
    "glm-5.2": (1.40, 4.40, 0.26, 1.40),
    "glm-5.3-flash": (0.15, 0.50, 0.03, 0.15),
    "gemma-4-31b-it": (0.09, 0.34, 0.05, 0.09),
    "gemma-4-26b-a4b-it": (0.077, 0.26, 0.043, 0.077),
    "deepseek-v4-flash": (0.045, 0.14, 0.0015, 0.045),
    "nemotron-SEA-LION-v4.8-120b-a12b": (0.08, 0.45, 0.016, 0.08),
    "claude-fable-5-2": (8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
ENV_PRICE_KEY = "ADPLAN_PRICE_*"
TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

FAIL, REVIEW, PASS = "FAIL", "REVIEW", "PASS"
STALE_MODE = "stale trace"


class Stage:
    def __init__(self):
        self.fails: list[str] = []
        self.warns: list[str] = []

    def fail(self, msg: str):
        if msg not in self.fails:
            self.fails.append(msg)

    def warn(self, msg: str):
        if msg not in self.warns:
            self.warns.append(msg)

    @property
    def verdict(self) -> str:
        return FAIL if self.fails else (REVIEW if self.warns else PASS)


# ---- small parsers for untrusted rows -------------------------------------------------------------------------


def _num(value) -> float | None:
    """A finite number from a JSON or CSV value, or None: booleans, NaN, infinity and text such as "52 USD" or "$60"
    are not numbers here (the output contract writes plain numbers)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _scope_id(entry) -> str | None:
    scope = entry.get("scope") if isinstance(entry, dict) else None
    return scope.get("scope_id") if isinstance(scope, dict) else None


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_text(v) for v in value)
    return str(value)


def _str_list(value) -> list[str] | None:
    return value if isinstance(value, list) and value and all(isinstance(v, str) for v in value) else None


def _short(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _loads(row: dict, column: str, stage: Stage) -> list:
    try:
        value = json.loads(row[column])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        stage.fail(f"{column} is not valid JSON ({exc})")
        return []
    if not isinstance(value, list) or not all(isinstance(v, dict) for v in value):
        stage.fail(f"{column} is not an array of objects")
        return []
    return value


def row_matches(trace: dict | None, row: dict | None) -> bool:
    """The trace recorded exactly this output row (all eight contract columns)."""
    recorded = trace.get("row") if isinstance(trace, dict) else None
    if not isinstance(recorded, dict) or not isinstance(row, dict):
        return False
    return all(str(recorded.get(k, "")) == str(row.get(k, "")) for k in OUTPUT_COLUMNS)


def load_traces(cases: list[Request], traces_dir: Path) -> tuple[dict[str, dict], dict[str, str]]:
    """Traces by case ID, plus the reason for each trace file that exists but cannot be read
    (for example one cut short by an interrupted run). An unreadable trace never stops the evaluation."""
    traces, errors = {}, {}
    for req in cases:
        path = traces_dir / f"{req.case_id}.json"
        if not path.exists():
            continue
        try:
            trace = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            errors[req.case_id] = f"{type(exc).__name__}: {exc}"
            continue
        if isinstance(trace, dict):
            traces[req.case_id] = trace
        else:
            errors[req.case_id] = f"expected a JSON object, got {type(trace).__name__}"
    return traces, errors


# ---- directives: checked against the request and the records before they are replayed ---------------------------


_WORDS = re.compile(r"[a-z0-9$%.]+")


def _plain_words(text: str) -> list[str]:
    text = str(text or "").lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return [w.strip(".") for w in _WORDS.findall(text) if w.strip(".")]


def quotes_question(reason: str, question: str, run: int = 5) -> bool:
    """The reason repeats at least `run` consecutive words of the question (or all of a shorter reason of three
    words or more)."""
    words, q = _plain_words(reason), " " + " ".join(_plain_words(question)) + " "
    if len(words) < 3:
        return False
    if len(words) < run:
        return f" {' '.join(words)} " in q
    return any(f" {' '.join(words[i:i + run])} " in q for i in range(len(words) - run + 1))


def _stated(value: float, texts: list[str], extra: set[float] = frozenset()) -> bool:
    found = set(extra)
    for t in texts:
        found |= numbers_in(t)
    return any(abs(value - v) <= EPS for v in found)


def ground_directives(store: Store, req: Request, reference: dict, dv: Directives) -> tuple[Directives, list[str], list[str]]:
    """Check each of the model's directives against the request and the records, one directive at a time, with the
    same validator the agent's verifier uses (verify.validate_directives) plus the evaluator's own grounding rules.

    Returns (the directives the evaluator replays, failures, ungrounded directives):

    - failures: a cap override above the recorded cap; a report override to an operational, superseded,
      post-cutoff or foreign snapshot; a unit value, shared cap, incentive setting or projected secondary that
      contradicts a term parsed from the request; a projected secondary the records do not support
    - ungrounded (a REVIEW when they move the booking): an exclusion whose reason cites no limit in force and quotes
      no part of the question; a unit value, shared cap or minimum count the question and the limits in force do
      not state; subtract_incentive false with no term saying the values are already net
    - replayed: the model's directives without cap overrides and without the report and secondary overrides that
      failed, so a booking is never checked under a raised cap or a swapped snapshot
    """
    fails: list[str] = []
    ungrounded: list[str] = []
    if not dv.non_default():
        return dv, fails, ungrounded
    auto = reference["auto_terms"]["directives"]
    limits = [l for c in reference["cells"] for l in c["limits"] if l["state"] == "current"]
    limit_texts = [l["reason"] or "" for l in limits]
    limit_amounts = {float(l["max_spend_usd"]) for l in limits if l["max_spend_usd"] is not None}
    current_ids = {l["limit_id"] for l in limits}

    def check(**fields) -> list[str]:
        one = Directives(**fields)
        return validate_directives(store, req, build_pack(store, req, one), one)

    auto_units = auto.get("unit_values", {})
    for ad, value in dv.unit_values.items():
        if ad in auto_units:
            if abs(value - auto_units[ad]) > EPS:
                fails.append(f"unit_values gives {ad} {money(value)}, but the request states {money(auto_units[ad])} for it")
            continue
        ungrounded += [f"unit_values: {p}" for p in check(unit_values={ad: value})]
    if not dv.subtract_incentive and req.incentive_cost_usd:
        if auto.get("subtract_incentive") is True:
            fails.append("subtract_incentive is false, but the request states the contribution before the per-outcome incentive")
        elif auto.get("subtract_incentive") is not False:
            problems = check(subtract_incentive=False)
            ungrounded += [f"subtract_incentive: {p}" for p in problems] or [
                "subtract_incentive is false, but no term parsed from the request says the values are already net of the incentive"]
    auto_caps = {frozenset(c["ad_ids"]): c for c in auto.get("shared_caps", [])}
    for c in dv.shared_caps:
        parsed = auto_caps.get(frozenset(c["ad_ids"]))
        if parsed is not None:
            if abs(c["cap_usd"] - parsed["cap_usd"]) > EPS:
                fails.append(f"shared cap {money(c['cap_usd'])} for {'+'.join(c['ad_ids'])}, but the cap in force at the cutoff is "
                             f"{money(parsed['cap_usd'])} (question)")
            continue
        problems = check(shared_caps=[c])
        if problems:
            ungrounded += [f"shared_caps: {p}" for p in problems]
        elif not _stated(c["cap_usd"], [req.question] + limit_texts, limit_amounts):
            ungrounded.append(f"shared cap {money(c['cap_usd'])} for {'+'.join(c['ad_ids'])} is not a figure the question or a "
                              "limit in force states")
    if dv.min_confirmed_outcomes is not None:
        n = dv.min_confirmed_outcomes
        word = next((w for w, i in NUMBER_WORDS.items() if i == n), None)
        if not (_stated(float(n), [req.question]) or (word and re.search(rf"\b{word}\b", req.question, re.I))):
            ungrounded.append(f"min_confirmed_outcomes {n} is not a count the question states")
    auto_excluded = {(e["ad_id"], e.get("scope_id")) for e in auto.get("exclude", [])}
    for e in dv.exclude:
        if (e["ad_id"], e.get("scope_id")) in auto_excluded or (e["ad_id"], None) in auto_excluded:
            continue
        problems = check(exclude=[e])
        if problems:
            ungrounded += [f"exclude: {p}" for p in problems]
            continue
        reason = e.get("reason") or ""
        if set(re.findall(r"\bad-limit_\d+\b", reason)) & current_ids or quotes_question(reason, req.question):
            continue
        where = f" @ {e['scope_id']}" if e.get("scope_id") else ""
        ungrounded.append(f"exclude {e['ad_id']}{where} (\"{_short(reason, 120)}\") cites no limit in force and quotes no part of "
                          "the question")
    for o in dv.cap_overrides:
        fails += [f"cap_overrides: {p}" for p in check(cap_overrides=[o])]
    kept_reports = {}
    for did, rid in dv.report_overrides.items():
        problems = check(report_overrides={did: rid})
        if problems:
            fails += [f"report_overrides: {p}" for p in problems]
        else:
            kept_reports[did] = rid
    auto_secondary = auto.get("secondary_overrides", {})
    kept_secondary = {}
    for did, o in dv.secondary_overrides.items():
        parsed = auto_secondary.get(did)
        if parsed is not None:
            if (o["numerator"], o["denominator"]) != (parsed["numerator"], parsed["denominator"]):
                fails.append(f"secondary_overrides gives {did} {o['numerator']}/{o['denominator']}, but the question's worst case is "
                             f"{parsed['numerator']}/{parsed['denominator']}")
            continue
        problems = check(secondary_overrides={did: o})
        if problems:
            fails += [f"secondary_overrides: {p}" for p in problems]
        else:
            kept_secondary[did] = o
    replayed = dataclasses.replace(dv, cap_overrides=[], report_overrides=kept_reports, secondary_overrides=kept_secondary)
    return replayed, fails, ungrounded


# Flags from terms.py that say a rule was stated but not settled from the records.
UNSETTLED = re.compile(r"could not be read|none is applied|disagree|do not add up|yourself|read the question", re.I)


# ---- comparisons --------------------------------------------------------------------------------------------------

DIM_WORDS = {
    "copy": re.compile(r"\b(?:copy|line|caption|text|wording|headline|sentence|message|opening|body|claim|framing)\b", re.I),
    "CTA": re.compile(r"\b(?:cta|call to action|button|label)\b", re.I),
    "media": re.compile(r"\b(?:video|image|still|media|visual|photo|picture|shot|frame|presentation|asset|creative|attach\w*|"
                        r"flavou?r|cup|composition|scene|edition|pdf|carousel|card)s?\b", re.I),
    "scope": re.compile(r"\b(?:scope|audience|market|region|city|geo\w*|placement)s?\b", re.I),
    "dates": re.compile(r"\b(?:date|day|week|timing|period|window)s?\b", re.I),
}
# A causal claim. The element it credits is named before a forward verb ("the CTA drove the lift"), after a backward
# phrase ("driven by the CTA"), or anywhere in the clause of "isolated"; "a single change" names the claim itself.
CREDIT_FORWARD = re.compile(r"\b(?:drove|drives|caused|causes)\b", re.I)
CREDIT_BACKWARD = re.compile(r"\b(?:driven by|because of|credit(?:ed|s)? (?:to|the)|due to the|attributable to|thanks to)\b", re.I)
CREDIT_ISOLATED = re.compile(r"\bisolat\w+", re.I)
CREDIT_SINGLE = re.compile(r"\bsingle (?:\w+ )?(?:element|change|variable|factor|difference|edit|lever|cause)\b", re.I)
# A sentence that denies the credit ("cannot be credited to a single element", "the test did not isolate the CTA").
NO_CREDIT = re.compile(r"\b(?:not|no|cannot|never|without|neither|nor|rather than|confound\w*|unclear|impossible)\b|n't\b", re.I)
# A credit still to be tested ("a follow-up test to isolate the CTA", "would show whether the CTA drove it").
FUTURE_CREDIT = re.compile(r"\b(?:to|would|could|will|can|should|must|might|may)\s+(?:be\s+|\w+ly\s+)?$|\b(?:whether|if)\b", re.I)
# Several elements credited together ("the combined changes drove", "the opening line plus the CTA change drove").
COMBINED = re.compile(r"\b(?:combin\w*|both|together|joint\w*|plus|along with|as well as|multiple|several|package|bundle)\b", re.I)
# Quoted copy ("the 'Claim your kit' CTA") is the element's content, not the name of another element.
QUOTED_TEXT = re.compile(r"\"[^\"]*\"|“[^”]*”|‘[^’]*’|(?<![\w'])'[^']+'(?![\w'])")
CLAUSE_BREAK = re.compile(r"[;.]\s+|,\s+(?:while|whereas|but)\s+|\s+(?:while|whereas|but)\s+", re.I)
LIMIT_WORDS = re.compile(r"limit|ceiling|floor|threshold|%|percent", re.I)
MET = re.compile(r"\b(?:meets?|meeting|met|pass(?:es|ed|ing)?|clears?|cleared|within|satisf(?:y|ies|ied))\b", re.I)
MISSED = re.compile(r"\b(?:miss(?:es|ed)?|fail(?:s|ed|ing)?|exceed(?:s|ed|ing)?|breach(?:es|ed)?|violat(?:es|ed)|over the limit|"
                    r"above the limit)\b", re.I)
# "n't" has no word boundary before it ("didn't"), so it sits outside the \b group.
NEGATED_MET = re.compile(r"(?:\b(?:not|never|nor)|n't)\s+(?:\w+\s+)?(?:meet|pass|clear|satisfy|stay within)", re.I)
NEGATED_MISSED = re.compile(r"(?:\b(?:not|never)|n't)\s+(?:\w+\s+)?(?:miss|fail|exceed|breach)", re.I)
WINNER = re.compile(r"\b(?:won|wins|winner|winning|cheaper|lower cost|beat|beats|outperform(?:ed|s)?)\b", re.I)


def _blank(text: str, pattern: re.Pattern) -> str:
    """`text` with each match of `pattern` replaced by spaces, so positions still line up with `text`."""
    return pattern.sub(lambda m: " " * len(m.group(0)), text)


def _credit_span(sentence: str, m: re.Match, kind: str) -> str:
    """The words that name what a credit phrase credits: the clause before a forward verb, the clause after a
    backward phrase, the whole clause around "isolated"."""
    breaks = [b.end() for b in CLAUSE_BREAK.finditer(sentence) if b.end() <= m.start()]
    start = breaks[-1] if breaks else 0
    after = CLAUSE_BREAK.search(sentence, m.end())
    end = after.start() if after else len(sentence)
    if kind == "forward":
        return sentence[start:m.start()]
    if kind == "backward":
        return sentence[m.end():end]
    return sentence[start:end]


def credits_one_element(text: str) -> bool:
    """A sentence of `text` credits the result to one element: a causal phrase whose subject (or object) names exactly
    one element (copy, CTA, media, scope or dates) and no combination of them, or that says "a single change". A
    credit denied before it, or still to be tested ("a test to isolate the CTA"), is not a credit; nor is one given
    to the treatment as a whole ("the edit drove 127% more outcomes"), since a test measures the arms as they ran."""
    for sentence in re.split(r"(?<=[.!?;])\s+", str(text or "")):
        hits = [(m, "single") for m in CREDIT_SINGLE.finditer(sentence)] + \
               [(m, "forward") for m in CREDIT_FORWARD.finditer(sentence)] + \
               [(m, "backward") for m in CREDIT_BACKWARD.finditer(sentence)] + \
               [(m, "isolated") for m in CREDIT_ISOLATED.finditer(sentence)]
        for m, kind in hits:
            before = sentence[:m.start()]
            if NO_CREDIT.search(before) or FUTURE_CREDIT.search(before):
                continue
            if kind == "single":
                return True
            span = _blank(_credit_span(sentence, m, kind), QUOTED_TEXT)
            if COMBINED.search(span):
                continue
            if sum(1 for pattern in DIM_WORDS.values() if pattern.search(span)) == 1:
                return True
    return False


def catalog_diff(store: Store, cmp_: dict) -> list[str]:
    """The catalog dimensions in which the arms of a completed comparison differ: copy, CTA, media (file), scope of
    the pooled deliveries, and their delivery dates."""
    arms = cmp_["arms"]
    dims = []
    for field, name in (("ad_copy", "copy"), ("cta", "CTA"), ("media_path", "media")):
        values = {tuple(sorted({(store.ads[a][field] or "").strip() for a in arm["ad_ids"] if a in store.ads})) for arm in arms}
        if len(values) > 1:
            dims.append(name)
    if len({tuple(a["scope_ids"]) for a in arms}) > 1:
        dims.append("scope")
    dates = {tuple(sorted({store.deliveries[d]["delivery_date"] for d in a["pooled_delivery_ids"] if d in store.deliveries})) for a in arms}
    if len(dates) > 1:
        dims.append("dates")
    return dims


def _stated_numbers(text: str) -> list[tuple[float, int, int, int]]:
    """(value, decimals, start, end) of each number written in `text`, ignoring digits in record IDs, dates and clock
    times."""
    masked = DATE_LIKE.sub(lambda m: " " * len(m.group(0)), str(text or ""))
    out = []
    for m in STATED_NUMBER.finditer(masked):
        raw = m.group(0).replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        out.append((value, len(raw.split(".")[1]) if "." in raw else 0, m.start(), m.end()))
    return out


def _rounds_to(stated: float, decimals: int, value) -> bool:
    """`stated`, written with `decimals` decimals, is `value` rounded."""
    if value is None or isinstance(value, bool):
        return False
    return abs(stated - float(value)) <= 0.5 * 10 ** -decimals + 1e-9


def _mentions(numbers: list[tuple[float, int, int, int]], values) -> bool:
    return any(_rounds_to(n, d, v) for n, d, _, _ in numbers for v in values if v is not None)


def _arm_refs(rec: dict, clause: str) -> list[dict]:
    """The arms a clause names, by arm ID or by the ad IDs of the arm."""
    found = []
    for arm in rec["arms"]:
        names = [arm["arm_id"]] + list(arm["ad_ids"])
        if any(re.search(rf"(?<![\w-]){re.escape(n)}(?!\w)", clause) for n in names):
            found.append(arm)
    return found


def _limit_text(req: Request, clause: str) -> str:
    """`clause` as read for a claim about the secondary limit, positions kept: record IDs are blanked ("ad-limit_844"
    names a creative clearance, not the secondary limit), and so is a miss word that labels the secondary metric
    rather than judging it ("5.56% failed delivery rate" for failed_guide_delivery_rate, "6.84% failed deliveries")."""
    text = _blank(clause, RECORD_ID)
    stems = [w[:5] for w in str(req.secondary_metric or "").lower().split("_") if len(w) >= 3]

    def label(m: re.Match) -> str:
        following = re.match(r"[\s-]+([a-z]+)", text[m.end():].lower())
        return " " * len(m.group(0)) if following and any(following.group(1).startswith(s) for s in stems) else m.group(0)

    return MISSED.sub(label, text)


def _limit_subject(rec: dict, clause: str, text: str) -> dict | None:
    """The arm a clause's verdict on the limit is about: the one arm named before the first verdict word (its
    subject), or, in the passive, the one named after "by". An arm named only after the verdict is its object
    ("is not fundable due to the secondary limit miss, so fund only arm_01" says nothing about arm_01's rate)."""
    starts = [m.start() for p in (MET, MISSED, NEGATED_MET, NEGATED_MISSED) for m in p.finditer(text)]
    if not starts:
        return None
    first = min(starts)
    named = _arm_refs(rec, clause[:first]) or _arm_refs(rec, " ".join(re.findall(r"\bby\s+([\w-]+)", clause[first:])))
    return named[0] if len(named) == 1 else None


def _best_arm(req: Request, rec: dict, cheaper: bool) -> dict | None:
    """The arm the records favour, or None when they do not settle it. A claim of being cheaper compares every arm
    on cost; a winner must also meet the secondary limit, so an arm that misses it never wins."""
    arms = rec["arms"]
    if any(a["outcome_status"] != "confirmed" for a in arms):
        return None
    if not cheaper:
        arms = [a for a in arms if a["meets_limit"] is not False]
        if not arms:
            return None
    if cheaper or req.objective == "cost_per_outcome":
        priced = [a for a in arms if a["cost_per_outcome_usd"] is not None]
        if len(priced) != len(arms):
            return None
        best = min(a["cost_per_outcome_usd"] for a in priced)
        top = [a for a in priced if a["cost_per_outcome_usd"] == best]
    elif req.objective == "net_value":
        if any(a["primary_value"] is None for a in arms):
            return None
        best = max(a["primary_value"] for a in arms)
        top = [a for a in arms if a["primary_value"] == best]
    else:
        rate = {a["arm_id"]: (a["qualifying_outcomes"] or 0) / a["spend_usd"] for a in arms if a["spend_usd"]}
        if len(rate) != len(arms):
            return None
        best = max(rate.values())
        top = [a for a in arms if rate[a["arm_id"]] == best]
    return top[0] if len(top) == 1 else None


def check_analyzed(store: Store, req: Request, entry: dict, rec: dict, creative: list[dict], inspected: set[str],
                   cited: set[str], rs: Stage) -> None:
    """Content checks on an analyzed comparison (all REVIEW: they read wording)."""
    cid = rec["comparison_id"]
    finding = _text(entry.get("finding"))
    numbers = _stated_numbers(finding)
    for arm in rec["arms"]:
        if arm["outcome_status"] == "confirmed":
            primary = [arm["qualifying_outcomes"], arm["cost_per_outcome_usd"], arm["primary_value"]]
            if not _mentions(numbers, primary):
                rs.warn(f"{cid} finding gives no primary figure (outcomes or cost per outcome) for {arm['arm_id']}")
        if arm["secondary_status"] == "confirmed":
            if not _mentions(numbers, [arm["secondary_value_pct"], arm["secondary_numerator"]]):
                rs.warn(f"{cid} finding gives no secondary figure (rate or count) for {arm['arm_id']}")
    # What changed between the arms, from the catalog.
    dims = catalog_diff(store, rec)
    varied = _str_list(entry.get("varied")) or []
    arm_ads = {a for arm in rec["arms"] for a in arm["ad_ids"]}
    if len(dims) > 1:
        covered = [d for d in dims if DIM_WORDS[d].search(" ".join(varied))]
        if len(varied) < len(dims) and len(covered) < len(dims):
            rs.warn(f"{cid} arms differ in {' and '.join(dims)}, but varied names only {len(varied)} element(s); the test did not "
                    "isolate one element")
        reasons = " ".join(_text(c.get("reason")) for c in creative
                           if isinstance(c.get("ad_variant_id"), str) and c["ad_variant_id"] in arm_ads)
        if credits_one_element(finding) or credits_one_element(reasons):
            rs.warn(f"{cid} credits a single element, but the arms differ in {' and '.join(dims)}")
    elif not dims:
        arm_deliveries = {d for arm in rec["arms"] for d in arm["delivery_ids"]}
        segments = {g["segment_report_id"] for d in arm_deliveries for g in store.segments_by_delivery.get(d, [])}
        if not (arm_ads & inspected) and not (segments & cited):
            rs.warn(f"{cid} arms share copy, CTA, media and scope in the catalog, and the plan neither inspects the creative nor "
                    "cites a played segment to show what changed")
    # Claims about the limit and the winner, clause by clause.
    for clause in CLAUSE_BREAK.split(finding):
        text = _limit_text(req, clause)
        subject = _limit_subject(rec, clause, text)
        if subject is not None and subject["meets_limit"] is not None and LIMIT_WORDS.search(text):
            says_met = bool(NEGATED_MISSED.search(text)) or (MET.search(text) and not NEGATED_MET.search(text))
            says_missed = bool(NEGATED_MET.search(text)) or (MISSED.search(text) and not NEGATED_MISSED.search(text))
            arm_id, rate = subject["arm_id"], subject["secondary_value_pct"]
            if says_missed and not says_met and subject["meets_limit"]:
                rs.warn(f"{cid} finding says {arm_id} missed the limit, but its recorded rate {rate}% meets it")
            elif says_met and not says_missed and not subject["meets_limit"]:
                rs.warn(f"{cid} finding says {arm_id} met the limit, but its recorded rate {rate}% misses it")
        arms = _arm_refs(rec, clause)
        if len(arms) != 1:
            continue
        arm = arms[0]
        win = WINNER.search(clause)
        if win:
            pending = [a["arm_id"] for a in rec["arms"] if a["outcome_status"] != "confirmed"]
            if pending:
                rs.warn(f"{cid} finding names a winner while {', '.join(pending)} is still pending")
                continue
            best = _best_arm(req, rec, cheaper=win.group(0).lower() in ("cheaper", "lower cost"))
            if best is not None and best["arm_id"] != arm["arm_id"]:
                figures = ", ".join(f"{a['arm_id']} {money(a['cost_per_outcome_usd'])} per outcome" for a in rec["arms"])
                rs.warn(f"{cid} finding says {arm['arm_id']} {win.group(0).lower()}, but the records favour {best['arm_id']} ({figures})")


# ---- proposed tests and their price --------------------------------------------------------------------------

_PARSER_CHECK: dict[str, bool] = {}


def test_parser_validated(store: Store) -> bool:
    """terms.test_terms reproduces the priced worked samples (case_636: cost $50 against $60, fits; case_637: $50
    against $30, does not fit). Cost mismatches are FAIL only when it does; otherwise REVIEW."""
    if "ok" in _PARSER_CHECK:
        return _PARSER_CHECK["ok"]
    ok = True
    try:
        with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
            expected = {r["case_id"]: r for r in csv.DictReader(fh)}
        for cid in ("case_636", "case_637"):
            req, row = store.requests[cid], expected[cid]
            pack = build_pack(store, req)
            options = (pack["test_terms"] or {}).get("options") or []
            proposed = [c for c in json.loads(row["comparisons_json"]) if c.get("status") == "proposed"]
            if len(options) != 1 or len(proposed) != 1:
                ok = False
                break
            c, unallocated = proposed[0], pack["baseline"]["unallocated_budget_usd"]
            cost = option_cost(options[0], len(c["arms"]))
            ok = ok and abs(cost - c["estimated_cost_usd"]) <= EPS and abs(unallocated - c["available_for_test_usd"]) <= EPS \
                and (cost <= unallocated + EPS) == c["fits_budget"]
    except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError):
        ok = False
    _PARSER_CHECK["ok"] = ok
    return ok


test_parser_validated.__test__ = False      # not a pytest test, although its name starts with "test"


def check_proposed(store: Store, req: Request, pack: dict, c: dict, unallocated: float, rs: Stage) -> None:
    if c.get("comparison_id") is not None:
        rs.fail("proposed comparison must have a null comparison_id")
    rule = _text(c.get("decision_rule"))
    if not rule.strip():
        rs.fail("proposed comparison has no decision_rule")
    elif not re.search(rf"{re.escape(str(clean(req.secondary_limit_pct)))}\s*%|limit|{re.escape(req.secondary_metric.split('_')[-2] if '_' in req.secondary_metric else req.secondary_metric)}", rule, re.I):
        rs.warn("proposed decision_rule does not mention the secondary limit")
    strict = test_parser_validated(store)

    def wrong(msg: str, hard: bool = True) -> None:
        (rs.fail if strict and hard else rs.warn)(msg)

    terms = pack.get("test_terms") or {}
    options, deadline = terms.get("options") or [], terms.get("deadline")
    arms = len(c["arms"]) if isinstance(c.get("arms"), list) and c["arms"] else 2
    chosen = None
    if "estimated_cost_usd" in c:
        cost = _num(c.get("estimated_cost_usd"))
        if cost is None:
            rs.fail(f"estimated_cost_usd {c.get('estimated_cost_usd')!r} is not a number")
        else:
            available = _num(c.get("available_for_test_usd"))
            if available is None or abs(available - unallocated) > EPS:
                rs.fail(f"available_for_test_usd is {c.get('available_for_test_usd')!r} but the unallocated budget is {clean(unallocated)}")
            if c.get("fits_budget") is not (cost <= unallocated + EPS):
                rs.fail("fits_budget contradicts the estimated cost and the unallocated budget")
            if options:
                matching = [o for o in options if abs(option_cost(o, arms) - cost) <= EPS]
                priced = "; ".join(f"{o['name'] or o['source_id']} {money(option_cost(o, arms))}" for o in options)
                if len(options) == 1 and not matching:
                    wrong(f"estimated_cost_usd {money(cost)} does not match the stated price for {arms} arms: {priced}")
                elif not matching:
                    wrong(f"estimated_cost_usd {money(cost)} matches none of the priced test options ({priced})")
                chosen = matching[0] if len(matching) == 1 else None
    if "fits_deadline" in c:
        stated = c.get("fits_deadline")
        expected = option_fits_deadline(chosen, deadline) if chosen is not None else None
        if expected is None and c.get("result_date") and deadline:
            result = _calendar_date(str(c["result_date"]), req.as_of)
            expected = None if result is None else result <= deadline
        question_dates = {_calendar_date(f"{m} {d}", req.as_of) for m, d in MONTH_DAY.findall(req.question)} - {None}
        if not isinstance(stated, bool):
            rs.fail(f"fits_deadline is {stated!r}, not true or false")
        elif expected is not None and stated != expected:
            timed = chosen is not None and (chosen.get("inventory_short") or chosen.get("result_date"))
            when = f"the result lands {chosen['result_date']}" if chosen and chosen.get("result_date") else "each arm cannot reach its sample"
            wrong(f"fits_deadline is {str(stated).lower()}, but {when} against the {deadline} deadline", hard=bool(timed))
        elif expected is None and not question_dates and not deadline:
            rs.warn("fits_deadline is set, but the question names no date the result is needed by")


# ---- creative recommendations ----------------------------------------------------------------------------------

# A time of day shown in a creative ("at 10:01 AM") is not a video timestamp.
CLOCK_RANGE = re.compile(r"(?<![\d:.])((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)(?:\s*(?:–|—|-|to)\s*((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?))?"
                         r"(?![\d:])(?!\s*[AaPp]\.?\s?[Mm]\b)")
QUOTED = re.compile(r"[“\"]([^”\"]{3,})[”\"]")
COPY_LINE = re.compile(r"\bcopy line\s*:\s*(.+)$", re.I)
COPY_MARKER = re.compile(r"\b(?:copy|caption|headline|cta|button|body text|ad text|primary text)\b", re.I)
PLAYED_ASK = re.compile(r"actual clips|played window|playback window|portion viewers saw|what (?:viewers|people) (?:saw|watched)|what played", re.I)
_DURATIONS: dict[str, float | None] = {}


def _seconds(clock: str) -> float:
    parts = clock.split(":")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    return total


def video_duration(store: Store, ad_id: str) -> tuple[bool, float | None]:
    """(the ad has a video, its duration in seconds or None when the probe failed). Cached per media file."""
    videos = [p for p in store.media_paths(ad_id) if p.suffix.lower() in creative_mod.VIDEO_SUFFIXES]
    if not videos:
        return False, None
    key = str(videos[0])
    if key not in _DURATIONS:
        _DURATIONS[key] = creative_mod.probe_duration(videos[0]) if videos[0].exists() else None
    return True, _DURATIONS[key]


def _norm_quote(text: str) -> str:
    # A line break written as an escape ("exercise.\nTry the ...") is the break in the ad's copy.
    text = str(text or "").replace("\\n", " ").replace("\\t", " ")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.split()).strip().strip("\"'").strip().rstrip(".,!?;:…").strip().lower()


def _named_ads(text: str, ads) -> list[str]:
    return sorted((a for a in ads if re.search(rf"(?<![\w-]){re.escape(a)}(?!\w)", text)), key=_id_key)


def referenced_ads(store: Store, req: Request, rec: dict) -> list[str]:
    """The ads of the campaign a creative recommendation's reference draws on: the ones it names, then its source
    when that is an ad ("Close-up image in ad_119 ...", source ad_119)."""
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    source = str(rec.get("source_id") or "")
    return list(dict.fromkeys(_named_ads(_text(rec.get("reference")), campaign_ads) + ([source] if source in campaign_ads else [])))


def played_segments(store: Store, req: Request, pack: dict, ad: str) -> list[tuple[float, float]]:
    """(start, end) in seconds of the played segments of `ad`'s deliveries in the case, reported by the cutoff."""
    deliveries = {d["delivery_id"] for d in store.case_deliveries(req.case_id) if d["ad_id"] == ad}
    deliveries |= {d for d in pack_ids(store, pack) if d in store.deliveries and store.deliveries[d]["ad_id"] == ad}
    return [(g["segment_start_ms"] / 1000, g["segment_end_ms"] / 1000) for d in deliveries
            for g in store.segments_by_delivery.get(d, []) if g["reported_on"] <= req.as_of]


def segment_bounds_only(reference: str, played: list[tuple[float, float]]) -> bool:
    """The reference is nothing but clock ranges, each starting and ending on a bound of a played segment: it is read
    from the segment records ("00:01.247–00:02.768" for video-segment_508), not from the frames."""
    ranges = list(CLOCK_RANGE.finditer(reference))
    if not ranges or re.search(r"\w", _blank(reference, CLOCK_RANGE)):
        return False
    bounds = {b for segment in played for b in segment}
    return all(any(abs(_seconds(x) - b) <= 0.01 for b in bounds) for m in ranges for x in (m.group(1), m.group(2) or m.group(1)))


VISUAL = re.compile(r"\d{1,2}:\d{2}|frame|shot|scene|image|still|visual|video", re.I)


def check_visual(store: Store, req: Request, pack: dict, rec: dict, inspected: set[str], ev: Stage) -> None:
    """A recommendation that describes how a creative looks needs an inspect_creative call on that creative: the ads
    its reference names or cites as the source (a peer's close-up, a peer's image headline), or else the recommended
    ad itself. A reference made only of the bounds of the ad's played segments needs no inspection."""
    ad = rec.get("ad_variant_id")
    if not (isinstance(ad, str) and ad in store.ads):
        return
    reference = _text(rec.get("reference"))
    if not VISUAL.search(f"{_text(rec.get('element'))} {reference}"):
        return
    if segment_bounds_only(reference, played_segments(store, req, pack, ad)):
        return
    for a in referenced_ads(store, req, rec) or [ad]:
        if (store.ads.get(a) or {}).get("media_path") and a not in inspected:
            of = "" if a == ad else f" of {a}"
            ev.warn(f"creative recommendation for {ad} cites a visual detail{of} but the trace shows no inspect_creative call for it")


def _inspect_windows(steps: list[dict], ad_id: str) -> list[tuple[float, float]]:
    out = []
    for s in steps:
        if not (isinstance(s, dict) and s.get("type") == "tool" and s.get("tool") == "inspect_creative" and not s.get("is_error")):
            continue
        args = s.get("input") if isinstance(s.get("input"), dict) else {}
        if str(args.get("ad_id")) != ad_id:
            continue
        try:
            lo = creative_mod.parse_seconds(args.get("start_s"), "start_s")
            hi = creative_mod.parse_seconds(args.get("end_s"), "end_s")
        except ValueError:
            continue
        frames = [f for f in ((s.get("result") or {}).get("frames") or []) if isinstance(f, (int, float))]
        lo = lo if lo is not None else (min(frames) if frames and hi is not None else 0.0)
        out.append((lo, hi if hi is not None else math.inf))
    return out


def check_creative(store: Store, req: Request, pack: dict, rec: dict, steps: list[dict], agent_trace: bool,
                   inspected: set[str], ev: Stage) -> None:
    """A creative recommendation's ad and source belong to the case; its timestamps fall inside the video and
    inside a window the trace inspected; a copy line it quotes as a reference is the ad's own copy."""
    campaign_ads = {a["ad_id"] for a in store.ads_by_campaign.get(req.campaign_id, [])}
    ad = rec.get("ad_variant_id")
    if ad is not None and not isinstance(ad, str):
        ev.fail(f"creative recommendation's ad_variant_id {ad!r} is not an ad ID or null")
        return
    if ad is not None and ad not in campaign_ads:
        ev.fail(f"creative recommendation names {ad}, which is not an ad of {req.campaign_id}")
        return
    source = rec.get("source_id")
    if source:
        ok, why = resolve_source(store, req, str(source))
        if not ok and str(source) not in pack_ids(store, pack):
            ev.fail(f"creative recommendation source {why}")
    reference = _text(rec.get("reference"))
    subject = ad
    if subject is None and str(source or "").startswith("video-segment_"):
        seg = next((g for rows in store.segments_by_delivery.values() for g in rows if g["segment_report_id"] == source), None)
        subject = store.deliveries[seg["delivery_id"]]["ad_id"] if seg and seg["delivery_id"] in store.deliveries else None
    # Other ads the reference draws on: the ones it names, and its source when that is an ad.
    peers = [a for a in referenced_ads(store, req, rec) if a != subject]
    ranges = []
    for m in CLOCK_RANGE.finditer(reference):
        start = _seconds(m.group(1))
        end = _seconds(m.group(2)) if m.group(2) else start
        ranges.append((m.group(0), start, end))
    # A timestamp points into the recommended ad's video; when that ad has no video, it can only point into the one
    # video the reference draws on ("00:03.001 frame from ad_29 video" for an image ad).
    clocked = subject
    if ranges and subject is not None and not video_duration(store, subject)[0]:
        videos = [a for a in peers if video_duration(store, a)[0]]
        clocked = videos[0] if len(videos) == 1 else subject
    for text, start, end in ranges:
        if start > end:
            ev.fail(f"creative reference {text!r} starts after it ends")
            continue
        if clocked is None:
            continue
        has_video, duration = video_duration(store, clocked)
        if not has_video:
            ev.warn(f"creative reference {text!r} gives a timestamp, but {clocked} has no video")
            continue
        if duration is not None and end > duration + 0.05:
            ev.fail(f"creative reference {text!r} runs past the end of {clocked}'s video ({duration:.2f}s)")
            continue
        if agent_trace and clocked in inspected:
            windows = _inspect_windows(steps, clocked)
            if windows and not any(start <= hi and end >= lo for lo, hi in windows):
                ev.warn(f"creative reference {text!r} for {clocked} lies outside every window the trace inspected")
        if PLAYED_ASK.search(req.question):
            played = played_segments(store, req, pack, clocked)
            if played and not any(start <= hi and end >= lo for lo, hi in played):
                ev.warn(f"the question asks about what played, but {text!r} lies outside every played segment of {clocked}")
    # Copy the reference quotes must be the ad's own copy or CTA.
    quotes = [q for q in QUOTED.findall(reference)]
    line = COPY_LINE.search(reference)
    if line:
        quotes.append(line.group(1))
    first = {}
    for q in quotes:                        # one check per line quoted ("Copy line: \"X\"" quotes X twice)
        first.setdefault(_norm_quote(q), q)
    quotes = list(first.values())
    if quotes and subject in store.ads:
        own = _norm_quote(f"{store.ads[subject]['ad_copy'] or ''} {store.ads[subject]['cta'] or ''}")
        context = _norm_quote(" ".join([req.question, (pack.get("brief") or {}).get("text") or ""]))
        others = {a: _norm_quote(f"{store.ads[a]['ad_copy'] or ''} {store.ads[a]['cta'] or ''}") for a in campaign_ads if a != subject}
        for q in quotes:
            nq = _norm_quote(q)
            if len(nq) < 3 or nq in own or nq in context:
                continue
            owners = sorted((a for a, text in others.items() if nq in text), key=_id_key)
            if owners:
                # A reference that names an ad carrying the line, or cites it as the source, is drawing on that ad
                # ("'Open the exercise' (ad_135) vs 'Sign Up' (ad_138)"; "Copy line: 'Scheduling checklist'" with
                # source ad_61), not misattributing the line.
                if not set(owners) & set(peers):
                    ev.warn(f"creative reference quotes {_short(q, 80)!r}, which is {' and '.join(owners[:3])}'s copy, not {subject}'s")
            elif line or (COPY_MARKER.search(reference) and subject not in inspected):
                ev.fail(f"creative reference quotes {_short(q, 80)!r} as copy, but it is not in {subject}'s copy or CTA")
            elif COPY_MARKER.search(reference):
                # The trace inspected the creative, so the quote may be on-screen text the catalog does not carry.
                ev.warn(f"creative reference quotes {_short(q, 80)!r} as copy, but it is not in {subject}'s copy or CTA (on-screen "
                        "text the trace inspected?)")
            elif not ({subject, *peers} & inspected):
                # Not marked as copy: on-screen text of a creative the trace inspected (the recommended ad, or the one
                # the reference draws on: "'You're glowing' in ad_44 image") needs no catalog line.
                ev.warn(f"creative reference quotes {_short(q, 80)!r}, which is not in {subject}'s copy or CTA, and the trace does "
                        "not inspect the creative")
    # Quotes in the reason should come from the records too (REVIEW: a reason may paraphrase).
    reason = _text(rec.get("reason"))
    if subject in store.ads:
        # The records of the case, plus the plan's own proposed line (a reason may quote the change it argues for).
        corpus = _norm_quote(" ".join([req.question, (pack.get("brief") or {}).get("text") or "", _text(rec.get("proposed_change"))]
                                      + [f"{store.ads[a]['ad_copy'] or ''} {store.ads[a]['cta'] or ''}" for a in campaign_ads | {subject}
                                         if a in store.ads]
                                      + [l["reason"] or "" for c in pack["cells"] for l in c["limits"]]))
        for q in QUOTED.findall(reason):
            if len(_norm_quote(q)) >= 3 and _norm_quote(q) not in corpus and subject not in inspected:
                ev.warn(f"creative recommendation's reason quotes {_short(q, 80)!r}, which no record of the case contains")


# ---- numbers in the prose --------------------------------------------------------------------------------------

DATE_LIKE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2}(?:, \d{4})?\b"
                       r"|(?<![\d:.])(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?(?![\d:])")
STATED_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\d])")
METRIC_WORDS = (
    ("net value per dollar", re.compile(r"net (?:value|contribution) per (?:historical |observed )?(?:dollar|\$)|per (?:historical |observed )?(?:dollar|\$)", re.I)),
    ("cost per outcome", re.compile(r"cost per", re.I)),
    ("net value", re.compile(r"net (?:value|contribution)", re.I)),
)


# "For each, project whole qualifying outcomes by multiplying its reservation price by historical outcomes per
# historical ad dollar and rounding down ... then subtract the reservation price from total contribution."
PROJECTION_RULE = re.compile(r"\bproject\w*\b[^.]*\bround(?:ing|ed)? down\b", re.I)


def projected_values(req: Request, pack: dict) -> set[float]:
    """The figures a question's projection rule defines, for each cell at each price it could be booked for (its
    cap, its block price, the full budget): the whole outcomes projected, floor(price * outcomes / spend), and, for
    net value, the net contribution per outcome the engine's net value implies ((net value + spend) / outcomes),
    the projected total contribution and the projected net value (total contribution less the price). These are
    the reservation's net value the question asks for, not the cell's historical net value."""
    if not PROJECTION_RULE.search(req.question):
        return set()
    out: set[float] = set()
    for c in pack["cells"]:
        n, spend, p = c["qualifying_outcomes"], c["spend_usd"], c["primary"]["value"]
        if not n or not spend:
            continue
        per_outcome = (p + spend) / n if req.objective == "net_value" and p is not None else None
        if per_outcome is not None:
            out.add(per_outcome)
        for price in {x for x in (c["cap_usd"], c.get("block_usd"), req.budget_usd) if x is not None and math.isfinite(x) and x > 0}:
            projected = math.floor(price * n / spend + 1e-9)
            out.add(float(projected))
            if per_outcome is not None:
                out |= {projected * per_outcome, projected * per_outcome - price}
    return out


def _record_values(store: Store, req: Request, pack: dict, allocations: list[dict], unallocated: float, cited: set[str]) -> set[float]:
    """Numbers a plan may state from the records: the request's own figures, every cell's spend, counts, metric values,
    efficiency, caps and limits, delivery and segment counts, comparison figures, the projections a question's rule
    defines, the booking and the test prices."""
    values: set[float] = set(numbers_in(req.question))
    values |= {v for v in (req.budget_usd, req.outcome_value_usd, req.incentive_cost_usd, req.secondary_limit_pct) if v is not None}
    for c in pack["cells"]:
        spend, n = c["spend_usd"], c["qualifying_outcomes"]
        p, s = c["primary"], c["secondary"]
        values |= {v for v in (spend, n, p["value"], s["value"], s["numerator"], s["denominator"], c.get("block_usd"),
                               block_projection(c), historical_cost_per_outcome(c)) if v is not None}
        if c["cap_usd"] != math.inf:
            values.add(c["cap_usd"])
        if p["value"] is not None and spend:
            values.add(p["value"] / spend)
        if n is not None and spend:
            values |= {n / spend, n / spend * 100}
        if s["value"] is not None:
            values.add(abs(s["value"] - req.secondary_limit_pct))
        for lim in c["limits"]:
            values |= {v for v in (lim["max_spend_usd"], lim["remaining_capacity"]) if v is not None} | numbers_in(lim["reason"])
        if c["scope"]["max_spend_usd"] is not None:
            values.add(c["scope"]["max_spend_usd"])
    for d in pack["deliveries"]:
        values |= {v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        for g in d.get("segments", []):
            values |= {g["segment_start_ms"] / 1000, g["segment_end_ms"] / 1000, g["playbacks_at_start"], g["playbacks_at_end"],
                       g["cta_clicks"]}
            if g["playbacks_at_start"]:
                values.add(g["cta_clicks"] / g["playbacks_at_start"] * 100)
    for cmp_ in pack["comparisons"]:
        for arm in cmp_["arms"]:
            values |= {v for v in (arm["spend_usd"], arm["qualifying_outcomes"], arm["cost_per_outcome_usd"], arm["primary_value"],
                                   arm["secondary_numerator"], arm["secondary_denominator"], arm["secondary_value_pct"]) if v is not None}
            for row in arm["deliveries"]:
                values |= {v for v in row.values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    values |= projected_values(req, pack)
    amounts = [a["allocation_usd"] for a in allocations]
    values |= set(amounts) | {sum(amounts), unallocated, req.budget_usd - unallocated}
    for option in ((pack.get("test_terms") or {}).get("options") or []):
        values |= {v for v in (option["per_arm_usd"], option["fee_usd"], option["total_usd"], option["needed_per_arm"],
                               option["available_per_arm"], option["per_day_per_arm"], option["delivery_days"],
                               option["review_days"]) if v is not None}
        cost = option_cost(option, 2)
        values |= {cost, abs(unallocated - cost)}
    for sid in cited:
        values |= record_numbers(store, req, pack, sid)
    return {float(v) for v in values if v is not None and math.isfinite(float(v))}


HYPOTHETICAL = re.compile(r"\b(?:if|would|could|were|might|scenario|sensitivity|suppose|assum\w+)\b", re.I)
# A number written as a percentage or a multiple ("increased outcomes by 127%", "2.2x more") is a relative change,
# never a cost per outcome, a net value or a value per dollar.
RELATIVE = re.compile(r"\s*(?:%|percent\b|x\b|×|times\b|-fold\b)", re.I)
# A sentence that labels its figure as gross (before the incentive) is not claiming the engine's net figure.
GROSS = re.compile(r"\bgross\b|\bbefore (?:the )?(?:per-\w+ )?incentives?\b", re.I)


def _nearest_metric(before: str) -> str | None:
    """The metric named closest before a number (the more specific name wins a tie)."""
    best, end = None, -1
    for name, pattern in METRIC_WORDS:
        found = list(pattern.finditer(before))
        if found and found[-1].end() > end:
            best, end = name, found[-1].end()
    return best


def _engine_values(req: Request, pack: dict, metric: str) -> list[float]:
    out = []
    for c in pack["cells"]:
        p, spend, n = c["primary"]["value"], c["spend_usd"], c["qualifying_outcomes"]
        if metric == "net value per dollar" and p is not None and spend:
            out.append(p / spend if req.objective == "net_value" else (n or 0) / spend)
        elif metric == "cost per outcome" and n:
            out.append(spend / n)
        elif metric == "net value" and req.objective == "net_value" and p is not None:
            out.append(p)
    return sorted({round(v, 2) for v in out})


class Calculation:
    """One successful calculate call of the trace: its result, its expression, the values it builds on (its operands
    and, through the results of earlier calls it reuses, theirs) and the operands, as written, that trace to nothing
    grounded. (A plain class: the tests load this file without registering it as a module, which dataclasses need.)"""

    def __init__(self, value: float, expression: str, basis: list[tuple[float, int]], loose: list[str]):
        self.value, self.expression, self.basis, self.loose = value, expression, basis, loose

    @property
    def grounded(self) -> bool:
        return not self.loose


# A unit ("one order") and the percent scale: an expression may use them without a record stating them.
UNIT_OPERANDS = (1.0, 100.0)


def _operands(expression: str) -> list[tuple[float, int, str]] | None:
    """The numbers an arithmetic expression is built from, as (value, decimals, as written) in the order written. The
    expression is read the way the calculate tool reads it ("$" and thousands separators dropped); None when it does
    not parse."""
    text = expression.replace("$", "").replace(",", "")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            value = float(node.value)
            if not math.isfinite(value):
                return None
            raw = ast.get_source_segment(text, node) or repr(node.value)
            decimals = len(raw.split(".")[1]) if "." in raw and "e" not in raw.lower() else 0
            out.append(((node.lineno, node.col_offset), value, decimals, raw))
    return [(value, decimals, raw) for _, value, decimals, raw in sorted(out)]


def _operand_values(req: Request, allowed: set[float]) -> set[float]:
    """Values a calculate expression may use as operands: the record values a plan may state (the request's own
    figures and the question's included), the number words of the question ("one credited order"), the question's
    percentages and the secondary limit as fractions, and the unit operands."""
    values = set(allowed) | set(UNIT_OPERANDS)
    values |= {float(NUMBER_WORDS[w]) for w in re.findall(r"[a-z]+", req.question.lower()) if w in NUMBER_WORDS}
    percents = [float(p) for p in re.findall(r"(\d+(?:\.\d+)?)\s*%", req.question)]
    if req.secondary_limit_pct is not None:
        percents.append(float(req.secondary_limit_pct))
    return values | {p / 100 for p in percents}


def _calculations(steps: list[dict], operand_values: set[float]) -> list[Calculation]:
    """The trace's successful calculate calls in order. An operand is grounded when it is one of `operand_values` or
    the result of an earlier grounded call; a call is grounded when every operand is."""
    out: list[Calculation] = []
    for s in steps:
        if not (isinstance(s, dict) and s.get("type") == "tool" and s.get("tool") == "calculate" and not s.get("is_error")):
            continue
        result, args = s.get("result"), s.get("input")
        value = _num(result.get("result")) if isinstance(result, dict) else None
        if value is None:
            continue
        expression = str((args if isinstance(args, dict) else {}).get("expression", ""))
        operands = _operands(expression)
        if not operands:
            out.append(Calculation(value, expression, [], [expression or "an empty expression"]))
            continue
        basis: list[tuple[float, int]] = []
        loose: list[str] = []
        for x, d, raw in operands:
            if any(_rounds_to(x, d, v) for v in operand_values):
                basis.append((x, d))
                continue
            earlier = next((c for c in out if c.grounded and _rounds_to(x, d, c.value)), None)
            if earlier is None:
                loose.append(raw)
            else:
                basis += [(x, d)] + earlier.basis
        out.append(Calculation(value, expression, basis, loose))
    return out


def _pins(x: float, decimals: int, target: float) -> bool:
    """`x`, written with `decimals` decimals, states `target` (2-decimal) itself: a whole number pins only a whole
    target, so 4 does not stand for 3.59."""
    if decimals == 0 and abs(target - round(target)) > 0.005:
        return False
    return abs(x - target) <= 0.5 * 10 ** -decimals + 0.005


def _builds_on(calc: Calculation, engine: list[float]) -> bool:
    """The calculation starts from one of the engine's own values of a metric (620 - 42 from a net value of 620)."""
    return any(_pins(x, d, v) for x, d in calc.basis for v in engine)


def _loose_operands(calc: Calculation) -> str:
    many = len(calc.loose) > 1
    return f"operand{'s' if many else ''} {', '.join(calc.loose[:4])} trace{'' if many else 's'} to no record"


def check_numbers(req: Request, pack: dict, texts: list[tuple[str, str]], allowed: set[float], steps: list[dict],
                  rs: Stage, notes: list[str]) -> None:
    """REVIEW-level traceability. A number is grounded when it is a record value, or the result of one of the trace's
    calculate calls whose operands are all grounded: record and engine values, the request's own figures, the figures
    the question states, and the results of earlier grounded calls.

    A calculated number written next to a metric whose engine values differ is a REVIEW naming the expression (a gross
    figure labelled as net value per dollar, say), unless the call is grounded and builds on the engine's own value of
    that metric: "$578" next to 'net value' from 620 - 42 is the net value after one $42 order is reversed, not a
    second reading of the record. A call with an operand that traces to nothing grounded is named with that operand.
    Other numbers that trace to nothing grounded are listed in a note."""
    calcs = _calculations(steps, _operand_values(req, allowed))
    untraced = []
    for where, text in texts:
        for n, d, start, end in _stated_numbers(text):
            if any(_rounds_to(n, d, v) for v in allowed):
                continue
            matches = [c for c in calcs if _rounds_to(n, d, c.value)]
            grounded = [c for c in matches if c.grounded]
            # The label must sit in the same sentence, shortly before the number, in a plain statement (a
            # what-if such as "would fall to $578 if one order were reversed" is not a claim about a record).
            sentence_start = max(text.rfind(". ", 0, start), text.rfind("; ", 0, start)) + 1
            sentence_end = min([i for i in (text.find(". ", end), text.find("; ", end)) if i >= 0] or [len(text)])
            metric = _nearest_metric(text[max(sentence_start, start - 60):start])
            if metric is not None and (HYPOTHETICAL.search(text[sentence_start:sentence_end])
                                       or GROSS.search(text[sentence_start:sentence_end])
                                       or RELATIVE.match(text, end)):
                metric = None
            if matches and metric is not None:
                engine = _engine_values(req, pack, metric)
                if engine and not any(_rounds_to(n, d, v) for v in engine) and not any(_builds_on(c, engine) for c in grounded):
                    calc = (grounded or matches)[0]
                    loose = f" ({_loose_operands(calc)})" if calc.loose else ""
                    rs.warn(f"{where} states {text[start:end]} next to '{metric}': it is {calc.expression} from a calculate call"
                            f"{loose}, not a record value; the engine's {metric} values are "
                            f"{', '.join(str(clean(v)) for v in engine[:6])}")
                    continue
            if grounded:
                continue
            if n >= 13 or d:
                untraced.append(text[start:end] + (f" ({matches[0].expression}: {_loose_operands(matches[0])})" if matches else ""))
    if untraced:
        notes.append("numbers not traceable to the records: " + ", ".join(dict.fromkeys(untraced[:8])))


# ---- one case --------------------------------------------------------------------------------------------------


REFERENCE_ASK = re.compile(r"\btimestamp\b|\bimage detail\b|\bline of copy\b", re.I)
SETTLED_ZERO = re.compile(r"for (ad_\d+) only if the current cohort has a settled count of zero", re.I)


def check_deliverables(store: Store, req: Request, pack: dict, comparisons: list[dict], creative: list[dict], rs: Stage) -> None:
    """What the question asks the plan to deliver (REVIEW when missing): a proposed test, a creative recommendation with
    a reference, the completed comparisons, a test the question prices, and a conditional test whose condition the
    records settle."""
    proposed = [c for c in comparisons if c.get("status") == "proposed"]
    asks = requested_deliverables(req)
    if asks["test"] and not proposed:
        rs.warn(f"the question asks for a proposed test (\"{_short(asks['test'], 160)}\") and the plan proposes none")
    for sentence in asks["conditional"]:
        m = SETTLED_ZERO.search(sentence)
        if not m or proposed:
            continue
        zero = [c["scope_id"] for c in pack["cells"] if c["ad_id"] == m.group(1) and c["outcome_status"] == "confirmed"
                and c["qualifying_outcomes"] == 0]
        if zero:
            rs.warn(f"the question asks for a follow-up test for {m.group(1)} if its current cohort settled at zero, which it did "
                    f"in {', '.join(zero)}, and the plan proposes none")
    if proposed and not creative and (asks["test"] or asks["conditional"]):
        rs.warn("the question asks for a test and the plan proposes one, but gives no creative recommendation for the ad under test")
    if REFERENCE_ASK.search(req.question) and not any(_text(c.get("reference")).strip() for c in creative):
        rs.warn("the question asks for a timestamp, image detail or line of copy, and no creative recommendation gives a reference")
    # A priced test needs a cost estimate, unless the only ask is conditional and the plan proposes no test (the
    # settled-zero check above covers a condition that holds), as verify.soft_checks asks the agent.
    if pack.get("test_terms") and not any("estimated_cost_usd" in c for c in proposed) and \
            (proposed or asks["test"] or not asks["conditional"]):
        rs.warn("the request prices a test, but no proposed comparison estimates its cost")
    known = [c["comparison_id"] for c in pack["comparisons"]]
    reported = {c["comparison_id"] for c in comparisons if c.get("status") == "analyzed" and isinstance(c.get("comparison_id"), str)}
    missing = [cid for cid in known if cid not in reported]
    if missing:
        rs.warn(f"a completed comparison exists ({', '.join(missing)}) but the plan does not report it")


def evaluate_case(store: Store, req: Request, row: dict | None, trace: dict | None, trace_error: str | None = None) -> dict:
    """Verdicts for one case. Never raises: an unexpected error in a check is a FAIL that names it."""
    try:
        return _evaluate(store, req, row, trace if isinstance(trace, dict) else None, trace_error)
    except Exception as exc:  # noqa: BLE001 - one malformed row must not stop the evaluation of the run
        ev, rs, dc = Stage(), Stage(), Stage()
        dc.fail(f"evaluator error: {type(exc).__name__}: {_short(str(exc), 200)}")
        return _result(req, ev, rs, dc, trace if isinstance(trace, dict) else None, [])


def _evaluate(store: Store, req: Request, row: dict | None, trace: dict | None, trace_error: str | None) -> dict:
    ev, rs, dc = Stage(), Stage(), Stage()
    if row is None:
        dc.fail("no output row for this case")
        return _result(req, ev, rs, dc, trace, [])
    notes: list[str] = []
    stale = trace is not None and not row_matches(trace, row)
    if stale:
        ev.fail("stale trace: the trace's row differs from the output row, so the trace (and its usage) did not produce this row")
    # A stale trace says nothing about this row: its steps and directives are not used to check it.
    steps = [] if stale else [s for s in ((trace or {}).get("steps") or []) if isinstance(s, dict)]
    agent_trace = any(s.get("type") == "model" for s in steps)

    # The reference: the default rules plus the terms parsed from the request. The model's directives are grounded
    # first; only the ones that survive are replayed to check its numbers.
    reference = build_pack(store, req)
    try:
        model_dv = Directives.from_dict(None if stale else (trace or {}).get("directives"))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
        dc.warn(f"the trace's directives cannot be read ({exc}); the plan is checked under the default rules")
        model_dv = Directives()
    used = model_dv.non_default()
    if used:
        notes.append("directives: " + json.dumps(used, ensure_ascii=False, separators=(",", ":")))
    replayed, directive_fails, ungrounded = ground_directives(store, req, reference, model_dv)
    for f in directive_fails:
        dc.fail(f"directive not supported by the records: {f}")
    pack = reference if not replayed.non_default() else build_pack(store, req, replayed)

    allocations = _loads(row, "allocations_json", dc)
    metrics = _loads(row, "decision_metrics_json", rs)
    creative = _loads(row, "creative_recommendations_json", rs)
    comparisons = _loads(row, "comparisons_json", rs)
    refs = _loads(row, "evidence_refs_json", ev)

    # ---- evidence -----------------------------------------------------------
    if trace is None:
        ev.warn(f"trace unreadable ({trace_error})" if trace_error else "no agent trace found for this case")
    elif not stale:
        # Trace completeness: the harness records what it retrieved before the model ran.
        tools = {s.get("tool"): s for s in steps if s.get("type") == "retrieval"}
        if tools.get("get_brief", {}).get("campaign_id") != req.campaign_id:
            ev.fail("trace completeness: the trace does not show the brief for this campaign being retrieved")
        if set(tools.get("get_scopes", {}).get("scope_ids", [])) != {s["scope_id"] for s in pack["scopes"]}:
            ev.fail("trace completeness: the trace's scopes do not match the case's scopes")
        if tools.get("query_performance", {}).get("as_of") != req.as_of:
            ev.fail("trace completeness: performance was not queried at the request's as_of")
    # What the model was shown: the reference pack, and the pack under its grounded directives (recompute_plan
    # renders that one, so a snapshot a valid report override selects is shown there).
    rendered = render_pack(reference) + ("" if pack is reference else "\n" + render_pack(pack))
    extra = pack_ids(store, pack)
    cited = set()
    for r in refs:
        sid = str(r.get("source_id", ""))
        ok, why = resolve_source(store, req, sid)
        if not ok:
            ev.fail(f"citation {why}")
        elif sid not in (req.case_id, req.campaign_id, (reference["brief"] or {}).get("path")) and \
                not re.search(rf"(?<![\w-]){re.escape(sid)}(?!\w)", rendered):
            ev.warn(f"citation {sid} is a record the evidence pack never showed")
        if not _text(r.get("detail")).strip():
            ev.warn(f"citation {sid} has no detail")
        cited.add(sid)
    cells = {(c["ad_id"], c["scope_id"]): c for c in pack["cells"]}
    for a in allocations:
        cell = cells.get((a.get("ad_variant_id"), _scope_id(a)))
        if not cell:
            continue
        needed = [x["outcome"]["report_id"] for x in cell["deliveries"]] + [x["secondary"]["report_id"] for x in cell["deliveries"]]
        needed += [l["limit_id"] for l in cell["limits"] if l["state"] == "current"] + [cell["scope_id"]]
        missing = [n for n in needed if n and n not in cited]
        if missing:
            ev.fail(f"funded {cell['ad_id']} @ {cell['scope_id']} lacks citations for {missing}")
    inspected = {str((s.get("input") or {}).get("ad_id")) for s in steps
                 if s.get("type") == "tool" and s.get("tool") == "inspect_creative" and not s.get("is_error")}
    for c in creative:
        if trace is not None:
            check_visual(store, req, pack, c, inspected, ev)
        check_creative(store, req, pack, c, steps, agent_trace, inspected, ev)
    # Record IDs written in the text must be citable for the case (another case's record, or one reported after the
    # cutoff, is a leak).
    prose = [("the rationale", _text(row.get("rationale")))]
    for c in comparisons:
        label = c.get("comparison_id") or "proposed"
        prose += [(f"the {label} comparison's {k.replace('_', ' ')}", _text(c.get(k))) for k in ("finding", "decision_rule", "varied", "held_fixed")]
    for c in creative:
        prose += [(f"the creative recommendation's {k.replace('_', ' ')}", _text(c.get(k))) for k in ("element", "proposed_change", "reference", "reason")]
    prose += [(f"the detail of citation {r.get('source_id')}", _text(r.get("detail"))) for r in refs]
    for where, text in prose:
        for token in dict.fromkeys(RECORD_ID.findall(text)):
            why = prose_id_problem(store, req, extra, token)
            if why:
                ev.fail(f"{where} names {token}: {why}")

    # ---- reasoning ----------------------------------------------------------
    expected = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in decision_metrics(pack)}
    got = {}
    for m in metrics:
        if isinstance(m.get("ad_variant_id"), str) and isinstance(_scope_id(m), str):
            got[(m["ad_variant_id"], _scope_id(m))] = m
        else:
            rs.fail("decision metric entry lacks ad_variant_id or scope")
    for key, exp in expected.items():
        g = got.get(key)
        if g is None:
            rs.fail(f"no decision metric for {key[0]} @ {key[1]}")
            continue
        for part, fields in (("primary", ("value", "status")), ("secondary", ("value", "status", "meets_limit", "operator", "limit"))):
            block = g.get(part) if isinstance(g.get(part), dict) else {}
            for f in fields:
                a, b = block.get(f), exp[part][f]
                same = (abs(float(a) - float(b)) <= 0.011) if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                    and not isinstance(a, bool) and not isinstance(b, bool) else a == b
                if not same:
                    rs.fail(f"{key[0]} @ {key[1]} {part}.{f} is {a!r}, records give {b!r}")
    for key in got:
        if key not in expected:
            rs.warn(f"decision metric for {key[0]} @ {key[1]} is outside the eligible scopes")
    known = {c["comparison_id"]: c for c in pack["comparisons"]}
    amounts = [_num(a.get("allocation_usd")) for a in allocations]
    unallocated = req.budget_usd - sum(v for v in amounts if v is not None)
    for c in comparisons:
        status = c.get("status")
        for key in ("arms", "varied", "held_fixed"):
            if not _str_list(c.get(key)):
                rs.fail(f"{status} comparison lacks a string list for '{key}'")
        if status == "analyzed":
            rec = known.get(c["comparison_id"]) if isinstance(c.get("comparison_id"), str) else None
            if rec is None:
                rs.fail(f"analyzed comparison {c.get('comparison_id')!r} is not a completed test of this case")
                continue
            if sorted(_str_list(c.get("arms")) or []) != sorted(a["arm_id"] for a in rec["arms"]):
                rs.fail(f"{rec['comparison_id']} arms do not match the recorded arms")
            if not _text(c.get("finding")).strip():
                rs.fail(f"{rec['comparison_id']} has no finding")
            else:
                check_analyzed(store, req, c, rec, creative, inspected, cited, rs)
        elif status == "proposed":
            check_proposed(store, req, pack, c, unallocated, rs)
        else:
            rs.fail(f"comparison status {status!r} is not 'analyzed' or 'proposed'")
    check_deliverables(store, req, pack, comparisons, creative, rs)
    rationale = _text(row.get("rationale"))
    if not rationale.strip():
        rs.fail("rationale is empty")
    for amount in rationale_unallocated_mismatch(rationale, unallocated):
        rs.warn(f"the rationale says {money(amount)} is unallocated, but the plan leaves {money(clean(unallocated))}")
    texts = [("the rationale", rationale)] + [(f"the {c.get('comparison_id')} finding", _text(c.get("finding")))
                                              for c in comparisons if c.get("status") == "analyzed"]
    allowed =_record_values(store, req, pack, [{"allocation_usd": v} for v in amounts if v is not None], unallocated, cited)
    check_numbers(req, pack, texts, allowed, steps, rs, notes)

    # ---- decision -----------------------------------------------------------
    shaped = []
    for a, amount in zip(allocations, amounts):
        if isinstance(a.get("ad_variant_id"), str) and isinstance(_scope_id(a), str) and amount is not None:
            shaped.append({"ad_variant_id": a["ad_variant_id"], "scope": {"scope_id": _scope_id(a)}, "allocation_usd": amount})
        else:
            dc.fail(f"malformed allocation {_short(json.dumps(a, ensure_ascii=False), 160)}")
    for problem in check_allocations(req, pack, shaped):
        dc.fail(problem)
    stated = _num(row.get("unallocated_budget_usd"))
    if stated is None:
        dc.fail(f"unallocated_budget_usd {row.get('unallocated_budget_usd')!r} is not a number")
    elif abs(stated - unallocated) > EPS:
        dc.fail(f"unallocated_budget_usd is {row.get('unallocated_budget_usd')} but budget minus allocations is {clean(unallocated)}")

    def key(al: list[dict]) -> list[tuple]:
        return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in al)

    mine = key(shaped)
    if mine != key(reference["baseline"]["allocations"]):
        if ungrounded:
            dc.warn("booking differs from the reference booking (default rules plus the terms parsed from the request) and rests on "
                    "directives the records do not ground: " + "; ".join(ungrounded))
        elif used:
            if mine != key(pack["baseline"]["allocations"]):
                dc.warn("booking differs from the reference booking and from the booking under its own directives; check the "
                        "question for a stated rule")
            else:
                notes.append("booking differs from the reference booking, as the grounded directives above require")
        else:
            dc.warn("booking differs from the reference booking (default rules plus the terms parsed from the request) with no "
                    "directive recorded; check the question for a stated rule")
    elif ungrounded:
        notes.append("directives the records do not ground (no effect on the booking): " + "; ".join(ungrounded))
    # Families the records alone cannot settle: even a booking that matches the reference needs a person to confirm it.
    for flag in reference["auto_terms"]["flags"]:
        if flag.startswith(FLAG_TAGS):
            dc.warn(f"the records alone cannot settle this booking: {_short(flag)}")
        elif UNSETTLED.search(flag):
            dc.warn(f"the question states a rule the evaluator could not parse: {_short(flag)}")
        else:
            notes.append(f"parsed terms: {_short(flag)}")
    for tie in reference["baseline"].get("ties", []):
        dc.warn(f"tie broken by ID order only ({' vs '.join(tie['cells'])}); the creative requirement must decide it")
    if (trace or {}).get("mode") == "agent_fallback" and not stale:
        dc.warn(f"agent did not produce an accepted plan ({trace.get('fallback_reason') or trace.get('note')}); deterministic baseline was booked")
    result = _result(req, ev, rs, dc, trace, notes)
    if stale:
        result["mode"] = STALE_MODE
    return result


def _result(req: Request, ev: Stage, rs: Stage, dc: Stage, trace: dict | None, notes: list[str]) -> dict:
    stages = {"evidence": ev, "reasoning": rs, "decision": dc}
    verdicts = [s.verdict for s in stages.values()]
    overall = FAIL if FAIL in verdicts else (REVIEW if REVIEW in verdicts else PASS)
    reasons = [f"{name}: {m}" for name, s in stages.items() for m in s.fails] + \
              [f"{name} (review): {m}" for name, s in stages.items() for m in s.warns]
    steps = []
    for s in (trace or {}).get("steps") or []:
        if isinstance(s, dict) and s.get("type") in ("retrieval", "engine", "tool"):
            steps.append(str(s.get("tool")))
    compact, last = [], None
    for name in steps:
        if name == last:
            compact[-1][1] += 1
        else:
            compact.append([name, 1])
        last = name
    return {"case_id": req.case_id, "verdict": overall, "evidence": ev.verdict, "reasoning": rs.verdict, "decision": dc.verdict,
            "reasons": reasons, "notes": notes, "mode": (trace or {}).get("mode", "no trace"),
            "steps": " > ".join(n if c == 1 else f"{n} x{c}" for n, c in compact)}


# ---- optional model review ----------------------------------------------------

JUDGE_SYSTEM = """You review one campaign budget plan against the evidence it was built from. The numeric constraints (caps, budget, metric values) were already checked in code. Your job is the part code cannot check:

1. Did the plan follow every instruction in the question, including account notes, stated formulas, rounding rules and conditions?
2. Do the comparison findings and creative claims follow from the evidence? Is credit given to a single element only when the test isolated it?
3. Does the rationale state anything the evidence does not support, or anything reported after the cutoff?

Be strict about facts and lenient about style. Call record_review once."""

JUDGE_TOOL = {
    "name": "record_review",
    "description": "Record the review of this plan.",
    "input_schema": {"type": "object", "properties": {
        "evidence": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "reasoning": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "decision": {"type": "string", "enum": ["pass", "concern", "fail"]},
        "issues": {"type": "array", "items": {"type": "string"}, "description": "Specific problems, each one sentence. Empty when there are none."}},
        "required": ["evidence", "reasoning", "decision", "issues"]},
}


def judge_cases(store: Store, cases: list[Request], rows: dict[str, dict], workers: int) -> tuple[dict[str, dict], dict]:
    from concurrent.futures import ThreadPoolExecutor
    from adplan.backends import default_effort, default_model, error_classes, make_backend, resolve_provider
    provider = resolve_provider()
    model = default_model(provider, judge=True)
    effort = default_effort(provider)          # medium on OpenAI and Anthropic; on Adaption only with ADPLAN_EFFORT
    backend = make_backend(provider)
    fatal_errors, soft_errors = error_classes()
    usage = new_usage()

    def one(req: Request):
        row = rows.get(req.case_id)
        if row is None:
            return req.case_id, None, None
        plan = {}
        for k, v in row.items():
            if k == "evidence_refs_json":
                continue
            try:
                plan[k] = json.loads(v) if k.endswith("_json") else v
            except (json.JSONDecodeError, TypeError):
                plan[k] = v
        content = (f"Request {req.case_id}: objective {req.objective}, budget ${req.budget_usd:g}, as_of {req.as_of}, deadline {req.decision_deadline}, "
                   f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%\nQuestion: {req.question}\n\n"
                   f"# Evidence\n{render_pack(build_pack(store, req))}\n\n# Plan\n{json.dumps(plan, ensure_ascii=False, indent=1)}")
        try:
            resp = backend.create(system=JUDGE_SYSTEM, tools=[JUDGE_TOOL], messages=[{"role": "user", "content": content}],
                                  model=model, max_tokens=4000, effort=effort)
        except fatal_errors + soft_errors as exc:
            return req.case_id, {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}, None
        review = next((b.input for b in resp.content if b.type == "tool_use" and b.name == "record_review"), None)
        return req.case_id, review if isinstance(review, dict) else {"error": "no review recorded"}, resp.usage

    reviews = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for case_id, review, u in pool.map(one, cases):
            if review is not None:
                reviews[case_id] = review
            if u is not None:
                reported = getattr(u, "cost", None)
                add_usage(usage, {"calls": 1, **{k: int(getattr(u, k, 0) or 0) for k in TOKEN_KEYS},
                                  **({"reported_cost_usd": float(reported)} if _num(reported) is not None else {})})
    return reviews, {(provider, model): usage}


# ---- usage and cost ------------------------------------------------------------------------------------------


def normalized_model(model: str) -> str:
    """A served model ID without a provider prefix ("anthropic/", "us.anthropic.") or a date or version suffix
    ("-20261201", "@2026-12-01", "-v1:0")."""
    m = str(model or "").strip().lower()
    m = m.rsplit("/", 1)[-1]
    m = re.sub(r"^(?:[a-z]{2}\.)?anthropic\.", "", m)
    m = re.sub(r"(?:@[\w.-]+|:\d+)$", "", m)
    m = re.sub(r"-v\d+$", "", m)
    m = re.sub(r"-(?:\d{8}|\d{4}-\d{2}-\d{2})$", "", m)
    return m


def price_for(model: str) -> tuple[str | None, tuple | None]:
    """(the price key used, its per-million prices), or (None, None) when the model is unpriced. Exact key first,
    then the longest key the normalized ID equals or starts with (followed by "-"), then ADPLAN_PRICE_*."""
    if model in PRICES:
        return model, PRICES[model]
    name = normalized_model(model)

    def matches(key: str) -> bool:
        # A suffix that starts with a digit is another version ("claude-opus-5-6" is not "claude-opus-5").
        key = key.lower()
        return name == key or (name.startswith(key + "-") and not name[len(key) + 1:][:1].isdigit())

    keys = sorted((k for k in PRICES if matches(k)), key=len, reverse=True)
    if keys:
        return keys[0], PRICES[keys[0]]
    if os.environ.get("ADPLAN_PRICE_INPUT") and os.environ.get("ADPLAN_PRICE_OUTPUT"):
        p_in, p_out = float(os.environ["ADPLAN_PRICE_INPUT"]), float(os.environ["ADPLAN_PRICE_OUTPUT"])
        return ENV_PRICE_KEY, (p_in, p_out, float(os.environ.get("ADPLAN_PRICE_CACHED") or p_in), p_in)
    return None, None


def new_usage() -> dict:
    return {"calls": 0, **{k: 0 for k in TOKEN_KEYS}, "reported_cost_usd": 0.0, "reported_calls": 0,
            "unreported": {k: 0 for k in TOKEN_KEYS}}


def add_usage(total: dict, usage: dict, unreported: dict | None = None) -> None:
    """Add one call's usage (or one earlier attempt's totals) to `total`. A call whose usage carries reported_cost_usd
    was priced by the provider; the tokens of every other call are kept apart under "unreported" and priced from the
    table. `unreported`, when given, is that split for a multi-call total."""
    usage = usage if isinstance(usage, dict) else {}
    tokens = {k: int(_num(usage.get(k)) or 0) for k in TOKEN_KEYS}
    total["calls"] += int(_num(usage.get("calls")) or 0)
    for k in TOKEN_KEYS:
        total[k] += tokens[k]
    reported = _num(usage.get("reported_cost_usd"))
    if reported is not None:
        total["reported_cost_usd"] += reported
        total["reported_calls"] += int(_num(usage.get("calls")) or 0)
    if unreported is None:
        unreported = {k: 0 for k in TOKEN_KEYS} if reported is not None else tokens
    for k in TOKEN_KEYS:
        total["unreported"][k] += int(_num(unreported.get(k)) or 0)


def cost(model: str, u: dict) -> float | None:
    """Reported cost plus the table price of the tokens no provider cost covers. None when such tokens exist and the
    model has no price."""
    reported = float(u.get("reported_cost_usd") or 0.0)
    unreported = u.get("unreported")
    if unreported is None:        # a total from an older report: the reported cost, if any, covers every call
        unreported = {k: 0 for k in TOKEN_KEYS} if reported else {k: u.get(k, 0) for k in TOKEN_KEYS}
    if not any(unreported.get(k, 0) for k in TOKEN_KEYS):
        return reported
    _, price = price_for(model)
    if price is None:
        return None
    p_in, p_out, p_read, p_write = price
    return reported + (unreported.get("input_tokens", 0) * p_in + unreported.get("output_tokens", 0) * p_out
                       + unreported.get("cache_read_input_tokens", 0) * p_read
                       + unreported.get("cache_creation_input_tokens", 0) * p_write) / 1_000_000


def usage_from_traces(traces: dict[str, dict]) -> dict[tuple, dict]:
    """Token totals keyed by (provider, model actually served), including the earlier attempts a --resume rerun
    replaced. Pass only the traces whose row is in the output (row_matches)."""
    by_model: dict[tuple, dict] = {}
    for t in traces.values():
        if not isinstance(t, dict):
            continue
        for step in t.get("steps") or []:
            if isinstance(step, dict) and step.get("type") == "model":
                key = (t.get("provider") or "anthropic", step.get("served_by") or t.get("model") or "unknown")
                add_usage(by_model.setdefault(key, new_usage()), step.get("usage") or {})
        # Earlier attempts at the same case that a --resume rerun replaced were paid for too.
        for attempt in t.get("previous_attempts") or []:
            if isinstance(attempt, dict):
                key = (attempt.get("provider") or t.get("provider") or "anthropic", attempt.get("served_by") or attempt.get("model") or "unknown")
                split = attempt.get("unreported_usage")
                add_usage(by_model.setdefault(key, new_usage()), attempt.get("usage") or {}, split if isinstance(split, dict) else None)
    return by_model


def write_usage_report(path: Path, n_requests: int, agent_usage: dict, judge_usage: dict, modes: dict,
                       header: list[str] | None = None) -> list[str]:
    """Write usage_report.md. Returns the models whose cost could not be priced (the totals then say incomplete)."""
    lines = ["# Token usage and cost", "",
             f"Requests in the run: {n_requests}. Plans by mode: " + (", ".join(f"{k} {v}" for k, v in sorted(modes.items())) or "none") + ".",
             *(header or []),
             "Counts come from the API usage fields recorded in each case trace whose row is in the output, including earlier "
             "attempts a resumed run replaced. Cost is the provider-reported cost for the calls that returned one, plus tokens "
             "times the per-million-token prices in `evaluation/main.py` (`PRICES`) for the calls that did not; the price key "
             "used is shown per model. Adaption publishes its prices in credits; they are shown here as USD on the assumption of "
             "one credit per dollar. Cached input tokens are counted separately from input tokens.", ""]
    unpriced: list[str] = []

    def table(title: str, usage: dict) -> tuple[int, float]:
        lines.extend([f"## {title}", ""])
        if not usage:
            lines.extend(["No model calls.", ""])
            return 0, 0.0
        lines.extend(["| Provider | Model | Price key | Calls | Input tokens | Cache write tokens | Cache read tokens | Output tokens | Total tokens | Est. cost (USD) |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        tokens, dollars = 0, 0.0
        from adplan.backends import PROVIDERS
        for (provider, model), u in sorted(usage.items()):
            total = sum(u.get(k, 0) for k in TOKEN_KEYS)
            c = cost(model, u)
            price_key, _ = price_for(model)
            if u.get("reported_calls"):
                price_key = f"{price_key or 'none'}; provider cost on {u['reported_calls']} of {u['calls']} calls"
            tokens += total
            if c is None:
                unpriced.append(model)
            else:
                dollars += c
            lines.append(f"| {PROVIDERS.get(provider, {}).get('label', provider)} | {model} | {price_key or 'unpriced'} | {u['calls']} | "
                         f"{u['input_tokens']:,} | {u['cache_creation_input_tokens']:,} | {u['cache_read_input_tokens']:,} | "
                         f"{u['output_tokens']:,} | {total:,} | {'n/a' if c is None else f'{c:.2f}'} |")
        lines.append("")
        return tokens, dollars

    t1, c1 = table("Agent run (produced output.csv)", agent_usage)
    t2, c2 = table("Evaluator model review", judge_usage)
    n = max(1, n_requests)
    calls = sum(u["calls"] for u in list(agent_usage.values()) + list(judge_usage.values()))
    mark = f" (incomplete: unpriced {', '.join(sorted(set(unpriced)))})" if unpriced else ""
    lines.extend(["## Totals", "",
                  "| | Agent run | Evaluator review | Overall |", "| --- | ---: | ---: | ---: |",
                  f"| Model calls | {sum(u['calls'] for u in agent_usage.values())} | {sum(u['calls'] for u in judge_usage.values())} | {calls} |",
                  f"| Total tokens | {t1:,} | {t2:,} | {t1 + t2:,} |",
                  f"| Average tokens per request | {t1 / n:,.0f} | {t2 / n:,.0f} | {(t1 + t2) / n:,.0f} |",
                  f"| Estimated cost (USD) | {c1:.2f} | {c2:.2f} | {c1 + c2:.2f}{mark} |",
                  f"| Estimated cost per request (USD) | {c1 / n:.4f} | {c2 / n:.4f} | {(c1 + c2) / n:.4f}{mark} |", ""])
    if unpriced:
        lines.extend([f"The totals leave out {', '.join(sorted(set(unpriced)))}, which has no price in `PRICES`. Set "
                      "ADPLAN_PRICE_INPUT and ADPLAN_PRICE_OUTPUT (USD per million tokens) and rerun the evaluator.", ""])
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return sorted(set(unpriced))


# ---- reports -----------------------------------------------------------------


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def write_evaluation(path: Path, results: list[dict], reviews: dict, header: list[str]) -> None:
    counts = {v: sum(r["verdict"] == v for r in results) for v in (PASS, REVIEW, FAIL)}
    lines = ["# Evaluation", ""] + header + ["",
             "## Method", "",
             "Each case is re-derived from the dataset by `evaluation/main.py`, independent of the numbers the agent wrote. The "
             "reference booking is the default rules plus the terms parsed from the request; the agent's own directives are "
             "checked against the question and the records before any of them is replayed. Checks that read wording give "
             "`REVIEW` at most.", "",
             "- **Evidence.** The trace must have produced this exact row (otherwise it is stale). Every cited ID must exist, "
             "belong to the case, be reported by the cutoff and appear in the evidence pack. Each funded placement must cite its "
             "outcome report, secondary report, scope and the limit in force. A record ID in the text (rationale, findings, "
             "decision rules, creative fields, citation details) must be citable for the case. Creative recommendations must "
             "name an ad of the campaign, a resolvable source, timestamps inside the video and inside a window the trace inspected, "
             "and copy the ad actually carries. The brief, scope and cutoff steps recorded by the harness are trace completeness "
             "checks, not evidence of what the model did.",
             "- **Reasoning.** Primary and secondary metrics are recomputed from the selected snapshots (under grounded directives "
             "only) and compared field by field. Completed comparisons must use the recorded ID and arms, give each confirmed "
             "arm's primary and secondary figures, not contradict the recorded limit verdicts or the cheaper arm, and not credit "
             "one element when the catalog shows the arms differ in several. Proposed tests need arms, varied and held-fixed "
             "items and a decision rule on the secondary limit; their cost and deadline fields must match the price and timing "
             "the request states. The plan must deliver what the question asks for (a proposed test, a creative reference, the "
             "completed comparisons), and numbers in the prose should trace to the records.",
             "- **Decision.** Allocations must sit in eligible scopes with delivery evidence, be backed by a confirmed outcome and a "
             "secondary metric that meets the limit, and stay within the cell cap, scope cap, any shared cap, block or fixed option, "
             "and the budget. Unallocated must equal budget minus allocations. Directives that raise a cap, swap in an "
             "operational or superseded snapshot, or contradict a parsed term fail. A booking that differs from the reference "
             "is flagged for review unless every directive behind it is grounded, and cases the records alone cannot settle "
             "(a tie broken by ID order, a creative check, unreadable fixed options, an address check) are always flagged.", "",
             "Verdicts: `PASS` (all checks hold), `REVIEW` (no hard failure, but something a person should confirm), `FAIL` (a hard check failed).", "",
             "## Summary", "",
             f"| Verdict | Cases |", "| --- | ---: |"] + [f"| {v} | {counts[v]} |" for v in (PASS, REVIEW, FAIL)] + [""]
    lines += ["| Stage | PASS | REVIEW | FAIL |", "| --- | ---: | ---: | ---: |"]
    for stage in ("evidence", "reasoning", "decision"):
        lines.append(f"| {stage} | " + " | ".join(str(sum(r[stage] == v for r in results)) for v in (PASS, REVIEW, FAIL)) + " |")
    if reviews:
        flagged = sum(1 for r in reviews.values() if "fail" in (r.get("evidence"), r.get("reasoning"), r.get("decision")))
        lines += ["", f"Model review ran on {len(reviews)} cases and marked {flagged} with at least one `fail`. Its notes are in the last column."]
    lines += ["", "## Verdict per case", "",
              "| case_id | verdict | evidence | reasoning | decision | reason | relevant steps | model review |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        reason = "; ".join(r["reasons"] + r["notes"]) or "All checks hold."
        review = reviews.get(r["case_id"])
        if review is None:
            review_text = ""
        elif "error" in review:
            review_text = review["error"]
        else:
            review_text = f"{review['evidence']}/{review['reasoning']}/{review['decision']}" + (": " + " ".join(review["issues"]) if review.get("issues") else "")
        lines.append(f"| {r['case_id']} | {r['verdict']} | {r['evidence']} | {r['reasoning']} | {r['decision']} | {_cell(reason)} | "
                     f"{_cell(r['steps']) or 'none'} ({r['mode']}) | {_cell(review_text)} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", action="store_true", help="evaluate the sample run and compare it with the worked plans")
    p.add_argument("--output", type=Path, help="generated CSV to evaluate")
    p.add_argument("--traces", type=Path, help="directory of per-case traces")
    p.add_argument("--judge", action="store_true", help="also review each plan with a model (costs tokens)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report-dir", type=Path, help="where to write evaluation.md and usage_report.md")
    args = p.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
    except ImportError:
        pass

    try:
        store = Store()
    except DatasetError as exc:
        print(exc, file=sys.stderr)
        return 2
    cases = store.samples if args.samples else store.scored
    output = args.output or (REPO_ROOT / ("output.samples.csv" if args.samples else "output.csv"))
    traces_dir = args.traces or (CODE_DIR / ("traces-dev" if args.samples else "traces"))
    report_dir = args.report_dir or (traces_dir if args.samples else EVAL_DIR)
    if not output.exists():
        print(f"{output} not found. Run code/main.py first.", file=sys.stderr)
        return 2

    with open(output, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header_ok = reader.fieldnames == OUTPUT_COLUMNS
        rows_list = list(reader)
    rows = {r.get("case_id"): r for r in rows_list}
    traces, trace_errors = load_traces(cases, traces_dir)
    matching = {cid for cid, t in traces.items() if row_matches(t, rows.get(cid))}

    results = [evaluate_case(store, req, rows.get(req.case_id), traces.get(req.case_id), trace_errors.get(req.case_id)) for req in cases]
    reviews, judge_usage = ({}, {})
    if args.judge:
        reviews, judge_usage = judge_cases(store, cases, rows, args.workers)

    case_ids = {r.case_id for r in cases}
    raw = output.read_bytes()
    stale = sorted((set(traces) & set(rows)) - matching, key=_id_key)
    matching_line = (f"- Trace rows matching output: {len(matching)} of {len(cases)}."
                     + (f" Stale (trace row differs from the output row): {len(stale)} ({', '.join(stale[:10])})." if stale else ""))
    header = [
        f"- Output file: `{output.name}`, {len(rows_list)} data rows for {len(cases)} requests.",
        f"- Header matches the contract: {'yes' if header_ok else 'NO'}. Duplicate case IDs: {len(rows_list) - len(rows)}. "
        f"Missing: {len(case_ids - set(rows))}. Unexpected: {len(set(rows) - case_ids)}. Line endings: {'CRLF found' if b'\r\n' in raw else 'LF'}.",
        f"- Traces found: {len(traces)} of {len(cases)}." + (f" Unreadable: {len(trace_errors)} ({', '.join(sorted(trace_errors)[:10])})."
                                                             if trace_errors else ""),
        matching_line,
    ]
    if args.samples:
        import importlib.util
        spec = importlib.util.spec_from_file_location("adplan_sample_check", EVAL_DIR / "sample_check.py")
        sample_check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sample_check)
        compare = sample_check.compare
        with open(store.dataset / "sample_output.csv", encoding="utf-8", newline="") as fh:
            expected = {r["case_id"]: r for r in csv.DictReader(fh)}
        matched = sum(1 for cid, exp in expected.items() if cid in rows and not compare(exp, rows[cid]))
        header.append(f"- Worked samples: {matched} of {len(expected)} match on allocations, unallocated budget and decision metrics.")

    report_dir.mkdir(parents=True, exist_ok=True)
    write_evaluation(report_dir / "evaluation.md", results, reviews, header)
    modes: dict[str, int] = {}
    for cid, t in traces.items():
        mode = t.get("mode", "unknown") if cid in matching else STALE_MODE
        modes[mode] = modes.get(mode, 0) + 1
    unpriced = write_usage_report(report_dir / "usage_report.md", len(cases), usage_from_traces({cid: traces[cid] for cid in matching}),
                                  judge_usage, modes, [matching_line.lstrip("- ")])
    counts = {v: sum(r["verdict"] == v for r in results) for v in (PASS, REVIEW, FAIL)}
    print(f"{counts[PASS]} PASS, {counts[REVIEW]} REVIEW, {counts[FAIL]} FAIL -> {report_dir / 'evaluation.md'}")
    if unpriced:
        print(f"Usage report is incomplete: no price for {', '.join(unpriced)}. Set ADPLAN_PRICE_INPUT and ADPLAN_PRICE_OUTPUT.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1:]))
