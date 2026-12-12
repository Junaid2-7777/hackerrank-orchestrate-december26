"""Terms the request states in words: rules written into the question or into a limit in force.

`auto_directives` reads the templated ones into the same `Directives` the model can send. `evidence.build_pack`
merges them with the model's directives, so the metric table, the baseline booking, the verifier, the offline
fallback and the evaluator's reference all apply them whether or not the model repeats them.

Parsed today:

- a shared cap on two ads, keeping the amount in force at the cutoff (latest effective date on or before as_of)
- per-ad contribution terms published in the question, when they are effective by the cutoff
- a contribution per qualifying order written into a limit in force
- creative requirements: a limit in force marked as a cross-check decoy, the question's placement approval
  (matched against the catalog copy, CTA and file names), and three checks of a signed trafficking handoff
  (maximum slot length against the played segments, body-copy script, PDF edition); a handoff no check settles,
  and a creative that must run uncropped, become flags for the model
- indivisible blocks (`is_block_limit`, `single_block_requested`, used by the engine)
- fixed booking options that cannot be prorated
- the worst case of a fixed audit cohort as a projected secondary

`test_terms` reads the price and timing of a proposed test (per-arm media, one-time fees, slot prices, the
sample each arm needs, the daily rate, review days, the start date and the date the result is needed by).
`verify.normalize_comparisons` uses them to set the cost and feasibility fields of a proposed comparison.

`requested_deliverables` reads whether the question asks for a proposed test (for the agent's checklist and its
one completeness nudge), and `stated_unit_values` / `says_subtract_incentive` ground the unit values and the
incentive setting a model sends (verify.validate_directives).

Each regex matches one dataset template and nothing else; text it does not match is left to the model.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
import re
from dataclasses import dataclass, field

from .data import Request, Store, _id_key
from .engine import Directives, build_cells, limit_states
from .metrics import clean, meets, secondary_state

SHARED_CAP_COVERS = re.compile(r"The shared cap covers (ad_\d+) and (ad_\d+) together")
SHARED_CAP_DATED = re.compile(r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$([\d,]+(?:\.\d+)?)")
QUESTION_UNIT_VALUES = re.compile(r"published and effective on (\d{4}-\d{2}-\d{2}) are \$([\d.,]+) per qualifying unit "
                                  r"for (ad_\w+) and \$([\d.,]+) for (ad_\w+)")
ALREADY_NET = "already reflect"
LIMIT_CONTRIBUTION = re.compile(r"Contribution is \$(\d+(?:\.\d+)?) per qualifying (?:order|unit)")
BEFORE_INCENTIVE = "before the per-order incentive"

# Creative requirements.
CROSS_CHECK = "Cross-check this unit against the same placement sign-off"
PLACEMENT_APPROVAL = re.compile(r"Placement approval requires the shipped creative to use (.+?)\.")
PLACEMENT_STOPWORDS = frozenset("the a and with use creative copy wording visual message still video explainer".split())
HANDOFF = "Signed trafficking handoff for both trial variants"
HANDOFF_REQUIREMENT = re.compile(re.escape(HANDOFF) + r" in this placement\. (.+?)(?: The approved package\b|$)")
MAX_SLOT_SECONDS = re.compile(r"maximum (\d+)-second")
BODY_COPY_SCRIPT = re.compile(r"\b(Telugu|English) body copy\b")
TELUGU = re.compile("[\u0c00-\u0c7f]")  # the Telugu block, U+0C00 to U+0C7F
GENERAL_EDITION = re.compile(r"general edition|no [\"“]for Financial Services[\"”]", re.I)
FINSERV_EDITION = re.compile(r"financial-services PDF", re.I)
RUN_IN_FULL = "must run in full"
NO_ALTERNATE_ART = "No alternate artwork, crop"
# Tags that start a flag which carries its own label; other flags render as "CHECK: ...".
FLAG_TAGS = ("CREATIVE CHECK REQUIRED:", "ADDRESS CHECK:", "FIXED OPTIONS CHECK:")

# Indivisible blocks.
BLOCK_LIMIT = re.compile(r"indivisible booking .*?\$(\d+(?:\.\d+)?) total|No partial placement")
SINGLE_BLOCK_QUESTION = re.compile(r"at most one (?:complete )?block", re.I)

# Fixed booking options.
FIXED_OPTIONS = "fixed booking options"
NOT_PRORATED = "cannot be prorated"
OPTION_COUNT = re.compile(r"offers (\w+) fixed booking options")
STANDALONE_OPTION = re.compile(r"(?:^|(?<=\. ))([A-Z][^.:]*?): spend \$(\d+(?:\.\d+)?) on (ad_\d+) in ([A-Z][^.]*?) for (\d+) "
                               r"qualifying \w+ from (\d+) \w+ with (\d+) expected \w+\.")
BUNDLE_OPTION = re.compile(r"(?:^|(?<=\. ))([A-Z][^.:]*?): spend \$(\d+(?:\.\d+)?) on ([A-Z][^.]*?) (ad_\d+) for (\d+) qualifying \w+ "
                           r"and \$(\d+(?:\.\d+)?) on ([A-Z][^.]*?) (ad_\d+) for (\d+)\.")
BUNDLE_SECONDARY = re.compile(r"The bundle projects (\d+) \w+ from (\d+) ([A-Z][^.]*?) \w+ and (\d+) from (\d+) ([A-Z][^.]*?) \w+\.")
MARKET_CAP = re.compile(r"(\d+(?:\.\d+)?)% \w+ cap in every funded market")

# Worst case of a fixed audit cohort.
FIXED_COHORT = re.compile(r"fixed (\d+)-\w+ cohort: (\w+) have been adjudicated and (\w+) are unresolved")
COHORT_AT_MOST_ONE = re.compile(r"each unresolved \w+ can add at most one \w+ and that the denominator stays (\d+)")
COHORT_RECORDED = re.compile(r"records (\w+) \w+ among the (\w+) adjudicated")
WORST_CASE = "worst-case rate"

NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}

# Test pricing and timing. In the question: "at least $27 of media per arm plus a one-time $6 setup fee",
# "$25 of media for each arm", "the $25-per-arm minimum". In a limit in force: "$22 for each arm and the experiment
# readout setup is $6 once", "Media is $23 per arm with no setup charge", or named slots ("Standard costs $28 total,
# needs 24 assigned users per arm, has 30 available per arm in total, and delivers 12 per arm per day").
QUESTION_TEST_PRICE = re.compile(r"\$(\d+(?:\.\d+)?) of media (?:per|for each) arm(?: plus a one-time \$(\d+(?:\.\d+)?) setup fee)?")
QUESTION_PER_ARM = re.compile(r"\$(\d+(?:\.\d+)?)-per-arm\b")
LIMIT_PER_ARM = re.compile(r"\$(\d+(?:\.\d+)?) (?:for each arm|per arm)\b")
LIMIT_FEE_ONCE = re.compile(r"\$(\d+(?:\.\d+)?) once\b")
SLOT_PRICE = re.compile(r"^(\w+) costs \$(\d+(?:\.\d+)?) total\b")
TEST_NEEDED = re.compile(r"\b(?:must book|takes|needs) (\d+)\b")
TEST_AVAILABLE = re.compile(r"\b(\d+) (?:available|approved unique users) per arm\b")
TEST_PER_DAY = re.compile(r"\b(\d+) assigned per arm per day|\b(?:assign|delivers|deliver) (\d+) per arm (?:per|each) day")
TEST_REVIEW_DAYS = re.compile(r"\b[Aa]llow (\w+) (?:more )?days? after delivery")
MONTH_NAMES = ("January February March April May June July August September October November December").split()
_MONTH = "(?:" + "|".join(MONTH_NAMES) + ")"
MONTH_DAY = re.compile(r"\b(" + "|".join(MONTH_NAMES) + r") (\d{1,2})\b")
TEST_START = re.compile(rf"\btest slot is ({_MONTH} \d{{1,2}})\b|\bStart ({_MONTH} \d{{1,2}})\b"
                        r"|\bclearance for the new \w+ begins (\d{4}-\d{2}-\d{2})\b")


# A proposed test the question asks for: an imperative at the start of a clause ("Propose one follow-up A/B test",
# "Then sketch the two-arm verification-message test", "specify a follow-up that can isolate the framing claim")
# that mentions a test. On the 37 samples this finds exactly the 7 rows with a proposed comparison.
ASK_VERB = re.compile(r"(?:^|\bthen\s+|\band\s+|[,;:]\s+)(?:propose|design|recommend|draft|sketch|specify|suggest|write)\b(.*)", re.I)
ASK_TOPIC = re.compile(r"(?<!if we )\b(?:tests?|testable|comparison|experiment|follow-up|a/b)\b", re.I)
ASK_CONDITIONAL = re.compile(r"\bonly if\b|\bif needed\b|\bif it addresses\b", re.I)
DRAFT_QUESTION = re.compile(r"^the draft creative question is", re.I)
SENTENCE_BREAK = re.compile(r"(?<=[.?!])\s+(?=[A-Z\"“'])")

# Unit values a model may send: the "$N" figures of an ad's limit in force (not a block or reservation price), and
# the "$N" figures of the question whose nearest following ad ID is that ad ("$22 ... for ad_09 and $25 for ad_11").
DOLLAR = re.compile(r"\$(\d[\d,]*(?:\.\d+)?)")
PRICE_NOT_VALUE = re.compile(r"\$(\d[\d,]*(?:\.\d+)?) total\b|full \$(\d[\d,]*(?:\.\d+)?) booking")
AD_TOKEN = re.compile(r"\bad_\d+\b")
# Wording that says the per-outcome incentive is to be subtracted from a stated value.
SUBTRACT_WORDING = re.compile(r"\bsubtract(?:s|ing)? the (?:per-\w+ )?incentive|\bbefore (?:the )?(?:per-\w+ )?incentives?\b", re.I)


def _amount(text: str) -> float:
    return float(text.rstrip(".,").replace(",", ""))


def _usd(value: float) -> str:
    """Dollars as evidence.money writes them ($110, $9.20), without importing evidence, which imports this module."""
    v = clean(value)
    return f"${v:,}" if isinstance(v, int) else f"${v:,.2f}"


@dataclass
class AutoTerms:
    """Directives parsed from the request, plus what was parsed and anything that could not be applied."""

    directives: Directives = field(default_factory=Directives)
    sets_subtract_incentive: bool = False      # the subtract_incentive in `directives` was stated, not defaulted
    terms: list[dict] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The pack's `auto_terms`: only the fields a term set, the parsed terms and the flags. JSON-safe."""
        dv = self.directives
        directives = {k: v for k, v in (("unit_values", dv.unit_values), ("shared_caps", dv.shared_caps),
                                        ("exclude", dv.exclude), ("secondary_overrides", dv.secondary_overrides),
                                        ("fixed_options", dv.fixed_options)) if v}
        if self.sets_subtract_incentive:
            directives["subtract_incentive"] = dv.subtract_incentive
        return {"directives": directives, "terms": self.terms, "flags": self.flags}


def _shared_cap(req: Request, auto: AutoTerms) -> None:
    covers = SHARED_CAP_COVERS.search(req.question)
    if not covers:
        return
    ad_ids = list(covers.groups())
    dated = sorted((d, _amount(a)) for d, a in SHARED_CAP_DATED.findall(req.question))
    in_force = [x for x in dated if x[0] <= req.as_of]
    if not in_force:
        auto.flags.append(f"The question names a shared cap for {' and '.join(ad_ids)} but no amount in force at the cutoff "
                          "could be read from it; read the question for the cap.")
        return
    effective_on, cap = in_force[-1]
    auto.directives.shared_caps.append({"ad_ids": ad_ids, "cap_usd": cap,
                                        "reason": f"shared cap in force at the cutoff, effective {effective_on} (question)"})
    auto.terms.append({"kind": "shared_cap", "ad_ids": ad_ids, "cap_usd": cap, "effective_on": effective_on,
                       "superseded": [{"cap_usd": a, "effective_on": d} for d, a in in_force[:-1]],
                       "not_yet_in_force": [{"cap_usd": a, "effective_on": d} for d, a in dated if d > req.as_of],
                       "source_id": req.case_id})


def _question_unit_values(req: Request, auto: AutoTerms, subtract: list[tuple[bool, str]]) -> None:
    m = QUESTION_UNIT_VALUES.search(req.question)
    if not m:
        return
    effective_on, first, ad_first, second, ad_second = m.groups()
    if effective_on > req.as_of:
        auto.flags.append(f"The question's contribution terms for {ad_first} and {ad_second} take effect on {effective_on}, "
                          "after the cutoff, so they are not applied.")
        return
    values = {ad_first: _amount(first), ad_second: _amount(second)}
    auto.directives.unit_values.update(values)
    net = ALREADY_NET in req.question
    if net:
        subtract.append((False, "the question says the amounts already reflect returns and credits"))
    auto.terms.append({"kind": "unit_values", "unit_values": values, "effective_on": effective_on,
                       "already_net": net, "source_id": req.case_id})


def _limit_contributions(store: Store, req: Request, auto: AutoTerms, subtract: list[tuple[bool, str]]) -> None:
    found: dict[str, list[dict]] = {}
    for scope in store.case_scopes(req.case_id):
        sid = scope["scope_id"]
        for ad_id in sorted({l["ad_id"] for l in store.limits_by_scope.get(sid, [])}, key=_id_key):
            for lim in limit_states(store, req, sid, ad_id):
                m = LIMIT_CONTRIBUTION.search(lim["reason"] or "") if lim["state"] == "current" else None
                if m:
                    found.setdefault(ad_id, []).append({"kind": "limit_contribution", "ad_id": ad_id, "scope_id": sid,
                                                        "unit_value": _amount(m.group(1)), "source_id": lim["limit_id"],
                                                        "before_incentive": BEFORE_INCENTIVE in lim["reason"]})
    for ad_id in sorted(found, key=_id_key):
        entries = found[ad_id]
        values = {e["unit_value"] for e in entries}
        sources = ", ".join(e["source_id"] for e in entries)
        if len(values) > 1:
            auto.flags.append(f"Limits in force give {ad_id} different contributions ({sources}); none is applied.")
            continue
        value = values.pop()
        if ad_id in auto.directives.unit_values:
            if auto.directives.unit_values[ad_id] != value:
                auto.flags.append(f"{sources} gives {ad_id} a contribution of {_usd(value)}, which differs from the question's "
                                  f"{_usd(auto.directives.unit_values[ad_id])}; the question's term is applied.")
            continue
        auto.directives.unit_values[ad_id] = value
        auto.terms.extend(entries)
        if any(e["before_incentive"] for e in entries):
            subtract.append((True, f"{sources} states the contribution before the per-order incentive"))


def _whole(text: str) -> int | None:
    """A count written as digits or as a word up to twelve."""
    t = text.strip().lower()
    return int(t) if t.isdigit() else NUMBER_WORDS.get(t)


def _label(ad_id: str, scope_id: str) -> str:
    return f"{ad_id}@{scope_id}"


def _current_limits(store: Store, req: Request) -> list[dict]:
    """Every limit in force at the cutoff in the case's scopes, in scope and ad order."""
    out = []
    for scope in store.case_scopes(req.case_id):
        sid = scope["scope_id"]
        for ad_id in sorted({l["ad_id"] for l in store.limits_by_scope.get(sid, [])}, key=_id_key):
            out += [l for l in limit_states(store, req, sid, ad_id) if l["state"] == "current"]
    return out


def _exclude(auto: AutoTerms, ad_id: str, scope_id: str, reason: str) -> None:
    if not any(e["ad_id"] == ad_id and e.get("scope_id") == scope_id for e in auto.directives.exclude):
        auto.directives.exclude.append({"ad_id": ad_id, "scope_id": scope_id, "reason": reason})


# -- indivisible blocks (read by engine.build_cells and engine.single_block_mode) ------------------------


def is_block_limit(reason: str | None) -> bool:
    """The limit is a signed indivisible block: book its full price or nothing."""
    return bool(BLOCK_LIMIT.search(reason or ""))


def block_quote(reason: str | None) -> float | None:
    """The "$N total" an indivisible-block limit quotes, if it quotes one."""
    m = BLOCK_LIMIT.search(reason or "")
    return _amount(m.group(1)) if m and m.group(1) else None


def single_block_requested(req: Request) -> bool:
    return bool(SINGLE_BLOCK_QUESTION.search(req.question))


def _single_block(req: Request, auto: AutoTerms) -> None:
    if single_block_requested(req):
        auto.terms.append({"kind": "single_block", "source_id": req.case_id})


# -- creative requirements ---------------------------------------------------------------------------------


def _cross_check_decoys(req: Request, auto: AutoTerms, limits: list[dict]) -> None:
    """A limit in force that opens "Cross-check this unit against the same placement sign-off" marks the unit
    that fails that sign-off: the other unit in the slot carries the same requirement without the marker."""
    for lim in limits:
        if (lim["reason"] or "").startswith(CROSS_CHECK):
            _exclude(auto, lim["ad_id"], lim["scope_id"], f"fails the placement sign-off ({lim['limit_id']})")
            auto.terms.append({"kind": "cross_check", "ad_id": lim["ad_id"], "scope_id": lim["scope_id"],
                               "source_id": lim["limit_id"]})


def _tokens(text: str | None) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t]


def requirement_tokens(requirement: str) -> tuple[list[str], list[str]]:
    """(wanted, ruled out): the requirement's words without stopwords; a word after "no" is ruled out."""
    words = _tokens(requirement)
    want, avoid = [], []
    for i, w in enumerate(words):
        if w == "no":
            continue
        if i and words[i - 1] == "no":
            avoid.append(w)
        elif w not in PLACEMENT_STOPWORDS:
            want.append(w)
    return list(dict.fromkeys(want)), list(dict.fromkeys(avoid))


def _ad_words(store: Store, ad_id: str) -> set[str]:
    ad = store.ads[ad_id]
    return set(_tokens(" ".join(ad[k] or "" for k in ("media_path", "ad_copy", "cta"))))


def _placement_approval(store: Store, req: Request, auto: AutoTerms, cells: list[dict]) -> None:
    """"Placement approval requires the shipped creative to use X": score each fundable cell by the words of X found
    in its ad's media file name, copy and CTA (a word X rules out with "no" costs more than any match earns).
    Only a strict winner settles it; the others are excluded. A draw is left to the model as a creative check."""
    m = PLACEMENT_APPROVAL.search(req.question)
    if not m:
        return
    requirement = m.group(1)
    want, avoid = requirement_tokens(requirement)
    competing = [c for c in cells if c["fundable"]]
    if len(competing) < 2:
        return
    scored = []
    for c in competing:
        words = _ad_words(store, c["ad_id"])
        hits, ruled_out = [w for w in want if w in words], [w for w in avoid if w in words]
        scored.append((len(hits) - 100 * len(ruled_out), c, hits, ruled_out))
    best = max(s for s, *_ in scored)
    top = [x for x in scored if x[0] == best]
    labels = [_label(c["ad_id"], c["scope_id"]) for _, c, *_ in scored]
    # The score depends only on the ad, so one ad that is fundable in several scopes is still a single winner.
    if len({c["ad_id"] for _, c, *_ in top}) > 1:
        auto.flags.append(f"CREATIVE CHECK REQUIRED: placement approval requires the shipped creative to use {requirement} "
                          f"(question), and the catalog copy, CTA and file names match {' and '.join(_label(c['ad_id'], c['scope_id']) for _, c, *_ in top)} "
                          "equally; inspect them before booking.")
        auto.terms.append({"kind": "placement", "requirement": requirement, "winner": None, "cells": labels,
                           "source_id": req.case_id})
        return
    _, winner, hits, _ = top[0]
    win = " and ".join(_label(c["ad_id"], c["scope_id"]) for _, c, *_ in top)
    excluded = []
    for _, c, _, ruled_out in scored:
        if c["ad_id"] == winner["ad_id"]:
            continue
        why = f"; it shows the ruled-out {', '.join(ruled_out)}" if ruled_out else ""
        _exclude(auto, c["ad_id"], c["scope_id"], f"placement requirement: the question requires {requirement}, which "
                                                  f"{winner['ad_id']} matches better{why}")
        excluded.append(_label(c["ad_id"], c["scope_id"]))
    auto.terms.append({"kind": "placement", "requirement": requirement, "winner": win, "matched": hits,
                       "excluded": excluded, "cells": labels, "source_id": req.case_id})


def _played_seconds(store: Store, req: Request, cell: dict) -> float | None:
    ends = [g["segment_end_ms"] for x in cell["deliveries"]
            for g in store.segments_by_delivery.get(x["delivery"]["delivery_id"], []) if g["reported_on"] <= req.as_of]
    return max(ends) / 1000 if ends else None


def _slot_length(store: Store, req: Request, requirement: str, cells: list[dict]) -> dict | None:
    m = MAX_SLOT_SECONDS.search(requirement)
    if not m:
        return None
    limit = int(m.group(1))
    verdicts = {}
    for c in cells:
        played = _played_seconds(store, req, c)
        if played is None:
            return None
        seconds = f"{played:.3f}".rstrip("0").rstrip(".")
        verdicts[_label(c["ad_id"], c["scope_id"])] = (played <= limit, f"its played segments run to {seconds}s, against a maximum {limit}-second slot")
    return verdicts


def _body_copy_script(store: Store, req: Request, requirement: str, cells: list[dict]) -> dict | None:
    m = BODY_COPY_SCRIPT.search(requirement)
    if not m:
        return None
    wanted = m.group(1)
    verdicts = {}
    for c in cells:
        copy = store.ads[c["ad_id"]]["ad_copy"] or ""
        script = "Telugu" if TELUGU.search(copy) else ("English" if re.search("[A-Za-z]", copy) else "no")
        verdicts[_label(c["ad_id"], c["scope_id"])] = (script == wanted, f"its body copy is in {script} script and the handoff requires {wanted}")
    return verdicts


def _pdf_edition(store: Store, req: Request, requirement: str, cells: list[dict]) -> dict | None:
    general, finserv = bool(GENERAL_EDITION.search(requirement)), bool(FINSERV_EDITION.search(requirement))
    if general == finserv:
        return None
    verdicts = {}
    for c in cells:
        media = (store.ads[c["ad_id"]]["media_path"] or "").strip()
        is_finserv = "finserv" in media.lower()
        edition = "financial-services" if is_finserv else "general"
        verdicts[_label(c["ad_id"], c["scope_id"])] = (is_finserv == finserv, f"its media ({media.rsplit('/', 1)[-1] or 'none'}) is the "
                                                                              f"{edition} edition and the handoff requires the "
                                                                              f"{'financial-services' if finserv else 'general'} edition")
    return verdicts


HANDOFF_CHECKS = (_slot_length, _body_copy_script, _pdf_edition)


def _handoffs(store: Store, req: Request, auto: AutoTerms, limits: list[dict], cells: list[dict]) -> None:
    """A signed trafficking handoff clears one of the two trial variants for a stated requirement. Three checks
    settle it from the records: the slot length against the played segments, the body-copy script, and the PDF
    edition in the media file name. A check decides only when it passes one fundable variant and fails another;
    otherwise the model is told to inspect both. The baseline is never left empty by these checks."""
    groups: dict[str, list[dict]] = {}
    for lim in limits:
        m = HANDOFF_REQUIREMENT.match(lim["reason"] or "")
        if m:
            groups.setdefault(m.group(1).strip(), []).append(lim)
    for requirement, lims in groups.items():
        covered_keys = {(l["ad_id"], l["scope_id"]) for l in lims}
        covered = [c for c in cells if c["fundable"] and (c["ad_id"], c["scope_id"]) in covered_keys]
        sources = ", ".join(sorted({l["limit_id"] for l in lims}, key=_id_key))
        labels = [_label(c["ad_id"], c["scope_id"]) for c in covered]
        decided = None
        for check in HANDOFF_CHECKS:
            verdicts = check(store, req, requirement, covered) if len(covered) > 1 else None
            if verdicts and any(ok for ok, _ in verdicts.values()) and not all(ok for ok, _ in verdicts.values()):
                decided = verdicts
                break
        if decided is None:
            names = " and ".join(_label(c["ad_id"], c["scope_id"]) for c in covered) or "the variants"
            auto.flags.append(f"CREATIVE CHECK REQUIRED: the signed handoff ({sources}) clears one variant for this requirement: "
                              f"{requirement} Inspect {names} before booking; the baseline ranks them by the metric table only.")
            auto.terms.append({"kind": "handoff", "requirement": requirement, "decided": False, "cells": labels,
                               "source_id": sources})
            continue
        for label, (ok, detail) in decided.items():
            if not ok:
                ad_id, scope_id = label.split("@")
                _exclude(auto, ad_id, scope_id, f"handoff requirement ({sources}): {detail}")
        auto.terms.append({"kind": "handoff", "requirement": requirement, "decided": True, "cells": labels, "source_id": sources,
                           "verdicts": {label: {"passes": ok, "detail": detail} for label, (ok, detail) in decided.items()}})


def _address_check(req: Request, auto: AutoTerms) -> None:
    if RUN_IN_FULL in req.question and NO_ALTERNATE_ART in req.question:
        auto.flags.append("ADDRESS CHECK: the question says the creative must run in full, with no alternate artwork or crop; "
                          "confirm that the address visible in the asset is the requested location before funding it. "
                          "The baseline does not check the image.")


# -- fixed booking options -------------------------------------------------------------------------------


def _fixed_options(store: Store, req: Request, auto: AutoTerms) -> None:
    """The question's fixed booking options: each standalone option and the two-market bundle, with their
    projected outcomes and secondary counts, each market mapped to the case scope of that region. When the
    template is there but cannot be read in full, only a flag is added and the greedy baseline stands."""
    q = req.question
    if FIXED_OPTIONS not in q or NOT_PRORATED not in q:
        return
    regions: dict[str, list[str]] = {}
    for s in store.case_scopes(req.case_id):
        if s["region"]:
            regions.setdefault(s["region"].strip().lower(), []).append(s["scope_id"])

    def scope_of(market: str) -> str | None:
        found = regions.get(market.strip().lower(), [])
        return found[0] if len(found) == 1 else None

    options = []
    for m in STANDALONE_OPTION.finditer(q):
        name, usd, ad_id, market, outcomes, den, num = m.groups()
        options.append({"name": name, "lines": [{"ad_id": ad_id, "scope_id": scope_of(market), "market": market,
                                                  "allocation_usd": _amount(usd), "outcomes": int(outcomes),
                                                  "secondary_numerator": int(num), "secondary_denominator": int(den)}]})
    bundle, bundle_secondary = BUNDLE_OPTION.search(q), BUNDLE_SECONDARY.search(q)
    if bundle and bundle_secondary:
        name, usd1, market1, ad1, n1, usd2, market2, ad2, n2 = bundle.groups()
        u1, d1, sm1, u2, d2, sm2 = bundle_secondary.groups()
        secondary = {sm1.strip().lower(): (int(u1), int(d1)), sm2.strip().lower(): (int(u2), int(d2))}
        lines = []
        for usd, market, ad_id, n in ((usd1, market1, ad1, n1), (usd2, market2, ad2, n2)):
            num, den = secondary.get(market.strip().lower(), (None, None))
            lines.append({"ad_id": ad_id, "scope_id": scope_of(market), "market": market, "allocation_usd": _amount(usd),
                          "outcomes": int(n), "secondary_numerator": num, "secondary_denominator": den})
        options.append({"name": name, "lines": lines})
    count = OPTION_COUNT.search(q)
    expected = _whole(count.group(1)) if count else None
    complete = (bool(options) and expected == len(options) and bundle is not None
                and all(l["scope_id"] and l["secondary_numerator"] is not None for o in options for l in o["lines"]))
    if not complete:
        auto.flags.append("FIXED OPTIONS CHECK: the question offers fixed booking options that cannot be prorated, but they "
                          "could not be read in full. The baseline below is the greedy booking; book exactly one offered "
                          "option set instead, checked against the stated limits.")
        return
    cap = MARKET_CAP.search(q)
    auto.directives.fixed_options = {"options": options, "market_cap_pct": _amount(cap.group(1)) if cap else None,
                                     "source_id": req.case_id}
    auto.terms.append({"kind": "fixed_options", "source_id": req.case_id})


# -- worst case of a fixed audit cohort ----------------------------------------------------------------


def _worst_case_cohort(store: Store, req: Request, auto: AutoTerms) -> None:
    """A fixed audit cohort with some results unresolved: the worst case counts every unresolved member as a
    failure over the fixed denominator. It becomes a projected secondary for the one delivery whose selected
    secondary is pending on a denominator of the cohort's size."""
    q = req.question
    if WORST_CASE not in q:
        return
    cohort_m, stays_m, recorded_m = FIXED_COHORT.search(q), COHORT_AT_MOST_ONE.search(q), COHORT_RECORDED.search(q)
    if not (cohort_m and stays_m and recorded_m):
        return
    cohort, adjudicated, unresolved = int(cohort_m.group(1)), _whole(cohort_m.group(2)), _whole(cohort_m.group(3))
    stays, recorded, among = int(stays_m.group(1)), _whole(recorded_m.group(1)), _whole(recorded_m.group(2))
    if None in (adjudicated, unresolved, recorded, among) or adjudicated + unresolved != cohort or stays != cohort or among != adjudicated:
        auto.flags.append("The question describes a fixed audit cohort whose counts do not add up; work out the worst case yourself.")
        return
    pending = []
    for d in store.case_deliveries(req.case_id):
        state = secondary_state(store, req, d["delivery_id"])
        if state["status"] == "pending" and state["denominator"] == cohort:
            pending.append((d, state))
    if len(pending) != 1:
        auto.flags.append(f"The question gives the worst case of a fixed {cohort}-member cohort, but no single pending "
                          "secondary report matches it; apply it yourself.")
        return
    d, state = pending[0]
    worst = recorded + unresolved
    basis = (f"worst case of the question's fixed {cohort}-member cohort: {recorded} recorded among {adjudicated} adjudicated, "
             f"plus {unresolved} unresolved that can each add at most one")
    auto.directives.secondary_overrides[d["delivery_id"]] = {"numerator": worst, "denominator": cohort, "basis": basis}
    auto.terms.append({"kind": "worst_case_secondary", "delivery_id": d["delivery_id"], "ad_id": d["ad_id"],
                       "scope_id": d["scope_id"], "report_id": state["report_id"], "best_numerator": recorded,
                       "numerator": worst, "denominator": cohort,
                       "meets_limit": meets(req.secondary_operator, req.secondary_limit_pct, worst, cohort),
                       "source_id": req.case_id})


# -- price and timing of a proposed test -------------------------------------------------------------------


def _calendar_date(text: str, as_of: str) -> str | None:
    """"January 31" or "2026-12-10" as an ISO date, or None when the text is not a real calendar date. A month and
    day take the cutoff's year, or the next year when that would put the date before the cutoff."""
    text = text.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return dt.date.fromisoformat(text).isoformat()
        except ValueError:          # "2026-02-30" from the model
            return None
    m = MONTH_DAY.fullmatch(text)
    if not m:
        return None
    cutoff = dt.date.fromisoformat(as_of[:10])
    try:
        date = dt.date(cutoff.year, MONTH_NAMES.index(m.group(1)) + 1, int(m.group(2)))
        if date < cutoff:
            date = date.replace(year=cutoff.year + 1)
    except ValueError:
        return None
    return date.isoformat()


def add_days(iso: str, days: int) -> str:
    return (dt.date.fromisoformat(iso[:10]) + dt.timedelta(days=days)).isoformat()


def _first_int(pattern: re.Pattern, text: str) -> int | None:
    m = pattern.search(text)
    if not m:
        return None
    return int(next(g for g in m.groups() if g is not None))


def _test_option(name: str | None, source_id: str, per_arm: float | None = None, fee: float = 0.0, total: float | None = None,
                 text: str = "", start: str | None = None, review_days: int | None = None) -> dict:
    """One way to buy the test: its price, the sample each arm needs and the timing of its result. The result date
    is the start date (day zero) plus the full delivery days plus the full review days."""
    needed, available, per_day = _first_int(TEST_NEEDED, text), _first_int(TEST_AVAILABLE, text), _first_int(TEST_PER_DAY, text)
    short = needed is not None and available is not None and available < needed
    delivery_days = math.ceil(needed / per_day) if needed and per_day and not short else None
    result = add_days(start, delivery_days + review_days) if start and delivery_days is not None and review_days is not None else None
    return {"name": name, "source_id": source_id, "per_arm_usd": per_arm, "fee_usd": fee, "total_usd": total,
            "needed_per_arm": needed, "available_per_arm": available, "per_day_per_arm": per_day, "inventory_short": short,
            "start_date": start, "delivery_days": delivery_days, "review_days": review_days, "result_date": result}


def option_cost(option: dict, arms: int = 2) -> float:
    """What the option costs for `arms` arms: a slot's total price, or media per arm times the arms plus the fees."""
    if option["total_usd"] is not None:
        return option["total_usd"]
    return option["per_arm_usd"] * arms + option["fee_usd"]


def option_fits_deadline(option: dict, deadline: str | None) -> bool | None:
    """Whether the option's result settles by the deadline: False when each arm cannot reach its sample from the
    available units, None when the deadline or the timing is unknown."""
    if deadline is None:
        return None
    if option.get("inventory_short"):
        return False
    return None if option.get("result_date") is None else option["result_date"] <= deadline


def test_terms(req: Request, limits: list[dict]) -> dict | None:
    """The price and timing of a proposed test, as the question or a limit in force states them, or None.

    {"options": [one dict per way to buy the test, see _test_option], "deadline": the one calendar date the
    question names for the result (ISO) or None}. A question that names several dates gives no deadline: which
    one the result is due by is left to the model.
    """
    options: list[dict] = []
    m = QUESTION_TEST_PRICE.search(req.question)
    if m:
        options.append(_test_option(None, req.case_id, per_arm=_amount(m.group(1)), fee=_amount(m.group(2)) if m.group(2) else 0.0))
    elif (m := QUESTION_PER_ARM.search(req.question)):
        options.append(_test_option(None, req.case_id, per_arm=_amount(m.group(1))))
    for lim in limits:
        reason = lim["reason"] or ""
        sentences = re.split(r"(?<=\.)\s+", reason)
        start_m = TEST_START.search(reason)
        start = _calendar_date(next(g for g in start_m.groups() if g), req.as_of) if start_m else None
        review = TEST_REVIEW_DAYS.search(reason)
        review_days = _whole(review.group(1)) if review else None
        slots = [(s, SLOT_PRICE.match(s)) for s in sentences]
        slots = [(s, m) for s, m in slots if m]
        if slots:
            options += [_test_option(m.group(1).lower(), lim["limit_id"], total=_amount(m.group(2)), text=s, start=start,
                                     review_days=review_days) for s, m in slots]
            continue
        per_arm = LIMIT_PER_ARM.search(reason)
        if per_arm:
            fee = LIMIT_FEE_ONCE.search(reason)
            options.append(_test_option(None, lim["limit_id"], per_arm=_amount(per_arm.group(1)), fee=_amount(fee.group(1)) if fee else 0.0,
                                        text=reason, start=start, review_days=review_days))
    if not options:
        return None
    unique: dict[tuple, dict] = {}
    for o in options:      # the same signed terms repeated on several cells are one option
        unique.setdefault(tuple((k, v) for k, v in o.items() if k != "source_id"), o)
    dates = {_calendar_date(f"{mon} {day}", req.as_of) for mon, day in MONTH_DAY.findall(req.question)}
    dates.discard(None)
    return {"options": list(unique.values()), "deadline": dates.pop() if len(dates) == 1 else None}


test_terms.__test__ = False      # not a pytest test, although its name starts with "test"


# -- what the question asks for, and the figures it states ------------------------------------------------


def question_sentences(question: str) -> list[str]:
    return [s.strip() for s in SENTENCE_BREAK.split(question or "") if s.strip()]


def requested_deliverables(req: Request) -> dict:
    """What the question asks the plan to deliver beyond the booking.

    {"test": the sentence that asks for a proposed test, or None; "conditional": sentences that ask for a test only
    under a condition ("only if", "if needed", "if it addresses the question"), which the model settles from the
    records}. The templated sentence "The draft creative question is ..." quotes a client and is not an ask.
    """
    asks, conditional = [], []
    for s in question_sentences(req.question):
        if DRAFT_QUESTION.match(s):
            continue
        m = ASK_VERB.search(s)
        if m and ASK_TOPIC.search(m.group(1)):
            (conditional if ASK_CONDITIONAL.search(s) else asks).append(s)
    return {"test": asks[0] if asks else None, "conditional": conditional}


def stated_unit_values(store: Store, req: Request, ad_id: str) -> set[float]:
    """Dollar figures the request states for `ad_id` that could be its value per qualifying outcome: every "$N" in
    a limit in force on that ad except a block or reservation price, and every "$N" in the question whose nearest
    following ad ID in the same sentence is `ad_id`. A swapped pair of per-ad terms therefore does not match."""
    found: set[float] = set()
    for lim in _current_limits(store, req):
        if lim["ad_id"] != ad_id:
            continue
        reason = lim["reason"] or ""
        prices = {_amount(a or b) for a, b in PRICE_NOT_VALUE.findall(reason)}
        if lim["max_spend_usd"] is not None:
            prices.add(float(lim["max_spend_usd"]))
        found |= {v for v in (_amount(x) for x in DOLLAR.findall(reason)) if v not in prices}
    for sentence in question_sentences(req.question):
        ads = [(m.start(), m.group(0)) for m in AD_TOKEN.finditer(sentence)]
        for m in DOLLAR.finditer(sentence):
            after = [ad for pos, ad in ads if pos > m.end()]
            if after and after[0] == ad_id:
                found.add(_amount(m.group(1)))
    return found


# -- requirements that can rule a cell out ---------------------------------------------------------------------
# verify.validate_directives accepts a model exclusion that changes the booking only when it rests on one of these, or
# on a check the parsed terms leave to the model (a CREATIVE CHECK, an ADDRESS CHECK, a tie).

# A sentence of a limit's reason that states what may run: requirement wording, and not a sentence about money,
# capacity, dates, test terms or the package boilerplate every handoff repeats.
LIMIT_REQUIREMENT = re.compile(r"\b(?:requires?|required|needs?|must|only|cleared|approved|excluded|reserved|cannot|can't|"
                               r"not (?:approved|cleared|accepted|in this booking|the accepted)|does not satisfy|"
                               r"outside (?:the|this|its)|insufficient|do not|keep|show|use|uses|start on|no other|no alternate|"
                               r"accepts? exactly)\b", re.I)
NOT_A_LIMIT_REQUIREMENT = re.compile(r"\$|\bcapacity\b|\bceiling\b|\bterms\b|\bdates?\b|\bday zero\b|\bdays\b|\bper arm\b|\bfee\b|"
                                     r"\bcontribution\b|\bbudget\b|\bpending\b|\btransferr?ed\b|\boperations approval\b|"
                                     r"\bpackage uses the delivered ad\b", re.I)
# A sentence of the question worded as a requirement on what may run.
QUESTION_REQUIREMENT = re.compile(r"\brequires?\b|\brequired\b|\bmust\b|\b(?:is|are) (?:the only )?(?:approved|cleared|excluded)\b|"
                                  r"\bnot (?:approved|cleared|eligible)\b|\bcan use\b|\bno (?:other|alternate)\b|\bonly if\b|"
                                  r"\bcannot (?:run|use|ship|be (?:used|funded|booked|shown))\b|"
                                  r"\b(?:do not|don't|never) (?:fund|book|use|run|ship)\b|\bexclude\b|\brule[sd]? out\b", re.I)
# Sentences that read like requirements but filter no creative: counting rules, the secondary limit restated, test
# prices and designs, money that must be committed, what the answer must say, and questions.
NOT_A_FILTER = re.compile(r"^(?:Count|Credit|Give the ad credit|Billing will credit)\b|\bcounts?\b[^.]*\bonly\b|\bonly\b[^.]*\bcounts?\b|"
                          r"\$\d|\brate\b[^.]*%|%[^.]*\blimit\b|\bat (?:least|most) \d+(?:\.\d+)?%|"
                          r"\btests?\b|\bcomparison\b|\ba/b\b|\bexperiment\b|\bmust (?:commit|reserve|book|spend|fund)\b|"
                          r"^(?:Say|Check|Explain|Tell|State|Give|Find|Identify|Describe|Summarize|Report|Decide)\b|\?\s*$", re.I)
# Ruling-out wording for a sentence that names the ad itself.
RULES_OUT = re.compile(r"\b(?:do not|don't|never) (?:fund|book|use|run)\b|\bexclude\b|\brule[sd]? out\b|\bnot (?:approved|cleared|eligible)\b|"
                       r"\bmust not\b|\bcannot (?:run|be (?:used|funded|booked))\b", re.I)
MIN_OUTCOMES = re.compile(r"\bRequire at least (\d+) confirmed outcomes\b", re.I)
# Question templates a parsed term already applies; quoting one grounds no further exclusion.
PARSED_SENTENCES = (PLACEMENT_APPROVAL, SHARED_CAP_COVERS, SHARED_CAP_DATED, QUESTION_UNIT_VALUES, SINGLE_BLOCK_QUESTION,
                    re.compile(re.escape(WORST_CASE)), re.compile(re.escape(NOT_PRORATED)), re.compile(re.escape(FIXED_OPTIONS)))


def limit_requirements(reason: str | None) -> list[str]:
    """The sentences of a limit's reason that state a requirement on the creative ("The white SKU display is the only
    approved presentation for this placement."), not its money, capacity, dates or boilerplate."""
    return [s for s in re.split(r"(?<=\.)\s+", reason or "")
            if LIMIT_REQUIREMENT.search(s) and not NOT_A_LIMIT_REQUIREMENT.search(s)]


def question_requirements(req: Request) -> list[dict]:
    """The question's sentences worded as a requirement on what may run, that no parsed term already applies.

    Each is {"sentence", "ad_ids": the ads it names (it applies to those only), "rules_out": it names an ad and rules
    it out, "min_outcomes": N for "Require at least N confirmed outcomes"}."""
    out = []
    for s in question_sentences(req.question):
        if not QUESTION_REQUIREMENT.search(s) or NOT_A_FILTER.search(s) or any(p.search(s) for p in PARSED_SENTENCES):
            continue
        ads = list(dict.fromkeys(AD_TOKEN.findall(s)))
        m = MIN_OUTCOMES.search(s)
        out.append({"sentence": s, "ad_ids": ads, "rules_out": bool(ads and RULES_OUT.search(s)),
                    "min_outcomes": int(m.group(1)) if m else None})
    return out


def says_subtract_incentive(store: Store, req: Request) -> bool:
    """The question or a limit in force says a stated value comes before the per-outcome incentive, or says to
    subtract it."""
    texts = [req.question] + [lim["reason"] or "" for lim in _current_limits(store, req)]
    return any(SUBTRACT_WORDING.search(t) for t in texts)


def auto_directives(store: Store, req: Request) -> AutoTerms:
    """Directives that follow from the request's own text, with the terms behind them."""
    auto = AutoTerms()
    subtract: list[tuple[bool, str]] = []
    _shared_cap(req, auto)
    _question_unit_values(req, auto, subtract)
    _limit_contributions(store, req, auto, subtract)
    settings = {s for s, _ in subtract}
    if len(settings) == 1:
        auto.directives.subtract_incentive = settings.pop()
        auto.sets_subtract_incentive = True
    elif settings:
        auto.flags.append("The terms disagree on whether to subtract the incentive (" + "; ".join(why for _, why in subtract)
                          + "); the default (subtract) applies unless a directive says otherwise.")
    _single_block(req, auto)
    _fixed_options(store, req, auto)
    _worst_case_cohort(store, req, auto)
    limits = _current_limits(store, req)
    _cross_check_decoys(req, auto, limits)
    # The placement and handoff checks weigh the cells that are fundable under the terms read so far, so they need
    # the metric table; it is built only for a request that states one of those templates.
    if PLACEMENT_APPROVAL.search(req.question) or any((l["reason"] or "").startswith(HANDOFF) for l in limits):
        cells = build_cells(store, req, auto.directives)
        _placement_approval(store, req, auto, cells)
        _handoffs(store, req, auto, limits, cells)
    _address_check(req, auto)
    return auto


def merge(auto: AutoTerms, model: Directives) -> tuple[Directives, list[str]]:
    """The directives a pack applies: the model's, with every parsed term in force over the model's value for it.

    - unit values: the parsed value wins for its ad
    - shared caps: a parsed cap replaces a model cap on the same set of ads
    - exclusions: the union
    - subtract_incentive: the parsed setting only when a term states it
    - secondary overrides: the parsed one wins for its delivery
    - fixed booking options: only ever parsed

    Also returns one line per model value that a parsed term replaced.
    """
    a = auto.directives
    replaced = []
    unit_values = dict(model.unit_values)
    for ad_id, value in a.unit_values.items():
        if ad_id in unit_values and unit_values[ad_id] != value:
            replaced.append(f"unit value for {ad_id}: {_usd(unit_values[ad_id])} replaced by the parsed {_usd(value)}")
        unit_values[ad_id] = value
    parsed_sets = {frozenset(c["ad_ids"]) for c in a.shared_caps}
    shared_caps = []
    for c in model.shared_caps:
        if frozenset(c["ad_ids"]) in parsed_sets:
            parsed = next(p for p in a.shared_caps if frozenset(p["ad_ids"]) == frozenset(c["ad_ids"]))
            if c["cap_usd"] != parsed["cap_usd"]:
                replaced.append(f"shared cap for {'+'.join(c['ad_ids'])}: {_usd(c['cap_usd'])} replaced by the parsed "
                                f"{_usd(parsed['cap_usd'])}")
            continue
        shared_caps.append(c)
    shared_caps += a.shared_caps
    exclude = list(model.exclude)
    for e in a.exclude:
        if not any(x["ad_id"] == e["ad_id"] and x.get("scope_id") == e.get("scope_id") for x in exclude):
            exclude.append(e)
    subtract = a.subtract_incentive if auto.sets_subtract_incentive else model.subtract_incentive
    # The default is True, so only a model's False is known to be sent; a True may be the default and is not listed.
    if auto.sets_subtract_incentive and subtract and not model.subtract_incentive:
        replaced.append("subtract_incentive false replaced by the parsed true (the terms state the contribution before the incentive)")
    secondary_overrides = dict(model.secondary_overrides)
    for did, override in a.secondary_overrides.items():
        mine = secondary_overrides.get(did)
        if mine is not None and (mine["numerator"], mine["denominator"]) != (override["numerator"], override["denominator"]):
            replaced.append(f"secondary override for {did}: {mine['numerator']}/{mine['denominator']} replaced by the parsed "
                            f"{override['numerator']}/{override['denominator']}")
        secondary_overrides[did] = override
    # Every field merge does not handle keeps the model's value, including fields added to Directives later.
    merged = dataclasses.replace(model, unit_values=unit_values, subtract_incentive=subtract, shared_caps=shared_caps,
                                 exclude=exclude, secondary_overrides=secondary_overrides,
                                 fixed_options=a.fixed_options or model.fixed_options)
    return merged, replaced
