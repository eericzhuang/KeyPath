"""Plain-language training report, for readers who were not part of building the models.

For each model: the data it learned from, how good it is, what moves its score, and
one score taken apart step by step. Then KeyPath's ten scenarios side by side.
`python -m training.train` prints this and saves it next to the models.
"""

import math
import textwrap
from datetime import datetime
from typing import Mapping, Optional, Sequence

from training import scenarios
from training.conventions import EXPECTED_FIX_DAYS, SNAPSHOT_DAYS_BEFORE_END
from training.linear_model import LinearModel
from training.maintenance_features import URGENCIES, URGENT
from training.scoring import STAGE_FEATURES, expected_fix_days, maintenance_risk, renewal_risk

STAGE = "renewal_stage"  # the renewal-stage inputs, explained together
WIDTH = 92

RENEWAL_LABELS = {
    STAGE: "Renewal stage (days left, offer, days since offer)",
    "tenure_months": "Months as a resident",
    "rent_to_market_ratio": "Rent compared with market rent",
    "on_time_payment_rate_6m": "On-time rent rate (last 6 due dates)",
    "avg_days_late_6m": "Average days rent is late",
    "partial_payment_count_6m": "Partial payments (last 6 due dates)",
    "returned_payment_count_6m": "Returned payments (last 6 due dates)",
    "unpaid_at_cutoff_count": "Rent currently unpaid",
    "delinquency_flag": "Delinquency flag",
    "earlier_late_rate_this_lease": "Late rent earlier in the lease",
    "maintenance_requests_90d": "Maintenance requests (last 90 days)",
    "avg_days_to_complete": "Average days to fix their requests",
    "open_request_count": "Open maintenance requests",
    "max_unresolved_days": "Days the oldest open request has waited",
    "repeat_issue_flag": "Repeat maintenance issue",
    "offered_rent_increase_pct": "Offered rent increase",
    "reward_eligible_event_count_90d": "Reward-eligible events (last 90 days)",
}


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _pct(p: float) -> str:
    return f"{100 * p:.0f}%"


def _rule(title: str = "", char: str = "=") -> str:
    return f"{char * 3} {title} ".ljust(WIDTH, char) if title else char * WIDTH


def _wrap(text: str, indent: int) -> list[str]:
    """Wrap `text` to the report width; continuation lines line up under the first."""
    first = text[:len(text) - len(text.lstrip())] or " " * indent
    return textwrap.wrap(text.strip(), WIDTH, initial_indent=first,
                         subsequent_indent=" " * (len(first) + indent))


def grouped_pushes(model: LinearModel, features: Mapping) -> list[tuple[str, float]]:
    """Each input's push on one renewal score, with the renewal-stage inputs as one."""
    totals: dict[str, float] = {}
    for feature, push in model.feature_contributions(features):
        key = STAGE if feature in STAGE_FEATURES else feature
        totals[key] = totals.get(key, 0.0) + push
    return sorted(totals.items(), key=lambda t: -abs(t[1]))


def input_importance(model: LinearModel, rows: Sequence[Mapping]) -> dict[str, float]:
    """Average size of each input's push over `rows`, largest first."""
    sums: dict[str, float] = {}
    for row in rows:
        for key, push in grouped_pushes(model, row):
            sums[key] = sums.get(key, 0.0) + abs(push)
    return dict(sorted(((k, round(v / len(rows), 4)) for k, v in sums.items()),
                       key=lambda t: -t[1]))


def _direction(model: LinearModel, key: str) -> str:
    if key == STAGE:
        return "late and still no answer -> riskier"
    column = next(c for c in model.columns if c.name == key)
    weight = model.coef[0][model.columns.index(column)]
    effect = "riskier" if weight > 0 else "safer"
    return f"{'yes' if column.kind == 'flag' else 'more'} -> {effect}"


def _value_text(key: str, features: Mapping) -> str:
    if key == STAGE:
        days = features["lease_days_remaining"]
        if features["renewal_offer_overdue"]:
            offer = "no offer yet (overdue)"
        elif features["renewal_offer_sent"]:
            since = features.get("days_since_renewal_offer")
            offer = f"offer sent {since} days ago, unsigned" if since is not None else "offer sent, unsigned"
        else:
            offer = "no offer yet (not due)"
        return f"{days} days left, {offer}"
    value = features.get(key)
    if value is None:
        return "not known"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if key in ("on_time_payment_rate_6m", "earlier_late_rate_this_lease"):
        return f"{value:.0%}"
    if key == "offered_rent_increase_pct":
        return f"{value:+.1%}"
    if key == "rent_to_market_ratio":
        return f"{value:.2f}x market"
    return f"{value:.1f}" if isinstance(value, float) and not value.is_integer() else f"{value:g}"


def waterfall(model: LinearModel, features: Mapping, steps: int = 4) -> list[tuple[str, float]]:
    """How one renewal score is built: (step, risk after it), starting from a lease
    whose inputs are all at their training average. The last step equals the score."""
    logit = model.intercept[0]
    out = [("Start: a lease with every input at its average", _sigmoid(logit))]
    pushes = grouped_pushes(model, features)
    for key, push in pushes[:steps]:
        logit += push
        label = "Renewal stage" if key == STAGE else RENEWAL_LABELS.get(key, key)
        out.append((f"{label}: {_value_text(key, features)}", _sigmoid(logit)))
    logit += sum(push for _, push in pushes[steps:])
    out.append(("Everything else together", _sigmoid(logit)))
    return out


def _waterfall_lines(model: LinearModel, s: dict) -> list[str]:
    features = scenarios.lease_features(s, model)
    lines, before = [], None
    for step, risk in waterfall(model, features):
        change = "" if before is None else f"({round(100 * (risk - before)):+d})"
        prefix = "  " if before is None else "+ "
        lines.append(f"     {prefix}{step:<62}{_pct(risk):>5} {change}")
        before = risk
    result = renewal_risk(model, features)
    lines.append(f"     = renewal risk {result.risk} / 100, confidence {_confidence(result)}"
                 f"   (KeyPath expected about {s['expected_risk']}, {s['expected_confidence']:.2f})")
    lines += _wrap(f"     Reasons shown to staff: {'; '.join(result.reasons)}", 2)
    return lines


def _confidence(risk) -> str:
    return "-" if risk.confidence is None else f"{risk.confidence:.2f}"


def _scenario(sid: str) -> dict:
    return next(s for s in scenarios.SCENARIOS if s["id"] == sid)


def renewal_section(model: LinearModel) -> list[str]:
    t, m = model.training, model.metrics
    leases, rows = t["leases"], t["rows"]
    calib = m["calibration_by_quintile"]
    days = list(m["by_days_remaining"].items())
    importance = list(t["input_importance"].items())[:8]
    top = importance[0][1] if importance else 1.0
    lines = [
        _rule("RENEWAL RISK MODEL  (renewal_risk.json)"),
        "Question: will this resident leave when the lease ends?   Output: a risk score 0-100.",
        "",
        "1. Data it learned from",
        f"   {leases:,} past leases whose outcome is known; "
        f"{_pct(t['leases_not_renewed'] / leases)} of them were not renewed.",
        "   Each lease is looked at on several days before it ends, while nothing is decided yet:",
        f"   {', '.join(str(d) for d in SNAPSHOT_DAYS_BEFORE_END)} days before end. "
        f"That gives {rows:,} training rows.",
        "   Once a renewal is signed or notice is given, the answer is a fact:",
        "   rules handle it, not the model.",
        "",
        "2. How good it is   (tested on residents the model did not train on)",
        f"   Ranking   AUC {m['auc']:.2f}   Take one resident who left and one who stayed: "
        f"{_pct(m['auc'])} of the time the leaver",
        "                       gets the higher score. 0.50 is a coin flip, 1.00 is perfect.",
        f"   Honesty   When it says {_pct(calib[0]['mean_predicted'])}, {_pct(calib[0]['observed'])} "
        f"actually left; {_pct(calib[2]['mean_predicted'])} -> {_pct(calib[2]['observed'])}; "
        f"{_pct(calib[-1]['mean_predicted'])} -> {_pct(calib[-1]['observed'])}.",
        f"   Top 10%   The 10% it scores highest leave {m['top_decile_lift']:.1f}x as often as average.",
        "   It gets sharper as the lease end nears:",
        "     days before end " + "".join(f"{d:>6}" for d, _ in days),
        "     AUC             " + "".join(f"{v['auc']:>6.2f}" for _, v in days),
        "     confidence      " + "".join(f"{max(0.0, 2 * v['auc'] - 1):>6.2f}" for _, v in days),
        "   Each score comes with that confidence: how far above a coin flip (0) toward always",
        "   right (1) the model ranks at that stage. Under 6 months of payment history lowers",
        "   it: one month keeps 41%. Signed renewals and notices are facts: 0.96 and 0.95.",
        "",
        "3. What moves the score   (average push on one lease's score; longer bar = matters more)",
    ]
    for key, value in importance:
        bar = "#" * max(1, round(10 * value / top))
        label = "Renewal stage" if key == STAGE else RENEWAL_LABELS.get(key, key)
        lines.append(f"   {label:<40}{bar:<11}{value:.2f}  {_direction(model, key)}")
    lines.append("   (Renewal stage = days left + offer sent or overdue + days since the offer.)")
    lines += ["", "4. One score taken apart, step by step   (start from an average lease, add each input's push)"]
    for sid in ("S03", "S01"):
        s = _scenario(sid)
        lines += [f"   KeyPath {sid}: {s['name']}", *_waterfall_lines(model, s), ""]
    return lines


def urgent_chance(model: LinearModel, **overrides) -> float:
    """Chance that a typical request is high or emergency. Unit history is at its
    average; without a category, categories are mixed as often as they occur."""
    base = {c.source: c.mean for c in model.columns if c.kind == "number"}
    base.update({"repeat_issue_flag": False, "hvac_peak_season": False, **overrides})
    if "category" in overrides:
        probs = model.predict_proba(base)
        return sum(probs[u] for u in URGENT)
    shares = {c.value: c.mean for c in model.columns if c.source == "category"}
    total = sum(shares.values())
    return sum(share / total * urgent_chance(model, **{**overrides, "category": category})
               for category, share in shares.items())


def maintenance_section(model: LinearModel) -> list[str]:
    t, m = model.training, model.metrics
    counts = t["label_counts"]
    total = sum(counts.values())
    categories = sorted((c.value for c in model.columns if c.source == "category"),
                        key=lambda c: -urgent_chance(model, category=c))
    s = _scenario("S04")
    (request, days_open), = scenarios.open_requests(s)
    probs = model.predict_proba(request)
    expected = expected_fix_days(model, request)
    risk = maintenance_risk(model, [(request, days_open)], s["requests_90d"])
    return [
        _rule("MAINTENANCE URGENCY MODEL  (maintenance_urgency.json)"),
        "Question: how urgent is a repair request, judged the moment it is opened?",
        "Output: the chance it is low / medium / high / emergency.",
        "",
        "1. Data it learned from",
        f"   {total:,} completed requests: "
        + ", ".join(f"{u} {_pct(counts[u] / total)}" for u in URGENCIES) + ".",
        "   The answer (urgency) is only known once a request is completed, so open requests are not used.",
        "",
        "2. How good it is   (tested on units the model did not train on)",
        f"   Spotting urgent   AUC {m['urgent_auc']:.2f}   Take one high/emergency request and one "
        f"low/medium: {_pct(m['urgent_auc'])} of the time",
        "                                the urgent one gets the higher urgent chance.",
        f"   Exact level       right {_pct(m['accuracy'])} of the time; always guessing the most common "
        f"level would be {_pct(m['majority_class_accuracy'])}.",
        "                     Urgency is noisy, so use the chances, not just the single most likely level.",
        "",
        "3. What moves it   (chance a typical request is high or emergency)",
        "   By category:  " + "  ".join(f"{c} {_pct(urgent_chance(model, category=c))}" for c in categories),
        f"   Repeat issue:  no {_pct(urgent_chance(model))} -> yes "
        f"{_pct(urgent_chance(model, repeat_issue_flag=True))}",
        f"   HVAC in winter or summer:  no {_pct(urgent_chance(model, category='hvac'))} -> yes "
        f"{_pct(urgent_chance(model, category='hvac', hvac_peak_season=True))}",
        "",
        f"4. From urgency to maintenance risk   (KeyPath {s['id']}: {s['name']})",
        "   Chances: " + ", ".join(f"{u} {_pct(probs[u])}" for u in URGENCIES),
        f"   Expected fix time: {expected:.1f} days",
        "     (targets " + ", ".join(f"{u} {d}" for u, d in EXPECTED_FIX_DAYS.items())
        + " days, weighted by the chances)",
        f"   Open for {days_open:.0f} days: "
        + ("past" if days_open > expected else "within") + " its expected fix time"
        + (", and a repeat issue" if request["repeat_issue_flag"] else ""),
        f"   -> maintenance risk {risk.level.upper()}   (KeyPath: {s['expected_maintenance']})",
        "   Rule: overdue = medium; overdue and (repeat issue or probably urgent) = high;",
        "         otherwise low.",
        *_wrap(f"   Reasons shown to staff: {'; '.join(risk.reasons)}", 2),
        "",
    ]


def scenario_section(renewal: LinearModel, maintenance: LinearModel) -> list[str]:
    lines = [
        _rule("KEYPATH SCENARIOS S01-S10"),
        "KeyPath's numbers are illustrative targets: compare direction, not exact values.",
        "",
        f"   {'':4}{'scenario':30}{'days':>5}  {'renewal risk':^13}{'confidence':^14}"
        f"{'maintenance risk':^18}",
        f"   {'':4}{'':30}{'left':>5}  {'KeyPath':>7} {'ours':>4} {'KeyPath':>7} {'ours':>5}"
        f"{'KeyPath':>10} {'ours':>7}",
    ]
    for s in scenarios.SCENARIOS:
        r, m = scenarios.score(s, renewal, maintenance)
        fact = "*" if r.basis == "fact" else " "
        same = "ok" if m.level == s["expected_maintenance"] else "--"
        lines.append(f"   {s['id']:4}{s['name'][:29]:30}{s['lease_days_remaining']:>5}  "
                     f"{s['expected_risk']:>7} {r.risk:>4}{fact}{s['expected_confidence']:>8.2f} "
                     f"{_confidence(r):>5}{s['expected_maintenance']:>10} {m.level:>7} {same}")
    lines += ["   * a known fact (signed or notice), not a model prediction", ""]
    lines += action_lines(renewal, maintenance)
    lines += roi_lines(renewal, maintenance)
    return lines


def action_lines(renewal: LinearModel, maintenance: LinearModel) -> list[str]:
    """Each scenario's recommended action next to KeyPath's."""
    lines = [f"   {'Recommended action (every one waits for human approval)':<71}{'cost':>6}  KeyPath"]
    for s in scenarios.SCENARIOS:
        r, m = scenarios.score(s, renewal, maintenance)
        a = scenarios.recommend(s, renewal, r, m)
        same = a.text == s["expected_action"] and a.intervention_cost == s["expected_cost"]
        lines.append(f"   {s['id']:4}{a.text:<67}{'$' + format(a.intervention_cost, '.0f'):>6}  "
                     f"{'same' if same else 'differs'}")
        if not same:
            lines.append(f"   {'':4}KeyPath: {s['expected_action']} (${s['expected_cost']})")
    return lines + [""]


def _money(x) -> str:
    return "$" + format(x, ",.2f")


def roi_lines(renewal: LinearModel, maintenance: LinearModel) -> list[str]:
    """Each scenario's expected owner value (app/roi/) next to KeyPath's ROI columns."""
    lines = ["   Expected owner value of that action (app/roi/, roi_demo_v1). Lift is KeyPath's",
             "   assumption, not a measurement. Net = expected value - cost.",
             f"   {'':4}{'rent':>6}{'lift':>6}  {'retention net':>14}{'maintenance net':>17}"
             f"{'ROI':>9}  KeyPath"]
    for s in scenarios.SCENARIOS:
        r, m = scenarios.score(s, renewal, maintenance)
        v = scenarios.value(s, m, scenarios.recommend(s, renewal, r, m))
        lift = next((u.value for u in v.retention.assumptions_used
                     if u.name == "intervention_lift"), 0)
        net_m = v.maintenance.expected_net_owner_value if v.maintenance else 0
        same = (v.retention.expected_net_owner_value == s["expected_retention_roi"][2]
                and net_m == s["expected_maintenance_roi"][2])
        roi = next((x.roi_multiple for x in v.results if x.action), None)  # the step acted on
        lines.append(f"   {s['id']:4}{'$' + format(s['monthly_rent'], ','):>6}{lift:>6.0%}  "
                     f"{_money(v.retention.expected_net_owner_value):>14}{_money(net_m):>17}"
                     f"{'n/a' if roi is None else format(roi, '.2f') + 'x':>9}  "
                     f"{'same' if same else 'differs'}")
        if not same:
            lines.append(f"   {'':4}KeyPath: retention ${s['expected_retention_roi'][2]}, "
                         f"maintenance ${s['expected_maintenance_roi'][2]}")
    return lines + ["   n/a: no action modeled or nothing spent, so no ROI multiple (QA-07)", ""]


def training_report(renewal: LinearModel, maintenance: LinearModel,
                    data: Optional[Mapping] = None) -> str:
    lines = [_rule("TRAINING REPORT")]
    if data:
        lines += [f"Data: {data['path']}",
                  f"      {data['properties']} properties, {data['units']:,} units, "
                  f"{data['events']:,} events, {data['first']:%b %Y} - {data['last']:%b %Y}"]
    lines += [
        "All numbers below come from synthetic data. They show how well the models recover the",
        "generator's rules, not how they would do on real residents.",
        "",
        *renewal_section(renewal),
        *maintenance_section(maintenance),
        *scenario_section(renewal, maintenance),
    ]
    return "\n".join(lines)


def data_summary(path, units: Sequence, events: Sequence) -> dict:
    stamps = [e.event_timestamp for e in events]
    return {"path": str(path), "properties": len({u.property_id for u in units}),
            "units": len(units), "events": len(events),
            "first": min(stamps, default=datetime.min), "last": max(stamps, default=datetime.min)}
