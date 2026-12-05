"""
How a scenario's scheduled events are linked to its risks.

A risk (RiskState) forecasts something that may happen on its trigger_day;
the scheduled events do the damage. An event belongs to a risk when:

- it names the risk with an explicit ``risk_id`` (validate_scenario checks
  that the risk exists, has a trigger_day, and that the event is not before
  it), or
- it has no ``risk_id`` and exactly one risk has its trigger_day on the
  event's day (the implicit link every shipped scenario uses).

An event without a risk_id on a day that no risk, or several risks, have as
their trigger_day belongs to no risk: it always happens. Give such events an
explicit risk_id when the link matters (stochastic risks, mitigation).

This lives in tasks/ so the validator and the engine share one rule.
"""

from typing import Any, Iterable, Mapping, Optional


def _field(item: Any, name: str) -> Any:
    """A field of a RiskState or of a risk dict."""
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def linked_risk_id(event: Mapping[str, Any], risks: Iterable[Any]) -> Optional[str]:
    """The id of the risk ``event`` belongs to, or None if it belongs to none."""
    explicit = event.get("risk_id")
    if explicit is not None:
        return str(explicit)
    day = event.get("day")
    matches = [_field(r, "id") for r in risks if _field(r, "trigger_day") == day]
    return str(matches[0]) if len(matches) == 1 else None
