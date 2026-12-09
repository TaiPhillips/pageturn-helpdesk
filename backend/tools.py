"""The help desk's tools. The SERVER never runs a tool: the model asks for one, and this code runs it.

The orders table lives in the visitor's browser. It is sent with every chat request together with its revision
number, so an edit is visible on the very next message. Every result carries `as_of` = that revision, so the model can tell a
fresh result from an old one still in the history (the stale-facts bug).

Field names are unambiguous on purpose: in spike run 1 the model read `region: Kenya` as "shipped from Kenya".
"""

from __future__ import annotations

import json

DEFAULT_ORDERS = {
    "4417": {"status": "shipped", "shipped_days_ago": 9, "destination_region": "Kenya", "carrier": "DHL",
             "items": [{"code": "BK-1184", "title": "Dune (hardback)"}, {"code": "BK-2204", "title": "The Hobbit"}]},
    "5120": {"status": "delivered", "delivered_days_ago": 3, "destination_region": "UK", "carrier": "Royal Mail",
             "items": [{"code": "BK-7731", "title": "Project Hail Mary"}]},
    "3301": {"status": "delivered", "delivered_days_ago": 1, "destination_region": "India", "carrier": "BlueDart",
             "items": [{"code": "BK-5524", "title": "Sapiens"}, {"code": "BK-9014", "title": "Atomic Habits"}]},
    "6033": {"status": "refund sent", "refund_amount": "Rs 499", "destination_region": "India", "carrier": "BlueDart",
             "items": [{"code": "BK-3002", "title": "The Alchemist"}]},
}

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": "Look up a customer's order by its order number. Returns the current status, carrier, "
                       "destination region, items, and as_of (the data revision). Use it for any question about an order.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "integer", "description": "The order number, for example 4417"}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "start_return",
        "description": "Open a return for one item of a delivered order. Returns a return id.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "integer"},
            "item_code": {"type": "string", "description": "The item code, for example BK-5524"}},
            "required": ["order_id", "item_code"]}}},
    {"type": "function", "function": {
        "name": "escalate_to_human",
        "description": "Hand the conversation to a human agent. Use it when the customer is very upset or the "
                       "problem cannot be solved with the other tools.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string"}, "order_id": {"type": "integer"}},
            "required": ["reason"]}}},
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}


def _order(db: dict, order_id) -> dict | None:
    return (db.get("orders") or {}).get(str(order_id))


def run_tool(name: str, arguments: str, db: dict) -> dict:
    """Run one tool call against the browser's snapshot `db` = {"rev": int, "orders": {...}}."""
    as_of = f"revision {db.get('rev', 0)}"
    try:
        args = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        return {"error": "the arguments are not valid JSON", "as_of": as_of}
    if name == "lookup_order":
        o = _order(db, args.get("order_id"))
        return {"order_id": args.get("order_id"), **o, "as_of": as_of} if o else \
            {"error": f"no order {args.get('order_id')}", "as_of": as_of}
    if name == "start_return":
        o = _order(db, args.get("order_id"))
        if not o:
            return {"error": f"no order {args.get('order_id')}", "as_of": as_of}
        codes = {i["code"] for i in o.get("items", [])}
        if args.get("item_code") not in codes:
            return {"error": f"order {args.get('order_id')} has no item {args.get('item_code')}: use one of its item codes",
                    "items": [{"code": i["code"], "title": i.get("title")} for i in o.get("items", [])], "as_of": as_of}
        if o.get("status") != "delivered":
            return {"error": f"order {args.get('order_id')} is '{o.get('status')}', not delivered yet", "as_of": as_of}
        return {"return_id": f"R-{args['order_id']}-{args['item_code']}", "label": "emailed to the customer",
                "as_of": as_of}
    if name == "escalate_to_human":
        return {"ticket": f"H-{abs(hash(args.get('reason', ''))) % 10000:04d}", "eta": "a human replies within 2 hours",
                "as_of": as_of}
    return {"error": f"no tool called {name}", "as_of": as_of}
