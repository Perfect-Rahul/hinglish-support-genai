"""refund_policy MCP server (stdio): applies the Saathi Mart refund rules to orders in DATA_DB."""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from servers import rules
from servers.common import connect, find_one, parse_as_of, rows

app = MCPServer("refund_policy", instructions=(
    "Saathi Mart refund rules: 48 h window for perishables, 7 days for other items, coupon shared pro rata, "
    "delivery fee only on whole-order refunds, instant wallet refund for active Gold, escalation above "
    "Rs 5,000 or on a 4th refund in 30 days. Always pass as_of (the request time)."))


def _load(order_id: str):
    con = connect()
    oid, order = find_one(con, "orders", "order_id", order_id)
    if not order:
        con.close()
        return None, None, None
    items = rows(con, "SELECT sku, name, perishable, qty, unit_price_inr FROM order_items WHERE order_id = ?",
                 (oid,))
    _, cust = find_one(con, "customers", "customer_id", order["customer_id"])
    con.close()
    return order, items, cust


@app.tool()
def check_refund_eligibility(order_id: str, items: list[Any] | None = None, as_of: str | None = None) -> dict:
    """Check whether items of an order are still inside their refund window at as_of.
    items: SKUs or item names the customer is claiming (omit to check every item).
    as_of: ISO 8601 request time, e.g. 2026-12-01T10:00:00+05:30."""
    order, lines, _ = _load(order_id)
    if not order:
        return {"found": False, "error": f"order {order_id} not found"}
    return {"found": True, **rules.eligibility(order, lines, parse_as_of(as_of), items)}


@app.tool()
def compute_refund_amount(order_id: str, items: list[Any] | None = None, whole_order: bool = False,
                          as_of: str | None = None) -> dict:
    """Compute the refund for claimed items: only items inside their window count, coupon is shared pro rata,
    delivery fee is added only for a whole-order refund. Also returns the refund method (instant wallet for
    active Gold). items: list of {"sku": "...", "qty": n} (or SKUs / names); set whole_order=true when the
    entire order is being refunded."""
    order, lines, cust = _load(order_id)
    if not order:
        return {"found": False, "error": f"order {order_id} not found"}
    return {"found": True, **rules.refund_amount(order, lines, cust, parse_as_of(as_of), items, bool(whole_order))}


@app.tool()
def escalation_check(claim_amount_inr: float, customer_id: str | None = None, order_id: str | None = None,
                     as_of: str | None = None) -> dict:
    """Decide whether a refund claim must be escalated to a senior executive: claim above Rs 5,000, or this
    would be the customer's 4th refund in the 30 days before as_of. Give customer_id or order_id."""
    con = connect()
    try:
        cid = None
        if customer_id:
            cid, _ = find_one(con, "customers", "customer_id", customer_id)
        if cid is None and order_id:
            _, order = find_one(con, "orders", "order_id", order_id)
            cid = order["customer_id"] if order else None
        if cid is None:
            return {"found": False, "error": "customer not found; pass a valid customer_id or order_id"}
        prior = rows(con, "SELECT r.refund_id, r.order_id, r.amount_inr, r.created_at FROM refunds r "
                          "JOIN orders o USING(order_id) WHERE o.customer_id = ?", (cid,))
    finally:
        con.close()
    return {"found": True, "customer_id": cid, **rules.escalation(prior, claim_amount_inr, parse_as_of(as_of))}


if __name__ == "__main__":
    app.run()
