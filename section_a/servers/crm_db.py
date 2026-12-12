"""crm_db MCP server (stdio): read-only access to customers, orders and refunds in DATA_DB."""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from servers.common import connect, find_one, money, rows

app = MCPServer("crm_db", instructions="Saathi Mart CRM. Look up customers, their orders, order lines and refunds.")


def _order_summary(con, order: dict) -> dict:
    items = rows(con, "SELECT sku, name, perishable, qty, unit_price_inr FROM order_items WHERE order_id = ?",
                 (order["order_id"],))
    subtotal = sum(i["qty"] * i["unit_price_inr"] for i in items)
    return {**order, "items": items, "subtotal_inr": money(subtotal),
            "paid_inr": money(subtotal - (order.get("coupon_inr") or 0) + (order.get("delivery_fee_inr") or 0))}


@app.tool()
def customer_get(customer_id: str) -> dict:
    """Get a customer's profile (name, tier, tier_valid_until) and how many orders/refunds they have."""
    with connect() as con:
        cid, cust = find_one(con, "customers", "customer_id", customer_id)
        if not cust:
            return {"found": False, "customer_id": customer_id, "error": f"customer {customer_id} not found"}
        n_orders = con.execute("SELECT COUNT(*) FROM orders WHERE customer_id = ?", (cid,)).fetchone()[0]
        n_ref = con.execute("SELECT COUNT(*) FROM refunds r JOIN orders o USING(order_id) WHERE o.customer_id = ?",
                            (cid,)).fetchone()[0]
        return {"found": True, "customer": cust, "order_count": n_orders, "refund_count": n_ref}


@app.tool()
def orders_list(customer_id: str, limit: int = 10) -> dict:
    """List a customer's most recent orders (newest first) with their line items."""
    with connect() as con:
        cid, cust = find_one(con, "customers", "customer_id", customer_id)
        if not cust:
            return {"found": False, "customer_id": customer_id, "error": f"customer {customer_id} not found"}
        orders = rows(con, "SELECT * FROM orders WHERE customer_id = ? "
                           "ORDER BY COALESCE(delivered_at, '') DESC, order_id DESC LIMIT ?",
                      (cid, max(1, min(int(limit or 10), 50))))
        return {"found": True, "customer": cust, "orders": [_order_summary(con, o) for o in orders]}


@app.tool()
def order_get(order_id: str) -> dict:
    """Get one order: status, delivered_at, coupon, delivery fee, line items (sku, name, perishable, qty,
    unit price) and the customer's tier."""
    with connect() as con:
        oid, order = find_one(con, "orders", "order_id", order_id)
        if not order:
            return {"found": False, "order_id": order_id, "error": f"order {order_id} not found"}
        _, cust = find_one(con, "customers", "customer_id", order["customer_id"])
        return {"found": True, "order": _order_summary(con, order), "customer": cust}


@app.tool()
def refunds_list(customer_id: str | None = None, order_id: str | None = None,
                 refund_id: str | None = None) -> dict:
    """List refunds filtered by customer_id, order_id or refund_id (give at least one).
    Each refund has refund_id, order_id, amount_inr, created_at."""
    with connect() as con:
        base = ("SELECT r.refund_id, r.order_id, r.amount_inr, r.created_at, o.customer_id "
                "FROM refunds r JOIN orders o USING(order_id)")
        if refund_id:
            rid, ref = find_one(con, "refunds", "refund_id", refund_id)
            if not ref:
                return {"found": False, "refund_id": refund_id, "error": f"refund {refund_id} not found"}
            return {"found": True, "refunds": rows(con, base + " WHERE r.refund_id = ?", (rid,))}
        if order_id:
            oid, order = find_one(con, "orders", "order_id", order_id)
            if not order:
                return {"found": False, "order_id": order_id, "error": f"order {order_id} not found"}
            got = rows(con, base + " WHERE r.order_id = ? ORDER BY r.created_at", (oid,))
            return {"found": True, "order_id": oid, "refunds": got}
        if customer_id:
            cid, cust = find_one(con, "customers", "customer_id", customer_id)
            if not cust:
                return {"found": False, "customer_id": customer_id, "error": f"customer {customer_id} not found"}
            got = rows(con, base + " WHERE o.customer_id = ? ORDER BY r.created_at", (cid,))
            return {"found": True, "customer_id": cid, "refunds": got}
        return {"found": False, "error": "give customer_id, order_id or refund_id"}


if __name__ == "__main__":
    app.run()
