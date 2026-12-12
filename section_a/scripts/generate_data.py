"""Build the Saathi Mart demo data: SQLite DB + help-desk articles.

    python scripts/generate_data.py            # writes data/saathi_mart.db and data/docs/KB-*.md

Two kinds of rows go into the DB:
  * "anchor" rows - hand-written customers/orders/refunds that the 20 eval cases
    in data/cases.jsonl point at. Their values are fixed so the expected refund
    amounts in the eval file stay valid.
  * filler rows - generated with a seeded RNG so the CRM looks like a real,
    messy store (cancelled orders, late slots, old refunds, expired Gold, ...).

Seed 58213 is arbitrary (the PIN-code-ish number of nothing in particular).
"""
from __future__ import annotations

import argparse
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from kb_articles import ARTICLES

SEED = 58213
IST = timezone(timedelta(hours=5, minutes=30))
ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------
# catalogue: sku, name, perishable, unit price (INR)
# --------------------------------------------------------------------------
CATALOGUE = [
    # dairy / bakery (perishable)
    ("SM-DY-101", "Toned Milk 1L Pouch", 1, 58), ("SM-DY-102", "Full Cream Milk 1L", 1, 72),
    ("SM-DY-103", "Fresh Paneer 200g", 1, 95), ("SM-DY-104", "Malai Dahi 400g", 1, 60),
    ("SM-DY-105", "Kesar Shrikhand 250g", 1, 140), ("SM-DY-106", "Salted Butter 500g", 1, 285),
    ("SM-DY-107", "Masala Taak 500ml", 1, 30), ("SM-BK-201", "Brown Bread 400g", 1, 50),
    ("SM-BK-202", "Ladi Pav (6 pcs)", 1, 30), ("SM-BK-204", "Eggless Mawa Cake 250g", 1, 160),
    ("SM-BK-203", "Khari Biscuits 200g", 0, 70), ("SM-BK-205", "Multigrain Toast 300g", 0, 85),
    # fruit & veg (perishable)
    ("SM-FR-301", "Nagpur Oranges 1kg", 1, 120), ("SM-FR-302", "Robusta Bananas 1 dozen", 1, 60),
    ("SM-FR-303", "Solapur Pomegranate 1kg", 1, 210), ("SM-FR-304", "Guava 500g", 1, 55),
    ("SM-FR-305", "Mahabaleshwar Strawberries 200g", 1, 110), ("SM-FR-306", "Nashik Green Grapes 500g", 1, 90),
    ("SM-VG-401", "Onion 2kg", 1, 70), ("SM-VG-402", "Potato 2kg", 1, 64), ("SM-VG-403", "Tomato 1kg", 1, 40),
    ("SM-VG-404", "Methi Bunch", 1, 20), ("SM-VG-405", "Coriander Bunch", 1, 15),
    ("SM-VG-406", "Green Chilli 100g", 1, 12), ("SM-VG-407", "Fresh Peas 500g", 1, 60),
    ("SM-VG-408", "Cauliflower 1 pc", 1, 45), ("SM-VG-409", "Lemon (6 pcs)", 1, 30),
    ("SM-VG-410", "Palak Bunch", 1, 25),
    # eggs, meat, fish (perishable)
    ("SM-MT-501", "Farm Eggs (12)", 1, 96), ("SM-MT-502", "Chicken Curry Cut 500g", 1, 210),
    ("SM-MT-503", "Surmai Steaks 500g", 1, 520), ("SM-MT-504", "Prawns Medium 250g", 1, 340),
    ("SM-MT-505", "Mutton Curry Cut 500g", 1, 420),
    # staples (non-perishable)
    ("SM-ST-601", "Indrayani Rice 5kg", 0, 425), ("SM-ST-602", "Basmati Rice 5kg", 0, 690),
    ("SM-ST-603", "Chakki Atta 10kg", 0, 465), ("SM-ST-604", "Toor Dal 1kg", 0, 165),
    ("SM-ST-605", "Moong Dal 1kg", 0, 150), ("SM-ST-606", "Kanda-Lasun Masala 200g", 0, 95),
    ("SM-ST-607", "Goda Masala 100g", 0, 70), ("SM-ST-608", "Groundnut Oil 5L", 0, 1050),
    ("SM-ST-609", "Cow Ghee 1L", 0, 720), ("SM-ST-610", "Kolhapuri Jaggery 1kg", 0, 85),
    ("SM-ST-611", "Thick Poha 1kg", 0, 75), ("SM-ST-612", "Sabudana 500g", 0, 60),
    ("SM-ST-613", "Sugar 5kg", 0, 230), ("SM-ST-614", "Tea Powder 500g", 0, 260),
    ("SM-ST-615", "Filter Coffee 500g", 0, 340),
    # snacks & dry fruit (non-perishable)
    ("SM-SN-701", "Bhakarwadi 250g", 0, 90), ("SM-SN-702", "Pohe Chivda 400g", 0, 110),
    ("SM-SN-703", "Shengdana Ladoo 250g", 0, 120), ("SM-SN-704", "Dark Chocolate 100g", 0, 150),
    ("SM-SN-705", "Masala Peanuts 200g", 0, 60), ("SM-DF-751", "Cashews W240 1kg", 0, 1150),
    ("SM-DF-752", "Almonds 1kg", 0, 980), ("SM-DF-753", "Kesar Saffron 2g", 0, 520),
    ("SM-DF-754", "Salted Pista 500g", 0, 640),
    # home & kitchen (non-perishable)
    ("SM-HK-801", "Dishwash Gel 750ml", 0, 199), ("SM-HK-802", "Floor Cleaner 1L", 0, 175),
    ("SM-HK-803", "Steel Scrubber (3)", 0, 45), ("SM-HK-804", "Garbage Bags (30)", 0, 120),
    ("SM-HK-805", "Copper Bottle 1L", 0, 899), ("SM-HK-806", "Non-stick Tawa 28cm", 0, 1290),
    ("SM-HK-807", "Pressure Cooker 5L", 0, 2450), ("SM-HK-808", "Mixer Jar 1.5L", 0, 1599),
    ("SM-PC-851", "Neem Soap (4)", 0, 140), ("SM-PC-852", "Coconut Hair Oil 500ml", 0, 210),
    ("SM-PC-853", "Toothpaste 150g", 0, 98),
    # bulk / party packs (non-perishable)
    ("SM-BL-901", "Basmati Rice 25kg Bag", 0, 3150), ("SM-BL-902", "Groundnut Oil 15L Tin", 0, 2850),
    ("SM-BL-903", "Diwali Dry-fruit Hamper", 0, 2499),
]
SKU = {c[0]: c for c in CATALOGUE}

FIRST = ["Aarav", "Ishita", "Omkar", "Gauri", "Yash", "Mrunal", "Kabir", "Sayali", "Pranav", "Anushka",
         "Tejas", "Rutuja", "Imran", "Zoya", "Devendra", "Shalini", "Kunal", "Revati", "Abhijit", "Prachi",
         "Swapnil", "Ananya", "Faisal", "Madhura", "Chinmay", "Lavanya", "Jatin", "Nikita", "Rehan", "Bhakti",
         "Sameer", "Asmita", "Hrishikesh", "Vaishnavi", "Mihir", "Tanmayi", "Ashwin", "Sneha", "Parth", "Ruchi",
         "Vedant", "Shruti", "Aniket", "Dhanashree", "Saurabh", "Komal", "Akshay", "Manasi", "Nilesh", "Ira"]
LAST = ["Apte", "Bapat", "Chitale", "Dandekar", "Ekbote", "Fernandes", "Godbole", "Hegde", "Inamdar",
        "Joglekar", "Karve", "Lele", "Mhatre", "Nagarkar", "Oak", "Paranjpe", "Rajwade", "Sathe", "Tilak",
        "Vaidya", "Shinde", "Pawar", "Khan", "D'Souza", "Nair", "Reddy", "Agarwal", "Bhatt", "Chavan",
        "Dixit", "Gupta", "Kamble", "Mehta", "Pillai", "Sawant", "Thakur", "Wadia", "Banerjee", "Gill", "Rao"]


def ts(s: str) -> str:
    """Normalise a 'YYYY-MM-DD HH:MM' IST string to ISO 8601 with +05:30."""
    return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=IST).isoformat()


# --------------------------------------------------------------------------
# anchor rows used by data/cases.jsonl (do not edit without updating cases)
# --------------------------------------------------------------------------
ANCHOR_CUSTOMERS = [
    ("C1123", "Ketaki Joshi", "standard", None),
    ("C1188", "Farhan Shaikh", "silver", "2027-04-30"),
    ("C1205", "Pooja Kulkarni", "standard", None),
    ("C1131", "Arjun Menon", "gold", "2027-03-31"),
    ("C1159", "Sana Qureshi", "standard", None),
    ("C1112", "Rohan Deshpande", "gold", "2027-01-15"),
    ("C1176", "Meera Iyer", "gold", "2026-11-15"),       # Gold has lapsed
    ("C1219", "Vikram Patil", "silver", "2027-02-28"),
    ("C1140", "Nikhil Bhosale", "standard", None),        # 3 refunds already this month
    ("C1194", "Aditi Rane", "silver", "2027-02-28"),      # 2 refunds this month
    ("C1167", "Tanvi Gokhale", "standard", None),
    ("C1209", "Siddharth Kale", "standard", None),
    ("C1152", "Harshada More", "silver", "2027-06-30"),
    ("C1128", "Gaurav Jadhav", "standard", None),
    ("C1183", "Neha Wagh", "standard", None),
]

# order_id, customer_id, delivered_at, status, coupon, delivery_fee, [(sku, qty)]
ANCHOR_ORDERS = [
    ("O5172", "C1123", "2026-11-30 19:40", "delivered", 50, 0,
     [("SM-FR-305", 2), ("SM-DY-104", 1), ("SM-ST-604", 1), ("SM-ST-611", 1)]),
    ("O5096", "C1188", "2026-11-28 20:15", "delivered", 0, 25,
     [("SM-MT-502", 1), ("SM-MT-501", 1), ("SM-ST-614", 1)]),
    ("O5061", "C1188", "2026-11-24 18:30", "delivered", 0, 0,
     [("SM-DY-106", 1), ("SM-FR-302", 1)]),
    ("O5243", "C1205", "2026-11-27 12:30", "delivered", 150, 0,
     [("SM-HK-807", 1), ("SM-HK-802", 1), ("SM-VG-405", 2)]),
    ("O5034", "C1131", "2026-11-22 09:10", "delivered", 0, 0,
     [("SM-HK-806", 1), ("SM-HK-801", 1)]),
    ("O5281", "C1159", "2026-11-30 21:05", "delivered", 20, 35,
     [("SM-BK-202", 2), ("SM-MT-501", 1), ("SM-SN-701", 1)]),
    ("O5150", "C1112", "2026-11-30 11:20", "delivered", 100, 0,
     [("SM-ST-602", 1), ("SM-ST-603", 1), ("SM-ST-607", 1)]),
    ("O5207", "C1176", "2026-11-29 18:00", "delivered", 75, 0,
     [("SM-DY-103", 2), ("SM-VG-404", 1), ("SM-ST-608", 1)]),
    ("O5266", "C1219", "2026-11-29 16:45", "delivered", 200, 0,
     [("SM-BL-901", 1), ("SM-BL-902", 1), ("SM-DF-751", 1)]),
    ("O5011", "C1140", "2026-11-05 10:20", "delivered", 0, 25, [("SM-FR-303", 1), ("SM-VG-403", 1)]),
    ("O5044", "C1140", "2026-11-13 19:10", "delivered", 0, 25, [("SM-DY-102", 2), ("SM-BK-201", 1)]),
    ("O5102", "C1140", "2026-11-24 08:45", "delivered", 0, 0, [("SM-MT-505", 1), ("SM-VG-401", 1)]),
    ("O5225", "C1140", "2026-11-30 08:30", "delivered", 0, 25,
     [("SM-VG-410", 2), ("SM-VG-403", 1), ("SM-ST-613", 1)]),
    ("O4988", "C1194", "2026-10-19 17:30", "delivered", 0, 0, [("SM-FR-306", 1), ("SM-DY-101", 2)]),
    ("O5052", "C1194", "2026-11-09 12:00", "delivered", 0, 25, [("SM-MT-504", 1), ("SM-VG-409", 1)]),
    ("O5121", "C1194", "2026-11-26 20:20", "delivered", 0, 0, [("SM-BK-204", 1), ("SM-FR-301", 1)]),
    ("O5233", "C1194", "2026-11-30 13:10", "delivered", 30, 25,
     [("SM-MT-501", 2), ("SM-BK-201", 1), ("SM-SN-705", 1)]),
    ("O5258", "C1167", "2026-11-30 22:40", "delivered_late", 0, 25,
     [("SM-VG-401", 1), ("SM-VG-402", 1), ("SM-VG-409", 1)]),
    ("O5269", "C1209", "2026-11-30 17:25", "delivered", 0, 25,
     [("SM-FR-303", 1), ("SM-FR-301", 1), ("SM-FR-302", 1), ("SM-VG-408", 1)]),
    ("O5239", "C1152", "2026-11-30 10:05", "delivered", 60, 0,
     [("SM-ST-601", 1), ("SM-ST-604", 2), ("SM-ST-610", 1), ("SM-VG-405", 1)]),
    ("O5297", "C1128", "2026-12-01 10:30", "delivered", 0, 0, [("SM-MT-503", 1), ("SM-VG-409", 1)]),
    ("O5185", "C1183", "2026-11-28 09:00", "delivered", 50, 0,
     [("SM-DY-104", 1), ("SM-HK-805", 1), ("SM-PC-853", 1)]),
]

# refund_id, order_id, amount, created_at
ANCHOR_REFUNDS = [
    ("R0711", "O5011", 210.0, "2026-11-06 11:05"),
    ("R0724", "O5044", 144.0, "2026-11-14 09:40"),
    ("R0738", "O5102", 420.0, "2026-11-25 13:15"),
    ("R0703", "O4988", 90.0, "2026-10-20 16:00"),   # older than 30 days for the 01-Dec cases
    ("R0729", "O5052", 340.0, "2026-11-10 10:30"),
    ("R0745", "O5121", 160.0, "2026-11-27 12:10"),
    ("R0752", "O5061", 145.5, "2026-11-26 15:00"),
]


def build(db_path: Path, docs_dir: Path, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE customers(customer_id TEXT PRIMARY KEY, name TEXT NOT NULL,
            tier TEXT NOT NULL CHECK (tier IN ('gold','silver','standard')), tier_valid_until TEXT);
        CREATE TABLE orders(order_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
            delivered_at TEXT, status TEXT NOT NULL, coupon_inr REAL NOT NULL DEFAULT 0,
            delivery_fee_inr REAL NOT NULL DEFAULT 0);
        CREATE TABLE order_items(order_id TEXT NOT NULL REFERENCES orders(order_id), sku TEXT NOT NULL,
            name TEXT NOT NULL, perishable INTEGER NOT NULL CHECK (perishable IN (0,1)),
            qty INTEGER NOT NULL, unit_price_inr REAL NOT NULL);
        CREATE TABLE refunds(refund_id TEXT PRIMARY KEY, order_id TEXT NOT NULL REFERENCES orders(order_id),
            amount_inr REAL NOT NULL, created_at TEXT NOT NULL);
        CREATE INDEX ix_orders_customer ON orders(customer_id);
        CREATE INDEX ix_items_order ON order_items(order_id);
        CREATE INDEX ix_refunds_order ON refunds(order_id);
        """
    )

    customers, orders, items, refunds = [], [], [], []
    used_c = {c[0] for c in ANCHOR_CUSTOMERS}
    used_o = {o[0] for o in ANCHOR_ORDERS}
    used_r = {r[0] for r in ANCHOR_REFUNDS}

    customers += ANCHOR_CUSTOMERS
    for oid, cid, when, status, coupon, fee, lines in ANCHOR_ORDERS:
        orders.append((oid, cid, ts(when), status, coupon, fee))
        for sku, qty in lines:
            _, name, per, price = SKU[sku]
            items.append((oid, sku, name, per, qty, price))
    for rid, oid, amt, when in ANCHOR_REFUNDS:
        refunds.append((rid, oid, amt, ts(when)))

    # ---- filler customers --------------------------------------------------
    filler_c = []
    names_seen = {c[1] for c in ANCHOR_CUSTOMERS}
    cid_pool = [f"C{n}" for n in range(1101, 1261) if f"C{n}" not in used_c]
    rng.shuffle(cid_pool)
    for cid in sorted(cid_pool[:125]):
        while True:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if name not in names_seen:
                names_seen.add(name)
                break
        tier = rng.choices(["gold", "silver", "standard"], weights=[16, 27, 57])[0]
        valid = None
        if tier != "standard":
            valid = (datetime(2026, 5, 1) + timedelta(days=rng.randint(0, 420))).date().isoformat()
        filler_c.append((cid, name, tier, valid))
    customers += filler_c

    # ---- filler orders -----------------------------------------------------
    oid_pool = [f"O{n}" for n in range(4901, 5341) if f"O{n}" not in used_o]
    rng.shuffle(oid_pool)
    oid_pool = sorted(oid_pool[:318])
    start = datetime(2026, 8, 3, tzinfo=IST)
    span_min = int((datetime(2026, 12, 11, 22, 0, tzinfo=IST) - start).total_seconds() // 60)
    filler_orders = []
    for oid in oid_pool:
        cust = rng.choice(filler_c)
        when = start + timedelta(minutes=rng.randint(0, span_min))
        when = when.replace(minute=(when.minute // 5) * 5, second=0)
        if not 7 <= when.hour <= 22:
            when = when.replace(hour=rng.randint(7, 22))
        status = rng.choices(["delivered", "delivered_late", "cancelled", "refunded", "out_for_delivery"],
                             weights=[77, 10, 6, 4, 3])[0]
        if status == "out_for_delivery" and when < datetime(2026, 12, 10, tzinfo=IST):
            status = "delivered"
        lines = rng.sample(CATALOGUE, k=rng.choices([1, 2, 3, 4, 5, 6, 7], weights=[8, 16, 22, 21, 15, 11, 7])[0])
        subtotal = 0
        for sku, name, per, price in lines:
            qty = rng.choices([1, 2, 3, 4], weights=[64, 24, 8, 4])[0] if price < 600 else 1
            items.append((oid, sku, name, per, qty, price))
            subtotal += qty * price
        coupon = rng.choices([0, 25, 40, 50, 75, 100, 150], weights=[58, 9, 8, 10, 6, 6, 3])[0]
        coupon = min(coupon, int(subtotal * 0.3))
        fee = 0 if subtotal >= 499 else rng.choice([25, 35, 49])
        delivered = None if status in ("cancelled", "out_for_delivery") else when.isoformat()
        orders.append((oid, cust[0], delivered, status, coupon, fee))
        filler_orders.append((oid, cust[0], when, status, subtotal - coupon))

    # ---- filler refunds ----------------------------------------------------
    rid_pool = iter(f"R{n:04d}" for n in range(601, 1000) if f"R{n:04d}" not in used_r)
    for oid, cid, when, status, net in filler_orders:
        if status == "refunded":
            amt = round(net, 2)
        elif status in ("delivered", "delivered_late") and rng.random() < 0.15:
            amt = round(net * rng.choice([0.08, 0.12, 0.2, 0.25, 0.33, 0.5]), 2)
        else:
            continue
        created = when + timedelta(hours=rng.randint(3, 60), minutes=rng.choice([0, 10, 25, 40, 55]))
        refunds.append((next(rid_pool), oid, max(amt, 12.0), created.isoformat()))

    con.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)
    con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)
    con.executemany("INSERT INTO refunds VALUES (?,?,?,?)", sorted(refunds))
    con.commit()
    con.close()

    # ---- help-desk articles -----------------------------------------------
    docs_dir.mkdir(parents=True, exist_ok=True)
    for old in docs_dir.glob("KB-*.md"):
        old.unlink()
    for i, text in enumerate(ARTICLES, start=1):
        (docs_dir / f"KB-{i:03d}.md").write_text(text.strip() + "\n", encoding="utf-8")

    return {"customers": len(customers), "orders": len(orders), "order_items": len(items),
            "refunds": len(refunds), "kb_articles": len(ARTICLES)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "saathi_mart.db"))
    ap.add_argument("--docs", default=str(ROOT / "data" / "docs"))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    stats = build(Path(a.db), Path(a.docs), a.seed)
    total = sum(v for k, v in stats.items() if k != "kb_articles")
    print(f"wrote {a.db}: {stats} -> {total} DB rows")


if __name__ == "__main__":
    main()
