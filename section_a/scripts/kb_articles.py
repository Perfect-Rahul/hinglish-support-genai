"""Saathi Mart help-desk articles. Written out as data/docs/KB-001.md ... in this order.

Roughly a third are in Roman-script Hinglish, the way the Pune support team actually
writes macros. Keep topics distinct so kb_search has something real to rank.
"""

ARTICLES = [
# KB-001
"""# Refund policy: time windows

Saathi Mart refunds a claimed item only if the claim is raised inside its window, counted from the
delivery time shown on the order (delivered_at):

- Perishable items (milk, dahi, paneer, bread, fruit, vegetables, eggs, meat, fish): within 48 hours of delivery.
- All other items (staples, dry fruit, snacks, kitchenware, home care): within 7 days of delivery.

Claims raised after the window are politely declined. The agent should tell the customer the delivery time
and when the window closed. Late claims for perishables can still be logged as feedback for the dark store.
""",
# KB-002
"""# Damaged or spoiled items: how to report

If an item arrives broken, crushed, leaking, sour, rotten or smelling off, it is treated as a damaged item.

1. Ask the customer for the order ID and which item(s) are damaged, with quantity.
2. Photos help but are not mandatory for items under Rs 500.
3. Check the refund window (KB-001): 48 hours for perishables, 7 days for everything else.
4. The refund is the item price minus its share of any coupon (KB-008).

Damaged dahi, milk pouches, paneer, strawberries and fish are the most common claims from our Kothrud
and Baner stores during warm afternoons.
""",
# KB-003
"""# Missing items in an order

A missing item is one that was billed but not handed over. Ask which item and how many units are missing.

- If only some units or items are missing, refund those items (item price minus coupon share).
- If the whole order shows "delivered" but nothing reached the customer, treat it as a full-order refund:
  every item plus the delivery fee (KB-009).
- The same time windows apply (KB-001). Missing-item claims for perishables must come within 48 hours.

Rider notes and doorstep photos are checked by the ops team after the refund, not before.
""",
# KB-004
"""# Wrong item delivered

When the customer receives a different product (wrong brand, wrong size, wrong variant), refund the item that
was ordered and billed. The customer may keep the wrong item; we do not schedule a pickup for items under Rs 1,000.

The refund amount is the billed price of the ordered item minus its coupon share (KB-008). Time windows from
KB-001 still apply. Gold members with a valid membership get the money in the Saathi Wallet instantly (KB-007).
""",
# KB-005
"""# Late delivery

Every order is booked into a delivery slot (for example 6-8 pm). If the rider arrives after the slot ends, the
order is marked delivered_late.

- Apologise and share the actual delivery time.
- A late delivery on its own does not qualify for a refund under the refund rules.
- If perishables were spoiled because of the delay, log it as a damaged item claim (KB-002) within 48 hours.
- Repeated late deliveries to the same address are reported to the hub lead for slot planning.
""",
# KB-006
"""# Refund timelines and refund status

Where does the money go?

- Gold members with a valid membership: instant refund to the Saathi Wallet.
- Everyone else: refund to the original payment method. UPI and cards take 5-7 working days, depending on the bank.

To check status, look up the refund ID (for example R0xxx) and its created date. If it is older than 7 working
days and the customer still has not received it, share the refund ID so the customer can ask their bank,
and raise a payment-ops ticket.
""",
# KB-007
"""# Saathi Gold membership

Saathi Gold costs Rs 399 for 6 months. Benefits:

- Free delivery on orders above Rs 199.
- Instant refunds to the Saathi Wallet for approved claims.
- Priority slots during festival weeks.

Benefits apply only while the membership is valid, i.e. tier_valid_until is on or after the date of the request.
If the membership has lapsed, the customer is treated as a standard customer until they renew.
""",
# KB-008
"""# Coupons and refunds

When an order used a coupon, the discount is spread across all items in proportion to their price.
So an item that was 40% of the bill carries 40% of the coupon.

Example: bill Rs 1,000 with a Rs 100 coupon. A Rs 250 item carries Rs 25 of the coupon, so its refund is Rs 225.

For partial quantities, refund the same share per unit. The coupon itself is not re-issued.
""",
# KB-009
"""# Delivery fee refunds

The delivery fee is refunded only when the whole order is refunded (for example the entire order never arrived
or every item was damaged). For partial refunds the delivery fee stays charged.

Gold members do not pay a delivery fee on orders above Rs 199, so this mostly affects standard and silver customers.
""",
# KB-010
"""# When to escalate a claim

Hand the case to a senior support executive (do not approve it yourself) when:

- the claim amount is above Rs 5,000, or
- this would be the customer's 4th refund in the 30 days before the request.

Tell the customer that the claim is being reviewed by a senior executive and they will hear back within 24 hours.
Escalated cases are marked P1.
""",
# KB-011
"""# Refund kaise milega (Hinglish)

Customer ko simple shabdon me batayein:

- Perishable saman (doodh, dahi, paneer, sabzi, fal, ande, chicken, machli) ka refund delivery ke 48 ghante ke andar hi milta hai.
- Baaki saman (atta, dal, chawal, masale, bartan) ka refund 7 din ke andar.
- Refund amount = item ka price minus coupon ka hissa.
- Gold member hai aur membership valid hai to paisa turant Saathi Wallet me aa jayega, warna 5-7 working days me bank/UPI me.
""",
# KB-012
"""# Saman kharab ya toota hua aaya (Hinglish)

Agar item toota, phata, leak, sada hua, khatta ya badboo wala aaya hai to use damaged item maana jata hai.

- Order ID aur kaunsa item kharab hai, kitni quantity, yeh confirm karein.
- 48 ghante (perishable) ya 7 din (baaki items) ke andar complaint honi chahiye.
- Photo ho to accha hai, Rs 500 se kam ke item ke liye zaroori nahi.
""",
# KB-013
"""# Order late aaya? (Hinglish)

Har order ek slot me book hota hai. Rider slot ke baad pahunche to order "delivered_late" mark hota hai.

- Customer se maafi maangein aur actual delivery time batayein.
- Sirf late hone par refund nahi banta.
- Agar der ki wajah se doodh, dahi ya sabzi kharab ho gayi to 48 ghante ke andar damaged claim banayein.
""",
# KB-014
"""# Saathi Gold ke fayde (Hinglish)

Gold membership Rs 399 me 6 mahine ke liye. Fayde: Rs 199 se upar free delivery, approved claim par turant Wallet refund,
aur tyohar ke time priority slot. Membership expire ho gayi ho (tier_valid_until request ki date se pehle) to fayde nahi milte;
renew karne ke baad phir se milte hain.
""",
# KB-015
"""# Changing the delivery slot or address

- Slot change: open the order in the app and tap "Change slot" up to 60 minutes before the current slot starts.
  After that the order is already being packed and the slot cannot be changed.
- Address change: only within the same service area and before the order is packed. Otherwise cancel and re-order.
- Support agents can change the slot once on the customer's behalf if the app shows an error.
""",
# KB-016
"""# Cancelling an order

Orders can be cancelled free of charge until they are packed. The app shows "Cancel" while this is possible.
Prepaid orders cancelled before packing are refunded in full, including the delivery fee, to the original payment
method (or instantly to the Wallet for valid Gold members). Once the rider has picked up the order it cannot be cancelled;
the customer can refuse perishables at the door instead.
""",
# KB-017
"""# Payment failed but money deducted

If the payment page failed but the bank shows a debit, the order was not placed. The bank or UPI app reverses the
amount automatically, usually within 3-5 working days. Do not create a refund for this in the CRM. Ask for the UPI
reference number if the customer wants a written confirmation, and raise a payment-ops ticket after 5 working days.
""",
# KB-018
"""# Using the Saathi Wallet

Wallet balance can be used on any order and does not expire for 12 months. Wallet money cannot be moved back to a
bank account, except when the account is closed. Instant refunds for Gold members land here and show up as
"Refund credit" with the refund ID.
""",
# KB-019
"""# Where we deliver in Pune

Saathi Mart delivers from dark stores in Kothrud, Baner, Aundh, Viman Nagar, Kharadi, Hadapsar, Wakad, Hinjewadi,
Pimple Saudagar, Kalyani Nagar, Camp and Sinhagad Road. Some PCMC pockets beyond Ravet and Moshi are not covered yet.
We do not deliver outside Pune district.
""",
# KB-020
"""# Freshness promise for perishables

Fruit, vegetables, dairy, eggs, meat and fish travel in insulated crates from the dark store and reach most homes within
the slot. Dairy and meat should be refrigerated as soon as they arrive. If anything is not fresh on arrival, the customer
can claim within 48 hours of delivery (see KB-001 and KB-002).
""",
# KB-021
"""# Broken eggs and leaking milk pouches

Broken eggs: refund the tray the customer reports (one tray = the unit sold), minus coupon share.
Leaking milk or dahi pouches: refund the pouch. Both are perishables, so the claim must come within 48 hours of delivery.
Ask whether other items in the bag were soiled; if so they can be claimed too.
""",
# KB-022
"""# Expired or near-expiry products

An item delivered past its expiry date, or with less than one third of its shelf life left, is treated as a damaged item.
Ask for the batch or expiry date printed on the pack. Normal damaged-item windows apply.
""",
# KB-023
"""# Packaging and carry bags

Orders are packed in paper bags and reusable cloth bags in line with Pune Municipal Corporation plastic rules.
Customers can return clean Saathi cloth bags to the rider; each returned bag adds Rs 5 to the Wallet.
""",
# KB-024
"""# Bulk and party orders

Orders with bulk packs (25 kg rice bags, 15 L oil tins, festival hampers) are packed separately and may arrive in a second
vehicle. Any damage claim above Rs 5,000 on such orders must be escalated to a senior executive (KB-010).
""",
# KB-025
"""# Galat item aa gaya (Hinglish)

Order kuch aur kiya tha aur aaya kuch aur (alag brand, size ya variant)? Jo item order aur bill hua tha uska refund banta hai,
coupon ka hissa minus karke. Rs 1,000 se kam ka galat item customer rakh sakta hai, pickup nahi hota.
Time window wahi hai: perishable 48 ghante, baaki 7 din.
""",
# KB-026
"""# Item missing hai (Hinglish)

Bill me item tha par bag me nahi mila to missing item claim banta hai. Kaunsa item aur kitne units missing hain, confirm karein.
Agar pura order hi nahi mila to poore order ka refund delivery fee ke saath hota hai. Perishable missing item ki complaint
48 ghante ke andar honi chahiye.
""",
# KB-027
"""# Refund status kaise check karein (Hinglish)

Refund ID (jaise R0xxx) se CRM me refund dekhein: amount aur created date. Gold member ko turant Wallet me milta hai,
baaki customers ko 5-7 working days me bank ya UPI me. 7 working days ke baad bhi na mile to refund ID share karein
aur payment-ops ticket raise karein.
""",
# KB-028
"""# Support hours and languages

Chat support runs 7 am to 11 pm every day, in English, Hindi and Marathi. Calls are returned within 2 hours during
these hours. Messages after 11 pm are answered from 7 am the next morning, oldest first, with P1 cases first.
""",
# KB-029
"""# Delivery fee wapas milegi? (Hinglish)

Delivery fee tabhi wapas hoti hai jab poora order refund ho raha ho, jaise pura order nahi pahuncha ya saare items kharab the.
Ek-do item ke refund me delivery fee wapas nahi hoti.
""",
# KB-030
"""# Updating phone number or email

Customers can change their phone number from Profile > Account after an OTP check on both the old and new number.
If the old number is no longer active, support can update it after verifying the last two order IDs and the delivery address.
""",
# KB-031
"""# Festival-week delays

During Ganeshotsav, Diwali and New Year's Eve, road closures in the Peth areas, Camp and FC Road can push deliveries past the slot.
Slots are widened to 3 hours in these weeks and the app shows a banner. Delays in these weeks follow the normal late-delivery
article (KB-005).
""",
# KB-032
"""# Repeated refund claims

Customers with many refunds in a short time are not refused automatically. A 4th refund within 30 days goes to a
senior executive for review (KB-010). The agent should stay neutral and never accuse the customer of misuse.
""",
# KB-033
"""# Coupon aur refund (Hinglish)

Coupon ka discount saare items me unke price ke hisaab se baant diya jata hai. Jaise Rs 1,000 ke bill par Rs 100 coupon tha
aur Rs 250 ka item kharab nikla, to refund Rs 225 banega. Coupon dobara nahi milta.
""",
# KB-034
"""# Substitutions when an item is out of stock

If an item goes out of stock after the order is placed, the picker may substitute a similar item of the same or lower price,
only if the customer allowed substitutions at checkout. A substitute the customer did not agree to is handled as a wrong item (KB-004).
""",
]
