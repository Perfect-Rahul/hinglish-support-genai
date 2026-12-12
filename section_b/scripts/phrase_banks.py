"""Hand-written phrase banks for the Hinglish order-complaint generator.

Template syntax for the core complaint sentences:   "<S>|<tags>|<text>"
  S     U = calm/factual (usable for any sentiment; tone is added separately)
        N = only for negative messages, P = only for positive messages
  tags  comma separated, optional:
        c=food+grocery   only for these shop categories
        np / no / na / nc   this template cannot be used when product / order /
                            amount / city is present (it would read oddly)
  text  {product} {order} {amount} {city} are labelled slots; everything else
        ({app} {wrong} {day} {days} {damage} ...) is filler.

All shop names below are invented. Products are generic (no brand names).
"""

# --------------------------------------------------------------------------- shops
# (name, category, order-id style, short code used inside ids)
APPS = [
    ("JhatPat Basket", "grocery", "hash_dash", "JB"),
    ("Mandi Now", "grocery", "ord_digits", "MN"),
    ("Sabzi Sawaari", "grocery", "ordno", "SS"),
    ("Gully Grocer", "grocery", "code_year", "GLY"),
    ("Kirana Kaka", "grocery", "hash_dash", "KK"),
    ("Dabba Dash", "food", "hash_alnum", "DD"),
    ("TiffinTrain", "food", "od_long", "TT"),
    ("Chatpata Express", "food", "ordno", "CE"),
    ("Thali Tracks", "food", "ord_digits", "TH"),
    ("DawaDost", "pharmacy", "slash", "DWD"),
    ("MedsMitra", "pharmacy", "ord_digits", "MM"),
    ("Sehat Sathi", "pharmacy", "hash_alnum", "SH"),
    ("Pehnava", "fashion", "od_long", "PH"),
    ("Rangrez Lane", "fashion", "hash_dash", "RL"),
    ("Kurta Kothi", "fashion", "code_year", "KKT"),
    ("TechTokri", "electronics", "dash_groups", "TK"),
    ("Bijli Bazaar", "electronics", "od_long", "BB"),
    ("Gadget Gali", "electronics", "alnum", "GG"),
    ("Ghar Sajao", "home", "code_year", "GSJ"),
    ("Bartan Wale", "home", "alnum", "BW"),
    ("Thaila", "mixed", "ord_digits", "TL"),
    ("Sasta Sandook", "mixed", "slash", "SSD"),
]

CATEGORIES = ["grocery", "food", "pharmacy", "fashion", "electronics", "home"]

# --------------------------------------------------------------------------- products
# "name|min price|max price"
PRODUCTS = {
    "grocery": [
        "Kanda Poha 1kg|45|95", "jowar atta 5kg|210|340", "toor dal 2kg|260|420",
        "Sona Masoori rice 10kg|620|980", "cold pressed groundnut oil 1L|240|390",
        "Mysore Pak box|280|650", "kaju katli 500g|450|780", "masala chai 250g|120|260",
        "paneer 200g|80|120|fresh", "desi ghee 1L|560|820", "sabudana 500g|55|110", "besan 1kg|90|150",
        "Kashmiri rajma 1kg|160|260", "jaggery powder 1kg|90|170", "chana sattu 500g|70|140",
        "Nagpur oranges 2kg|140|260|fresh", "Alphonso mangoes (1 dozen)|650|1400|fresh",
        "virgin coconut oil 500ml|230|420", "roasted makhana 250g|190|360", "bajra atta 2kg|90|160",
        "Bikaneri bhujia 1kg|210|330", "ragi flour 1kg|70|130", "filter coffee powder 500g|260|480",
        "idli rava 1kg|60|110", "basmati rice 5kg|480|890", "kachi ghani mustard oil 1L|170|260",
        "dry fruits combo 1kg|780|1600", "khakhra pack of 4|160|280", "Assam tea leaves 500g|210|420",
        "methi thepla pack|90|160", "organic honey 500g|220|450", "poha chivda 400g|80|150",
    ],
    "food": [
        "paneer butter masala combo|220|380", "veg thali|150|290", "chicken biryani (full)|260|480",
        "2 masala dosa|140|240", "chole bhature|120|220", "pav bhaji|110|210",
        "steamed momos (12 pcs)|120|220", "rajma chawal bowl|130|230", "misal pav|90|170",
        "Hyderabadi dum biryani|280|520", "litti chokha|110|190", "fish curry meal|240|420",
        "dal makhani with butter naan|210|360", "paneer kathi roll combo|160|280",
        "rasmalai (4 pcs)|120|220", "gulab jamun tub 1kg|260|420", "mutton rogan josh|340|620",
        "veg pulao with raita|160|260", "egg curry rice|140|240", "family pizza (veg supreme)|420|780",
        "malabar parotta with veg kurma|170|290", "kadhi chawal|110|190",
    ],
    "pharmacy": [
        "paracetamol 650 strip|30|60", "ORS sachets (pack of 10)|180|320", "digital BP monitor|1450|2600|electronics",
        "glucometer strips (50)|650|1150", "digital thermometer|180|420|electronics", "multivitamin tablets (60)|320|780",
        "cough syrup 100ml|95|180", "N95 masks (pack of 5)|190|420|generic", "knee support brace|380|890|fashion",
        "baby diapers M (72 pcs)|899|1499", "hand sanitiser 500ml|120|240", "insulin cooling pouch|650|1250|generic",
        "vitamin D3 sachets (4)|110|220", "pulse oximeter|899|1799|electronics", "hot water bag|230|480|generic",
        "antiseptic liquid 500ml|190|310", "protein powder 1kg|1450|2600", "nebuliser machine|1600|3200|electronics",
    ],
    "fashion": [
        "kurta set|899|2499", "cotton kurti (L)|499|1299", "Banarasi silk saree|2499|7999",
        "men's Nehru jacket|1199|2999", "Kolhapuri chappals size 8|599|1499|footwear", "lehenga choli|2999|8999",
        "linen shirt (M)|899|1899", "denim jeans 32|999|2199", "running shoes size 9|1499|3999|footwear",
        "phulkari dupatta|499|1499", "bandhgala blazer|2999|6999", "kids ethnic set|799|1899",
        "sports socks (pack of 6)|299|599|generic", "chikankari kurta|1099|2799", "woollen shawl|899|2499",
        "jutti pair size 7|599|1299|footwear", "track pants (XL)|599|1299", "cotton nightsuit set|699|1499",
    ],
    "electronics": [
        "phone cover|199|599|generic", "Type-C fast charger|499|1499", "bluetooth neckband|799|1999",
        "20000mAh power bank|1199|2499", "smartwatch|1999|5999", "wireless mouse|399|999",
        "tempered glass screen guard|149|399|generic", "LED bulb pack of 4|299|599", "750W mixer grinder|2499|4999",
        "1.5L electric kettle|699|1499", "ceiling fan|1799|3999", "induction cooktop|1899|3499",
        "4L air fryer|3499|6999", "laptop backpack|899|2199|fashion", "32 inch smart TV|10999|16999",
        "beard trimmer|899|1999", "steam iron|1199|2499", "wifi router|1299|2999", "earbuds|1299|3499",
        "55 inch 4K TV|32999|54990", "5 star split AC 1.5 ton|34990|52990", "front load washing machine|28990|46990",
    ],
    "home": [
        "5L aluminium pressure cooker|1199|2299", "steel dinner set (24 pcs)|1499|3499", "non-stick tawa|499|1199",
        "double bedsheet with 2 pillow covers|599|1499|fashion", "pooja thali set|399|999|generic", "copper water bottle 1L|499|1199",
        "storage containers (set of 6)|399|899", "yoga mat|399|999|generic", "blackout curtains (2 pcs)|799|1799|fashion",
        "wall clock|399|1199|electronics", "cotton towel set|499|1199|fashion", "3L kadai with lid|699|1499", "masala dabba|399|899",
        "plastic chairs (set of 4)|1599|2999|generic", "water purifier filter|499|1299|generic", "brass diya set|299|799|generic",
        "cast iron skillet|899|1999", "folding laundry stand|999|2199|generic",
    ],
}

# --------------------------------------------------------------------------- cities
CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Pune", "Ahmedabad",
    "Jaipur", "Lucknow", "Nagpur", "Indore", "Bhopal", "Surat", "Vadodara", "Baroda", "Kochi", "Coimbatore",
    "Mysuru", "Mangaluru", "Guwahati", "Dehradun", "Siliguri", "Ranchi", "Jalandhar", "Ludhiana", "Amritsar",
    "Udaipur", "Jodhpur", "Bhubaneswar", "Cuttack", "Patna", "Varanasi", "Prayagraj", "Kanpur", "Agra",
    "Meerut", "Noida", "Gurugram", "Chandigarh", "Shimla", "Raipur", "Jabalpur", "Gwalior", "Nashik",
    "Kolhapur", "Hubballi", "Thiruvananthapuram", "Madurai", "Tiruchirappalli", "Vijayawada",
    "Visakhapatnam", "Rajkot", "Bareilly", "Jammu", "Durgapur", "Puducherry", "Panaji",
    "Haldwani", "Silchar", "Jamnagar", "Warangal", "Belagavi", "Kozhikode",
]
# Only ever used in the test split (checks that the model copies unseen city names).
TEST_ONLY_CITIES = {"Haldwani", "Silchar", "Jamnagar", "Warangal", "Belagavi", "Kozhikode"}

LOCALITIES = {
    "Nagpur": ["Dharampeth", "Sitabuldi", "Manish Nagar"], "Indore": ["Vijay Nagar", "Palasia"],
    "Pune": ["Kothrud", "Baner", "Hadapsar"], "Kochi": ["Kakkanad", "Edappally"],
    "Guwahati": ["Dispur", "Beltola", "Zoo Road"], "Dehradun": ["Rajpur Road", "Prem Nagar"],
    "Jaipur": ["Malviya Nagar", "Vaishali Nagar"], "Lucknow": ["Gomti Nagar", "Hazratganj", "Aliganj"],
    "Coimbatore": ["RS Puram", "Saibaba Colony"], "Bhubaneswar": ["Saheed Nagar", "Patia"],
    "Ranchi": ["Lalpur", "Kanke Road"], "Vadodara": ["Alkapuri", "Gotri"], "Mysuru": ["Kuvempunagar"],
    "Siliguri": ["Pradhan Nagar", "Hakimpara"], "Jalandhar": ["Model Town"], "Udaipur": ["Fatehpura"],
    "Patna": ["Boring Road", "Kankarbagh"], "Surat": ["Adajan", "Vesu"], "Bhopal": ["Arera Colony"],
    "Chandigarh": ["Sector 22", "Sector 35"], "Hyderabad": ["Kukatpally", "Madhapur"],
    "Bengaluru": ["Indiranagar", "HSR Layout", "Whitefield"], "Mumbai": ["Andheri West", "Thane West"],
    "Delhi": ["Laxmi Nagar", "Dwarka Sector 7"], "Chennai": ["Velachery", "Anna Nagar"],
    "Kolkata": ["Salt Lake", "Behala"], "Ahmedabad": ["Satellite", "Maninagar"], "Noida": ["Sector 62"],
    "Gurugram": ["DLF Phase 3", "Sohna Road"], "Raipur": ["Shankar Nagar"], "Madurai": ["KK Nagar"],
}

# Writer gender is fixed per message so Hindi verb endings (raha/rahi) and the
# sign-off name agree.
NAMES = {
    "m": ["Rohit", "Farhan", "Arjun", "Imran", "Vikram", "Joseph", "Harish", "Siddharth", "Kabir", "Rahul",
          "Mohit", "Abdul", "Dev", "Anirudh", "Prakash", "Bikram", "Tenzing", "Gurpreet"],
    "f": ["Ananya", "Lakshmi", "Priyanka", "Sneha", "Meenakshi", "Ayesha", "Pooja", "Nandini", "Divya",
          "Sanjana", "Bhavna", "Kavya", "Ritu", "Shreya", "Deepa", "Zoya", "Nisha", "Manpreet"],
}
HI_GENDER = [("raha hoon", "rahi hoon"), ("karta hoon", "karti hoon"), ("hota hoon", "hoti hoon"),
             ("gaya hoon", "gayi hoon"), ("karunga", "karungi"), ("rehta hoon", "rehti hoon"),
             ("dunga", "dungi")]

# --------------------------------------------------------------------------- damage phrases
DAMAGE = {
    "en": {
        "grocery": ["the packet was torn and half of it spilled in the bag", "the bottle was leaking and everything got oily",
                    "it smells stale and there are insects inside", "the box was crushed and the contents are spoilt",
                    "it is past the expiry date"],
        "food": ["the container leaked all over the bag", "the seal was open and the gravy had spilled",
                 "the food smelled stale", "the box was squashed and everything was mixed up"],
        "pharmacy": ["the bottle seal was broken", "the strip was crushed and the tablets are powdered",
                     "the box was wet and the packaging is damaged", "it is past the expiry date"],
        "fashion": ["there is a big tear near the stitching", "the colour has run and there are stains",
                    "a button is missing and the zip is broken", "it looks used and has a stain on it"],
        "electronics": ["it does not switch on at all", "there is a crack on the body",
                        "the box was dented and something rattles inside", "it stopped working within an hour"],
        "home": ["the lid is cracked", "there is a deep dent on the body", "one piece arrived broken",
                 "the handle came off on first use"],
    },
    "hi": {
        "grocery": ["packet phata hua tha aur aadha bag mein bikhra tha", "bottle leak ho rahi thi, sab tel tel ho gaya",
                    "isme se badboo aa rahi hai aur keede hain", "box pichka hua tha aur andar ka saman kharab hai",
                    "expiry date nikal chuki hai"],
        "food": ["dabba leak ho gaya, poore bag mein gravy", "seal khula tha aur khana gir gaya tha",
                 "khane se basi smell aa rahi thi", "box pichka hua tha, sab mix ho gaya"],
        "pharmacy": ["bottle ki seal tooti hui thi", "strip dabi hui thi, goliyan toot gayi",
                     "box geela tha aur packing kharab", "expiry date nikal chuki hai"],
        "fashion": ["silai ke paas bada sa ched hai", "rang nikal gaya hai aur daag lage hain",
                    "button gayab hai aur zip tooti hai", "pehna hua lag raha hai, daag bhi hai"],
        "electronics": ["on hi nahi ho raha", "body pe crack hai", "box daba hua tha, andar kuch khadak raha hai",
                        "ek ghante mein band ho gaya"],
        "home": ["dhakkan crack hai", "body pe gehra dent hai", "ek piece toota hua aaya",
                 "pehli baar mein hi handle nikal gaya"],
    },
}
for _lang, _extra in {
    "en": {"fresh": ["half of them are rotten", "it smells bad and is spoilt", "they are squashed and leaking"],
           "generic": ["one piece arrived broken", "the box was badly crushed and the item is damaged",
                       "there is a big crack on it", "it is scratched all over"],
           "footwear": ["the sole has come off", "one of them has a big tear", "the stitching on one side is open"]},
    "hi": {"fresh": ["aadhe sade hue hain", "badboo aa rahi hai, kharab ho gaya", "sab pichke hue aur geele hain"],
           "generic": ["ek piece toota hua aaya", "box bahut daba hua tha aur item kharab hai",
                       "us pe bada crack hai", "poora scratch se bhara hai"],
           "footwear": ["sole nikal gaya hai", "ek pair phata hua hai", "ek side ki silai khuli hai"]},
}.items():
    DAMAGE[_lang].update(_extra)

DAMAGED_ADJ = {
    "en": {"grocery": ["spoilt", "leaking", "crushed", "torn open", "stale"],
           "food": ["spilled", "stale", "leaking", "squashed"],
           "pharmacy": ["damaged", "crushed", "broken", "leaking", "tampered"],
           "fashion": ["torn", "stained", "damaged", "ripped"],
           "electronics": ["broken", "cracked", "dented", "dead", "damaged"],
           "home": ["broken", "cracked", "dented", "chipped", "damaged"],
           "fresh": ["rotten", "spoilt", "squashed"], "generic": ["broken", "damaged", "cracked", "scratched"],
           "footwear": ["torn", "damaged", "scuffed"]},
    "hi": {"grocery": ["kharab", "leak hota hua", "pichka hua", "phata hua", "sada hua"],
           "food": ["gira hua", "basi", "leak hota hua", "pichka hua"],
           "pharmacy": ["toota hua", "kharab", "daba hua", "leak hota hua"],
           "fashion": ["phata hua", "daag wala", "kharab", "faded"],
           "electronics": ["toota hua", "crack wala", "kharab", "dead", "pichka hua"],
           "home": ["toota hua", "crack wala", "pichka hua", "kharab"],
           "fresh": ["sada hua", "kharab", "pichka hua"], "generic": ["toota hua", "kharab", "crack wala"],
           "footwear": ["phata hua", "kharab", "ghisa hua"]},
}

# --------------------------------------------------------------------------- core complaint templates
CORES = {
    "late_delivery": {
        "en": [
            "U||My order of {product} was supposed to arrive {day} but it still hasn't come.",
            "U||It has been {days} days and my {product} is still not delivered.",
            "U||Tracking has been stuck on 'out for delivery' since morning for my {product}.",
            "U||The delivery date for {product} was {day}, and today there is no update at all.",
            "U||My order still shows 'shipped' and has not reached me. Expected delivery was {day}.",
            "U|c=food+grocery+pharmacy|The app said {eta} minutes, it has been more than {late_mins} minutes and the order is not here.",
            "U|c=food|Food was supposed to come in {eta} minutes, it has been over {late_mins} minutes now.",
            "U|c=fashion+electronics+home|The courier status hasn't moved for {days} days, still showing 'in transit'.",
            "U||Order {order} is delayed, the expected date has already passed.",
            "U||I am still waiting for {product}, it was promised by {day}.",
            "U||The delivery was rescheduled twice and the {product} has still not arrived.",
            "N||Seriously, {days} days late and still no sign of my {product}!",
            "N||Every day you push the delivery date. First {day}, now no date at all.",
            "N||Ordered {product} for a family function and it never came on time. The whole plan got ruined.",
            "N||Your delivery guy marked it 'customer not available' but I was home the whole day! Still no delivery.",
            "N|c=food|Ordered food {late_mins} minutes ago and it's still not here. Kids are sitting hungry.",
            "P||Hope you are doing well! Just checking on my {product}, it was due {day}. You guys are usually very quick.",
            "P||Love ordering from {app}, but the {product} seems to be running a little late this time. Could you share an updated ETA?",
            "P||Not complaining at all, your deliveries are normally super fast. Only this order seems delayed since {day}.",
        ],
        "hi": [
            "U||Mera {product} ka order {day} aana tha, abhi tak nahi aaya.",
            "U||{days} din ho gaye, {product} deliver nahi hua.",
            "U||Tracking subah se 'out for delivery' pe atka hua hai.",
            "U||Order kab tak aayega? Delivery date {day} thi.",
            "U|c=food+grocery+pharmacy|App pe {eta} min dikhaya tha, {late_mins} min ho gaye abhi tak order nahi aaya.",
            "U|c=fashion+electronics+home|Courier ka status {days} din se 'in transit' pe ruka hua hai.",
            "U||Order shipped dikha raha hai par mere paas nahi pahuncha.",
            "U||{product} ka wait kar raha hoon, {day} tak aane wala tha.",
            "U||Delivery do baar reschedule hui, {product} ab tak nahi mila.",
            "U||Order {order} late ho gaya hai, expected date nikal gayi.",
            "N||Har din delivery date aage badha dete ho! Pehle {day} bola, ab koi date hi nahi.",
            "N||Bhai {days} din late hai, {product} ka koi ata pata nahi!",
            "N||Delivery boy ne 'customer not available' daal diya, main poora din ghar pe tha! Abhi tak delivery nahi.",
            "N||Function ke liye mangaya tha {product}, time pe aaya hi nahi. Pura plan kharab ho gaya.",
            "N|c=food|{late_mins} minute ho gaye khana order kiye, abhi tak nahi aaya. Bacche bhookhe baithe hain.",
            "P||Hello! {product} {day} tak aana tha, thoda late lag raha hai. Aap log usually bahut fast ho.",
            "P||{app} se hamesha time pe aata hai, isliye pooch raha hoon - {product} ka status kya hai?",
            "P||Koi complaint nahi hai, aapki delivery hamesha fast hoti hai. Bas ye order {day} se late hai.",
        ],
    },
    "missing_item": {
        "en": [
            "U||I received my order today but {product} was not in the bag.",
            "U||Got the delivery, but {product} is missing. The bill shows it though.",
            "U||Out of {n_items} items only {n_got} came. {product} is missing.",
            "U||The packet came sealed but {product} wasn't inside.",
            "U||The invoice lists {product} but it was not delivered with the rest of the order.",
            "U|np|My order arrived but one item is missing from the bag.",
            "U|np|I got only part of my order, {n_missing} items are not there.",
            "U||Everything came except the {product}.",
            "U|c=food|The {product} was missing from my food order, rest of it came.",
            "U||I checked the bag twice, {product} is not there but I was charged for it.",
            "N||Paid for {product} and it's not in the bag. This keeps happening with {app}!",
            "N||How do you miss an item every single time? {product} missing AGAIN.",
            "N|np|Half my order is missing and nobody on chat is helping.",
            "P||Thanks for the super fast delivery! Small thing though, {product} wasn't in the bag.",
            "P||Everything else was perfect as always, just {product} seems to have been left out.",
            "P|np|Delivery was quick and the packing was neat, thank you! One item from the list did not come though.",
        ],
        "hi": [
            "U||Order aa gaya par {product} bag mein nahi tha.",
            "U||Bill mein {product} hai lekin packet mein nahi mila.",
            "U||{n_items} items mangaye the, sirf {n_got} aaye. {product} missing hai.",
            "U||Packet sealed tha phir bhi {product} andar nahi tha.",
            "U|np|Order mila par ek item kam hai.",
            "U|np|Aadha saman hi aaya, {n_missing} items gayab hain.",
            "U||Sab aa gaya bas {product} nahi aaya.",
            "U||Do baar bag check kiya, {product} nahi hai par paise kat gaye uske.",
            "U|c=food|Khane ke order mein se {product} gayab tha, baaki aa gaya.",
            "N||{product} ke paise liye aur bheja hi nahi! Har baar kuch na kuch missing hota hai.",
            "N||Kya mazaak hai yaar, phir se {product} missing!",
            "N|np|Aadha order gayab hai aur chat pe koi help nahi kar raha.",
            "P||Delivery bahut fast thi, thank you! Bas {product} bag mein nahi tha.",
            "P||Baaki sab perfect tha jaise hamesha, bas {product} reh gaya lagta hai.",
            "P|np|Delivery jaldi aayi aur packing bhi achhi thi, shukriya! Bas list ka ek item nahi aaya.",
        ],
    },
    "damaged_item": {
        "en": [
            "U||The {product} I received is damaged, {damage}.",
            "U||{product} arrived in bad condition: {damage}.",
            "U||Opened the box and found the {product} {damaged_adj}.",
            "U||The {product} came {damaged_adj}. {damage_cap}.",
            "U|d=grocery+pharmacy|Received {product} which is expired, the date on it is from last month.",
            "U|np|The item arrived broken. {damage_cap}.",
            "U|np|The package was completely crushed and the item inside is damaged.",
            "U||I just unpacked the {product} and {damage}.",
            "U|d=electronics|The {product} is dead on arrival, {damage}.",
            "U|c=fashion|The {product} I got has a defect, {damage}.",
            "N||Totally {damaged_adj} {product}! Do you even check before packing?",
            "N||Paid good money and got a {damaged_adj} {product}. Pathetic packaging.",
            "N|np|What kind of packing is this? Everything inside is {damaged_adj}.",
            "P||Usually your packaging is great, but this time the {product} arrived {damaged_adj}.",
            "P||Big fan of {app}, honestly. Sadly the {product} came damaged this time, {damage}.",
        ],
        "hi": [
            "U||{product} {damaged_adj} aaya hai, {damage}.",
            "U||Box khola to {product} {damaged_adj} tha.",
            "U|d=grocery+pharmacy|{product} ki expiry nikal chuki hai, pichle mahine ki date hai.",
            "U|np|Saman toota hua mila. {damage_cap}.",
            "U|np|Packet phata hua tha, andar ka item kharab ho gaya.",
            "U||Abhi {product} khola aur dekha ki {damage}.",
            "U|d=electronics|{product} aate hi kharab nikla, {damage}.",
            "U|c=fashion|{product} mein defect hai, {damage}.",
            "U||{product} ki condition bahut buri hai, {damage}.",
            "N||Bilkul {damaged_adj} {product} bhej diya! Packing dekhte bhi ho ya nahi?",
            "N||Itne paise diye aur {damaged_adj} {product} mila. Bakwas packing.",
            "N|np|Ye kaisi packing hai? Andar sab {damaged_adj} hai.",
            "P||Aapki packing usually achhi hoti hai, par is baar {product} {damaged_adj} aaya.",
            "P||Main {app} ka fan hoon sach mein. Bas is baar {product} kharab aaya, {damage}.",
        ],
    },
    "wrong_item": {
        "en": [
            "U||I ordered {product} but received {wrong} instead.",
            "U||Got {wrong} in place of {product}.",
            "U||Wrong item delivered. Ordered {product}, came {wrong}.",
            "U||The package had {wrong}, not the {product} I ordered.",
            "U|c=fashion|I ordered the {product} and got the wrong size.",
            "U|c=fashion|The {product} I received is a different colour from what I selected.",
            "U|np|I got someone else's order, it's not what I ordered at all.",
            "U|np|The item delivered is completely different from what I ordered.",
            "U||My order said {product} but the box had {wrong} inside.",
            "U|c=food|Ordered {product} and got {wrong}. We are vegetarian, so we can't use it.",
            "N||How can you send {wrong} when I clearly ordered {product}?!",
            "N||Ordered {product}, got {wrong}. Who is packing these orders?",
            "N|np|Wrong item AGAIN. Does anyone even read the order before packing?",
            "P||Love your service, but I think there was a mix-up. I received {wrong} instead of {product}.",
            "P||Small mix-up I think: {wrong} came instead of the {product}. Happens, no worries.",
        ],
        "hi": [
            "U||Maine {product} order kiya tha par {wrong} aa gaya.",
            "U||{product} ki jagah {wrong} bhej diya.",
            "U||Galat item aaya hai. {product} mangaya tha, {wrong} mila.",
            "U|c=fashion|{product} order kiya tha, size galat aaya hai.",
            "U|c=fashion|{product} ka colour alag aaya hai, jo select kiya tha wo nahi.",
            "U|np|Kisi aur ka order mere paas aa gaya.",
            "U|np|Jo mangaya tha wo nahi aaya, kuch aur hi bhej diya.",
            "U||Order mein {product} likha hai par box mein {wrong} nikla.",
            "U|c=food|{product} mangaya tha, {wrong} aa gaya. Hum veg hain, ye nahi kha sakte.",
            "N||Saaf saaf {product} order kiya tha, {wrong} kaise bhej diya?!",
            "N||Kaun pack karta hai yaar? {product} ki jagah {wrong}!",
            "N|np|Phir se galat item! Order padhte bhi ho pack karne se pehle?",
            "P||Aapki service achhi hai, par lagta hai mix-up ho gaya - {product} ki jagah {wrong} aaya.",
            "P||Chhota sa mix-up hua hai shayad, {product} ki jagah {wrong} aa gaya. Koi baat nahi.",
        ],
    },
    "refund_status": {
        "en": [
            "U||I returned the {product} {day} and the refund still hasn't come.",
            "U|na|My refund was initiated {days} days ago but it is not credited yet.",
            "U||The order was cancelled and refund was promised in 5-7 days. It has been {days} days.",
            "U||Can you tell me the status of my refund?",
            "U||Return pickup was done {day}, when will I get my money back?",
            "U||The app shows 'refund processed' but nothing has come to my account.",
            "U||Refund for {product} is still showing pending.",
            "U||My refund of {amount} for the returned {product} has not reached my bank yet.",
            "U||I was told the refund would go to the original payment method, but nothing has come in {days} days.",
            "N||{days} days and still no refund! How long do I have to wait?",
            "N||You people are quick to take money but refunds take forever.",
            "N||I have been chasing this refund for {days} days now. Ridiculous.",
            "P||Thanks for accepting the return so quickly! Just wanted to check when the refund will reflect.",
            "P||Your support team was very helpful with my return. Could you share the refund status?",
            "P||The pickup guy was very polite, thank you. Just checking on the refund for the {product}.",
        ],
        "hi": [
            "U||{product} return kiya tha {day}, abhi tak refund nahi aaya.",
            "U|na|Refund {days} din pehle initiate hua tha, account mein nahi aaya.",
            "U||Order cancel ho gaya tha, refund kab tak aayega?",
            "U||Mera refund status kya hai bata do.",
            "U||Return pickup {day} ho gaya, paise kab wapas aayenge?",
            "U||App pe 'refund processed' dikh raha hai par account mein kuch nahi aaya.",
            "U||{product} ka refund abhi bhi pending dikha raha hai.",
            "U||Return kiye hue {product} ka {amount} refund ab tak bank mein nahi aaya.",
            "U||Bola tha 5-7 din mein refund aa jayega, {days} din ho gaye.",
            "N||{days} din ho gaye refund ka koi ata pata nahi! Kitna wait karun?",
            "N||Paise lene mein ek second, refund dene mein mahina lagate ho.",
            "N||{days} din se refund ke peeche bhaag raha hoon. Hadd hai.",
            "P||Return jaldi accept karne ke liye thank you! Bas refund kab tak aayega ye bata do.",
            "P||Support team ne bahut achhe se help ki thi. Refund ka status share kar doge?",
            "P||Pickup wale bhaiya bahut polite the, thank you. Bas {product} ke refund ka update chahiye.",
        ],
    },
    "payment_issue": {
        "en": [
            "U||Money got debited but the order didn't go through.",
            "U||I was charged twice for the same order.",
            "U||Payment failed on the app but my bank shows the amount deducted.",
            "U||UPI payment is stuck in 'pending' and the order is not confirmed.",
            "U||I paid online but the delivery agent is asking for cash again.",
            "U||I was charged more than the price shown at checkout.",
            "U||My card was charged but the order shows 'payment failed'.",
            "U||I paid {amount} for {product} but the app says payment not received.",
            "U|na|The amount was deducted from my wallet and also from my card.",
            "U||EMI was set up for {product} but the full amount got deducted.",
            "N||Money cut from my account and no order! Where did my money go?",
            "N||Charged TWICE. Fix this immediately.",
            "N||Your payment page took my money and then crashed. Unbelievable.",
            "P||Hi team, love the app! Quick one: I think my payment went through twice by mistake.",
            "P||Not a big issue and I trust you'll sort it, but my payment shows failed even though money was deducted.",
        ],
        "hi": [
            "U||Paise kat gaye par order place nahi hua.",
            "U||Ek hi order ke do baar paise kat gaye.",
            "U||App pe payment failed dikha raha hai par bank se paise kat gaye.",
            "U||UPI payment pending mein atka hai, order confirm nahi hua.",
            "U||Online payment kar diya tha, phir bhi delivery boy cash maang raha hai.",
            "U||Checkout pe jo price dikha usse zyada charge kar liya.",
            "U||Card se paise kat gaye par order pe 'payment failed' likha hai.",
            "U||{product} ke liye {amount} pay kiye par app bol raha hai payment nahi mila.",
            "U|na|Wallet se bhi paise kate aur card se bhi.",
            "U||{product} pe EMI liya tha par poora amount ek saath kat gaya.",
            "N||Account se paise kat gaye aur order bhi nahi hua! Mere paise kahan gaye?",
            "N||Do baar paise kaat liye! Turant theek karo.",
            "N||Payment page ne paise le liye aur crash ho gaya. Kamaal hai.",
            "P||App achha hai, bas lagta hai galti se do baar payment ho gaya.",
            "P||Badi baat nahi hai, aap sort kar doge pata hai, bas payment failed dikha raha hai jabki paise kat gaye.",
        ],
    },
    "cancel_order": {
        "en": [
            "U||Please cancel my order for {product}.",
            "U||I want to cancel the {product}, I ordered it by mistake.",
            "U||Kindly cancel the order, my plans have changed.",
            "U||I placed the order twice by mistake, please cancel one of them.",
            "U||I found it cheaper locally, please cancel the {product} order before it ships.",
            "U||Please cancel this order, I won't be at home this week.",
            "U||The cancel option is not showing in the app, please cancel the {product} for me.",
            "U|c=fashion|I need to cancel order {order}, ordered the wrong size.",
            "U||Please stop this order and cancel it, I don't need the {product} anymore.",
            "N||It's {days} days late, just cancel the order. Not interested anymore.",
            "N||Cancel this order right now, I'm done waiting.",
            "N||I want to cancel. Your delivery dates keep changing and I can't plan anything.",
            "P||Hi! I'd like to cancel my {product} order. Not your fault at all, I just changed my mind.",
            "P||Please cancel the {product}, my brother already bought one. Thanks for being so easy to deal with!",
        ],
        "hi": [
            "U||Mera {product} wala order cancel kar do please.",
            "U||Galti se order ho gaya, cancel karna hai.",
            "U||Plan change ho gaya hai, order cancel kar dijiye.",
            "U||Do baar order ho gaya galti se, ek cancel kar do.",
            "U||App mein cancel ka option nahi dikh raha, {product} cancel kar do.",
            "U||Is hafte ghar pe nahi hoon, order cancel kar do.",
            "U||Bahar sasta mil gaya, {product} ship hone se pehle cancel kar do.",
            "U|c=fashion|Order {order} cancel karna hai, galat size select ho gaya.",
            "U||{product} ab nahi chahiye, order cancel kar dijiye.",
            "N||{days} din late hai, ab cancel hi kar do. Nahi chahiye.",
            "N||Abhi ke abhi cancel karo ye order, bahut wait kar liya.",
            "N||Cancel karna hai. Har din delivery date badal dete ho, kuch plan hi nahi kar sakte.",
            "P||Hello! {product} ka order cancel karna hai, aapki galti nahi hai bas mann badal gaya.",
            "P||{product} cancel kar do please, bhai ne already le liya. Aap log se deal karna hamesha easy hota hai!",
        ],
    },
    "other": {
        "en": [
            "U||I need to change the delivery address for my order.",
            "U||Can you send me the GST invoice for my order?",
            "U|np,no|The coupon code is not applying at checkout.",
            "U|np,no,na|I'm not getting the OTP to log in to the app.",
            "U|no,na|Is {product} available again? It has been showing out of stock.",
            "U||Can I reschedule the delivery to the evening slot?",
            "U|c=fashion|The {product} doesn't fit me, I'd like to exchange it for a bigger size.",
            "U|np,no,na|How do I add a second phone number to my account?",
            "U||Please share the invoice for {product}, I need it for office reimbursement.",
            "U|np|Can I add one more item to my order before it is packed?",
            "N|np|The delivery agent was very rude and threw the parcel at my door.",
            "N|np,no,na|Your app keeps crashing every time I open the cart. So annoying.",
            "N|np|The delivery guy called me ten times and was abusive on the phone.",
            "P|np|Just wanted to say the delivery partner was extremely polite and helpful today. Great service!",
            "P||Loved the {product}, the quality is excellent. Thank you {app}!",
            "P|np,no,na|Your support team solved my issue in minutes last time. Keep it up!",
            "P|no,na|Is the {product} coming back in stock? We loved it, the whole family wants more.",
        ],
        "hi": [
            "U||Order ka delivery address change karna hai.",
            "U||Order ka GST invoice bhej doge?",
            "U|np,no|Checkout pe coupon code apply nahi ho raha.",
            "U|np,no,na|Login ke liye OTP nahi aa raha.",
            "U|no,na|{product} wapas stock mein kab aayega?",
            "U||Delivery shaam wale slot mein kar sakte ho kya?",
            "U|c=fashion|{product} fit nahi hua, bade size mein exchange karna hai.",
            "U|np,no,na|Account mein doosra phone number kaise add karun?",
            "U||{product} ka invoice bhej do, office mein reimbursement ke liye chahiye.",
            "U|np|Pack hone se pehle order mein ek item aur add kar sakte ho?",
            "N|np|Delivery boy ne bahut badtameezi ki, parcel phenk ke chala gaya.",
            "N|np,no,na|App baar baar crash ho raha hai cart kholte hi. Bahut irritating hai.",
            "N|np|Delivery wale ne das baar call kiya aur phone pe gaali di.",
            "P|np|Aaj ke delivery bhaiya bahut polite the, sach mein badhiya service!",
            "P||{product} bahut achha nikla, quality top class hai. Thank you {app}!",
            "P|np,no,na|Pichli baar support ne 2 minute mein issue solve kar diya tha. Aise hi rehna!",
            "P|no,na|{product} wapas stock mein aayega kya? Ghar mein sabko bahut pasand aaya.",
        ],
    },
}

# --------------------------------------------------------------------------- slot carriers
ORDER_CARRIERS = {
    "en": ["Order id: {order}.", "My order number is {order}.", "This is regarding order {order}.",
           "Order ref {order}.", "Order no. {order}", "The order id is {order}.", "ord no {order}",
           "Order {order}.", "id - {order}", "(order {order})"],
    "hi": ["Order id {order} hai.", "Mera order number {order} hai.", "{order} wala order hai.",
           "Order no. {order}", "ID - {order}", "ord no {order}", "Order id hai {order}.",
           "Order number note karo: {order}."],
}
CITY_CARRIERS = {
    "en": ["I'm in {city}.", "The delivery address is in {city}.", "This is from {city}.", "Location: {city}.",
           "We stay in {city}.", "Delivering to {city}.", "{locality}, {city} address.", "I live in {locality}, {city}.",
           "City - {city}."],
    "hi": ["Main {city} se hoon.", "{city} mein delivery thi.", "Address {city} ka hai.", "Hum {city} mein rehte hain.",
           "{city} se bol raha hoon.", "{city} wale address pe aana tha.", "{locality}, {city} ka address hai.",
           "{locality} {city} mein rehti hoon."],
}
PRODUCT_CARRIERS = {
    "default": {
        "en": ["Item: {product}.", "Product - {product}.", "It was {product}.", "The item is {product}."],
        "hi": ["Item tha {product}.", "Product: {product}.", "{product} mangaya tha.", "Saman tha {product}."],
    },
    "wrong_item": {
        "en": ["I had ordered {product}.", "What I ordered was {product}."],
        "hi": ["Maine {product} mangaya tha.", "Order kiya tha {product}."],
    },
    "missing_item": {
        "en": ["Missing item: {product}.", "The missing one is {product}."],
        "hi": ["Missing item hai {product}.", "{product} nahi aaya."],
    },
}
AMOUNT_CARRIERS = {
    "default": {
        "en": ["Order value was {amount}.", "I paid {amount}.", "Total bill: {amount}.", "It cost me {amount}.",
               "Amount paid {amount}.", "Paid {amount} for it."],
        "hi": ["{amount} ka order tha.", "{amount} pay kiye the.", "Bill {amount} ka tha.", "Total {amount} diya tha.",
               "Paise diye the {amount}."],
    },
    "refund_status": {
        "en": ["Refund amount: {amount}.", "I am expecting {amount} back.", "The refund is for {amount}.",
               "Amount to be refunded is {amount}."],
        "hi": ["{amount} ka refund pending hai.", "{amount} wapas aane hain.", "Refund {amount} ka hai.",
               "Mere {amount} abhi tak nahi aaye."],
    },
    "payment_issue": {
        "en": ["{amount} was deducted from my account.", "Amount debited: {amount}.", "They charged {amount}.",
               "{amount} got debited."],
        "hi": ["{amount} account se kat gaye.", "{amount} debit hua hai.", "{amount} kaat liye.",
               "Amount {amount} tha."],
    },
}

# --------------------------------------------------------------------------- tone, asks, fillers
TONE = {
    "negative": {
        "en": ["This is really frustrating.", "Very disappointed with {app}.", "Worst experience ever.",
               "I am fed up now.", "Third time this is happening!", "Totally unacceptable.",
               "Did not expect this from you guys.", "I have already wasted so much time on chat.",
               "Pathetic service honestly.", "Really annoyed right now.", "Never ordering again if this isn't fixed."],
        "hi": ["Bahut bekaar service hai.", "Kitni baar complain karun yaar?", "Bilkul bakwas experience.",
               "Pareshan ho gaya hoon.", "Ye teesri baar ho raha hai!", "Aap log sirf time pass karte ho.",
               "Mood kharab kar diya.", "Bhai ye kya mazaak hai?", "Hadd ho gayi ab toh.",
               "Bahut gussa aa raha hai.", "Agli baar se {app} se order nahi karunga."],
    },
    "neutral": {
        "en": ["Please look into it.", "Kindly check and update.", "Let me know the next steps.", "Please advise.",
               "Waiting for your reply.", "Please check once."],
        "hi": ["Please check karke batao.", "Update de dijiye.", "Kya karna hoga batayein.",
               "Reply ka wait kar raha hoon.", "Ek baar dekh lijiye."],
    },
    "positive": {
        "en": ["Thanks a lot, you guys are usually great!", "Really appreciate the quick support last time.",
               "Love the app otherwise.", "No stress at all, thank you so much!", "Big fan of {app}, keep it up.",
               "You have always been reliable, so thank you in advance!", "Appreciate all the help, team."],
        "hi": ["Aap logon ki service usually mast hoti hai, thank you!", "Pehle bhi aapne jaldi help ki thi, shukriya.",
               "Baaki sab badhiya hai, thanks!", "Dil se thank you.", "{app} hamesha best raha hai, keep it up!",
               "Koi tension nahi, aap log achhe ho. Thanks!"],
    },
}
ASKS = {
    "late_delivery": {"en": ["When will it be delivered?", "Please share a delivery date.", "Can you check with the courier?",
                             "Please get it delivered today."],
                      "hi": ["Kab tak aayega?", "Delivery date bata do.", "Courier se check karo please.", "Aaj hi bhijwa do."]},
    "missing_item": {"en": ["Please send the missing item or refund it.", "Kindly arrange the missing item.",
                            "Please add it to my next order or refund."],
                     "hi": ["Missing item bhejo ya refund karo.", "Jaldi bhej do please.", "Agle order mein bhej dena ya paise wapas karo."]},
    "damaged_item": {"en": ["I want a replacement.", "Please replace it or refund.", "Photos are uploaded in the chat.",
                            "Please arrange a pickup and a fresh piece."],
                     "hi": ["Replacement chahiye.", "Photo chat pe bhej di hai.", "Replace karo ya refund do.", "Naya piece bhejo please."]},
    "wrong_item": {"en": ["Please pick this up and send the correct one.", "I need an exchange.",
                          "Please send what I actually ordered."],
                   "hi": ["Sahi wala bhejo aur ye wapas le lo.", "Exchange karna hai.", "Jo order kiya tha wahi bhejo."]},
    "refund_status": {"en": ["When will it be credited?", "Please share the refund reference number.",
                             "Please check and confirm the refund date."],
                      "hi": ["Kab tak account mein aayega?", "Refund ka reference number bhej do.", "Refund date confirm karo."]},
    "payment_issue": {"en": ["Please reverse the extra amount.", "Please confirm the order or return the money.",
                             "Please check from your side."],
                      "hi": ["Extra paise wapas karo.", "Ya to order confirm karo ya paise wapas.", "Apni side se check karo."]},
    "cancel_order": {"en": ["Please confirm once it is cancelled.", "Don't ship it please.", "Let me know when it's done."],
                     "hi": ["Cancel hone pe confirm kar dena.", "Ship mat karna please.", "Ho jaye to bata dena."]},
    "other": {"en": ["Please help.", "Let me know.", "Can you help with this?"],
              "hi": ["Help kar do.", "Bata dena.", "Isme help karo please."]},
}
# "group|text": at most one filler per group goes into a message, so fillers
# never contradict each other ("first order" next to "ordering for two years").
FILLERS = {
    "en": ["history|I have been ordering from {app} for almost two years.", "purpose|It was for my parents.",
           "purpose|I had ordered it for my daughter's birthday.", "phone|My phone number is the same as on the account.",
           "app|The order was placed from the app.", "pay|I paid through UPI.", "pay|It was a prepaid order.",
           "gate|There is a security gate, the delivery person can call me.", "home|I am usually home after 6 pm.",
           "when|I ordered it {day2}.", "who|My {spouse} placed the order from my account.",
           "family|We are a family of four.", "purpose|It was a gift for a friend.",
           "home|I work from home so someone is always there.", "history|I have ordered many times from {app}.",
           "history|I order almost every week.", "contact|You can call me on the registered number any time.",
           "home|I am at office till 7, my mother is at home.", "slot|I had picked the morning slot.",
           "addr|The address has a landmark, it is near the Hanuman temple.",
           "proof|I have screenshots of the order page if you need them.",
           "who|The order is on my brother's account but I am following up.",
           "lift|We are on the fourth floor and the lift works.", "app_ver|I am using the latest version of the app.",
           "chat|I am writing here because the call centre number was busy."],
    "hi": ["history|Do saal se {app} use kar raha hoon.", "purpose|Ye mummy papa ke liye mangaya tha.",
           "purpose|Beti ke birthday ke liye order kiya tha.", "pay|UPI se payment kiya tha.", "pay|Prepaid order tha.",
           "gate|Gate pe guard hai, call kar lena.", "home|Main shaam 6 baje ke baad ghar pe hota hoon.",
           "when|Order {day2} kiya tha.", "who|{mere_spouse} ne mere account se order kiya tha.",
           "family|Ghar mein chaar log hain.", "purpose|Dost ke liye gift tha.",
           "home|Ghar se kaam karta hoon to koi na koi hota hai.", "history|{app} se kai baar order kiya tha.",
           "history|Har hafte order karta hoon.", "contact|Registered number pe kabhi bhi call kar lo.",
           "home|Main 7 baje tak office mein hoon, mummy ghar pe hain.", "slot|Maine subah ka slot choose kiya tha.",
           "addr|Address mein landmark hai, Hanuman mandir ke paas.",
           "proof|Order page ka screenshot hai mere paas, chahiye to bhej dunga.",
           "who|Order bhai ke account se hai par follow up main kar raha hoon.",
           "lift|Chauthi manzil pe hain, lift chalti hai.", "app_ver|App ka latest version hi use kar raha hoon.",
           "chat|Call centre ka number busy tha isliye yahan likh raha hoon."],
}
GREETINGS = {
    "en": ["Hi", "Hello", "Hi team", "Hello {app} support", "Dear team", "Hey", "Good morning", "Good evening team",
           "Hi there", "Hello support,"],
    "hi": ["Hello", "Namaste", "Hi bhai", "Bhaiya", "Suniye", "Hello ji", "Hi team", "Namaskar", "Hello {app} wale"],
}
SIGNOFFS = {"en": ["- {name}", "Regards, {name}", "Thanks, {name}", "{name}"],
            "hi": ["- {name}", "{name}", "Dhanyavaad, {name}"]}

DAYS_TEXT = {
    "en": ["yesterday", "on Monday", "last Friday", "on the 14th", "two days back", "last week", "on Sunday",
           "on Tuesday", "on the 3rd"],
    "hi": ["kal", "parso", "Monday ko", "pichle hafte", "14 tareekh ko", "Sunday ko", "do din pehle", "Shukravar ko"],
}

# --------------------------------------------------------------------------- distractors
PINCODE_LINES = {"en": ["Pincode {pin}.", "Area pincode is {pin}."], "hi": ["Pincode {pin} hai.", "Pin {pin}."]}
TICKET_LINES = {"en": ["I already raised complaint {ticket} on chat.", "Ticket {ticket} is already open."],
                "hi": ["Complaint {ticket} pehle se raised hai.", "Ticket {ticket} already khula hai."]}
UTR_LINES = {"en": ["UPI ref no. {utr}.", "Bank reference {utr}."], "hi": ["UPI ref {utr} hai.", "UTR {utr}."]}
FEE_LINES = {
    "en": ["There was also a {fee} delivery fee.", "I had used a {fee} off coupon.", "Got {fee} cashback on it.",
           "Plus {fee} handling charge."],
    "hi": ["{fee} delivery charge bhi liya tha.", "{fee} ka coupon lagaya tha.", "{fee} cashback mila tha.",
           "Upar se {fee} handling charge."],
}
CODE_MIX_EN = ["yaar", "bhai", "pls", "asap", "kab tak?", "jaldi please"]

EMOJI = {"negative": ["😡", "😤", "😠", "😞", "🙄", "😒"], "neutral": ["🙏", ""], "positive": ["😊", "🙂", "👍", "🙏", "❤️"]}

# --------------------------------------------------------------------------- WhatsApp-style rewrites
ABBREV = {
    "en": {"please": ["pls", "plz"], "you": ["u"], "your": ["ur"], "are": ["r"], "received": ["recieved"],
           "because": ["coz"], "thanks": ["thx", "thnx"], "delivery": ["delivary"], "message": ["msg"],
           "tomorrow": ["tmrw"], "okay": ["ok"], "really": ["rly"], "still": ["stil"]},
    "hi": {"nahi": ["nhi", "nai"], "hai": ["h", "hai"], "kya": ["kia"], "mein": ["me"], "please": ["pls", "plz"],
           "kyun": ["kyu"], "abhi": ["abi"], "bhai": ["bhaii"], "kar": ["kr"], "karo": ["kro"], "thank": ["thnk"]},
}
