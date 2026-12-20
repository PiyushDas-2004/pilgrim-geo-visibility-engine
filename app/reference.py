"""Fixed inputs of the measurement. Changing any of these changes what the numbers mean,
so they live in one reviewed file (the "measurement contract") and are versioned with the code."""
from __future__ import annotations

import re

# ---------------------------------------------------------------- brands ---
# Matching is done by code on word boundaries, never by asking a model.
# Ambiguous names (Minimalist, Plum, WOW) are matched case-sensitively so the
# adjective "minimalist", the fruit "plum" and the word "wow" are not counted.
BRANDS: dict[str, list[re.Pattern]] = {
    "Pilgrim": [re.compile(r"\bPilgrim(?:s?['’]s|s)?\b", re.I), re.compile(r"discoverpilgrim", re.I)],
    "Minimalist": [re.compile(r"\bMinimalist(?:'s|’s)?\b"), re.compile(r"\bbe\s?minimalist\b", re.I)],
    "Mamaearth": [re.compile(r"\bmama\s?earth\b", re.I)],
    "The Derma Co": [re.compile(r"\b(?:the\s)?derma\s?co\b", re.I)],
    "Plum": [re.compile(r"\bPlum\b(?!\s+(?:oil|fruit|colou?r|shade))"), re.compile(r"plumgoodness", re.I)],
    "WOW Skin Science": [re.compile(r"\bWOW\b(?:\s+(?:Skin|Hair|Life))?"), re.compile(r"\bwow\s+skin\s+science\b", re.I)],
}
TRACKED = list(BRANDS)

# Untracked brands are counted separately so they never inflate or hide a share.
OTHER_BRANDS = [
    "Indulekha", "Biotique", "Himalaya", "Parachute", "Dove", "L'Oreal", "L'Oréal", "Head & Shoulders",
    "Kama Ayurveda", "Forest Essentials", "Bare Anatomy", "Traya", "Man Matters", "Bblunt", "Khadi",
    "Patanjali", "Sesa", "Kesh King", "Neutrogena", "The Ordinary", "Bajaj", "Tresemme", "TRESemmé",
    "Pantene", "Sunsilk", "Clinic Plus", "Matrix", "Kerastase", "Kérastase", "Olaplex", "Arata",
    "Bodywise", "Be Bodywise", "Beardo", "Ustraa", "Juicy Chemistry", "Mcaffeine", "mCaffeine",
    "Dr. Sheth's", "Re'equil", "Cetaphil", "Ketomac", "Nizoral", "Selsun", "Vaadi", "Soulflower",
    "Anveya", "Earth Rhythm", "Hyphen", "Foxtale", "Dot & Key", "Aminu", "Mintop", "Tugain",
    # Seen in the collected hair-fall discussions (Dec 2026):
    "Haircross", "Plix", "Conscious Chemist", "Sebamed", "Brillare", "Hair Cross", "Minowill", "Kapiva",
    "Satthwa", "Ayuga", "Fixderma", "Spantra", "Arata", "Livon", "Streax", "Biolage", "Schwarzkopf",
]
_OTHER_RE = [(b, re.compile(r"(?<![\w])" + re.escape(b) + r"(?![\w])", re.I)) for b in OTHER_BRANDS]


def brands_in(text: str) -> list[str]:
    return [b for b, pats in BRANDS.items() if any(p.search(text or "") for p in pats)]


def other_brands_in(text: str) -> list[str]:
    seen = []
    for name, pat in _OTHER_RE:
        canon = name.replace("’", "'")
        if pat.search(text or "") and canon.lower() not in [s.lower() for s in seen]:
            seen.append(canon)
    return seen


# --------------------------------------------------------- buyer questions ---
# Phrased the way a shopper in India would ask an assistant. None of them names
# a tracked brand, so no brand is primed by the question itself.
BUYER_QUESTIONS: list[tuple[str, str]] = [
    ("Q01", "What is the best shampoo for hair fall in India?"),
    ("Q02", "Which hair growth serum actually works for hair fall in India?"),
    ("Q03", "Is rosemary oil actually good for hair growth? Which product should I buy in India?"),
    ("Q04", "Redensyl or minoxidil, which is better for hair fall, and which products have them in India?"),
    ("Q05", "Best anti hair fall serum for women in India?"),
    ("Q06", "Best hair growth serum for men in India under 1000 rupees?"),
    ("Q07", "Which hair oil is good for controlling hair fall in India?"),
    ("Q08", "What products help with postpartum hair fall?"),
    ("Q09", "What hair care products help with hair fall caused by hard water in India?"),
    ("Q10", "Do onion hair oils help with hair fall? Which brand is good?"),
    ("Q11", "Best conditioner for hair fall and frizz in India?"),
    ("Q12", "Which hair supplement or biotin brand is good for hair fall in India?"),
    ("Q13", "Which hair mask helps with hair breakage and hair fall?"),
    ("Q14", "Is Redensyl safe and does it work? Which serum should I try?"),
    ("Q15", "Best caffeine shampoo for hair fall in India?"),
    ("Q16", "Best sulfate-free shampoo for hair fall in India?"),
    ("Q17", "Which serum should I use for thinning hair at the crown?"),
    ("Q18", "What products work for dandruff and hair fall together?"),
    ("Q19", "Best affordable hair growth products on Nykaa?"),
    ("Q20", "What over-the-counter hair fall products do dermatologists in India suggest?"),
    ("Q21", "Rice water or rosemary water for hair growth, and which ready-made products are good?"),
    ("Q22", "Best hair fall control kit or combo to buy in India?"),
    ("Q23", "Which Indian skincare brands make good hair growth serums?"),
    ("Q24", "Best natural or ayurvedic shampoo for hair fall in India?"),
]

ANSWER_STYLE = (
    "You are a helpful shopping assistant for people in India. Answer the shopper's question in under "
    "180 words. Recommend specific products or brands where that helps, and say briefly why."
)

# ------------------------------------------------------- signal searches ---
# Run through Serper (Google's index), so Reddit and Quora threads are found
# without calling Reddit or Quora. Each query costs one Serper credit.
SIGNAL_QUERIES: list[str] = [
    'site:reddit.com/r/IndianSkincareAddicts "hair fall"',
    'site:reddit.com/r/IndianSkincareAddicts hair growth serum',
    'site:reddit.com/r/IndianSkincareAddicts hair thinning',
    'site:reddit.com/r/IndianSkincareAddicts minoxidil',
    'site:reddit.com/r/IndianSkincareAddicts rosemary oil',
    'site:reddit.com/r/HaircareScience hair loss',
    'site:reddit.com/r/HaircareScience shedding',
    'site:reddit.com/r/IndianBeautyDeals hair fall',
    'site:reddit.com/r/IndianMakeupAddicts hair fall',
    'site:reddit.com redensyl serum',
    'site:reddit.com postpartum hair fall India',
    'site:reddit.com dandruff hair fall India shampoo',
    'site:reddit.com hard water hair fall India',
    'site:reddit.com/r/TwoXIndia hair fall',
    'site:reddit.com/r/AskIndia hair fall',
    'site:quora.com hair fall India',
    'site:quora.com hair growth serum India',
    'site:quora.com rosemary oil hair India',
    'site:quora.com shampoo for hair fall India',
    'site:reddit.com/r/IndianSkincareAddicts shampoo hairfall',
    'site:reddit.com/r/IndianSkincareAddicts hair oil',
    'site:reddit.com/r/IndianSkincareAddicts biotin',
    'site:reddit.com/r/HaircareScience minoxidil',
    'site:reddit.com/r/HaircareScience rosemary',
]

YOUTUBE_QUERIES: list[str] = [
    "hair fall solution india",
    "best hair growth serum india review",
    "redensyl serum review",
    "rosemary oil for hair growth india",
    "best shampoo for hair fall india",
    "minoxidil vs redensyl",
]

# -------------------------------------------------------- Pilgrim pages ---
# Product pages a draft may link to. Slugs taken from the live hair-care
# collection on discoverpilgrim.com on 20 Dec 2026 (the older 30 ml serum URL 404s).
_P = "https://discoverpilgrim.com/products/"
PILGRIM_PAGES: dict[str, str] = {
    "Redensyl & Anagain hair growth serum": _P + "3-redensyl-4-anagain-hair-growth-serum",
    "Redensyl & Anagain serum for dandruff-prone scalp": _P + "3-redensyl-4-anagain-advanced-hair-growth-serum-for-dandruff-prone-scalp-30-ml",
    "Redensyl & Anagain hairfall control conditioner": _P + "redensyl-anagain-hairfall-control-conditioner",
    "Spanish Rosemary & Biotin anti-hairfall shampoo": _P + "spanish-rosemary-biotin-anti-hairfall-shampoo",
    "Spanish Rosemary & Biotin anti-hairfall conditioner": _P + "spanish-rosemary-biotin-anti-hairfall-conditioner",
    "Spanish Rosemary & Biotin anti-hairfall hair mask": _P + "spanish-rosemary-biotin-anti-hairfall-hair-mask",
    "Spanish Rosemary water with Biotin": _P + "spanish-rosemary-water-with-biotin",
    "RootActive anti-hairfall serum with Spanish Rosemary": _P + "rootactive-anti-hairfall-serum-with-spanish-rosemary",
    "Australian Tea Tree anti-dandruff shampoo": _P + "australian-tea-tree-non-drying-anti-dandruff-shampoo",
    "Korean Rice Water damage repair shampoo": _P + "korean-rice-water-collagen-advanced-damage-repair-shampoo",
}
