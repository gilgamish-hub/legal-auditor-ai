# CUAD categories whose answers are names or dates, not clauses
ENTITY_CATEGORIES = {
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
}

# CUAD annotates some attributes of the same clause as separate categories
# (a licence grant can also be "non-transferable" and "perpetual").
# Those categories are merged into one clause type.
# Categories that are not listed here keep their CUAD name.
LABEL_MAP = {
    "License Grant": "License Grant",
    "Non-Transferable License": "License Grant",
    "Irrevocable Or Perpetual License": "License Grant",
    "Affiliate License-Licensee": "License Grant",
    "Affiliate License-Licensor": "License Grant",
    "Unlimited/All-You-Can-Eat-License": "License Grant",

    "Cap On Liability": "Limitation of Liability",
    "Uncapped Liability": "Limitation of Liability",

    "Expiration Date": "Term and Renewal",
    "Renewal Term": "Term and Renewal",
    "Notice Period To Terminate Renewal": "Term and Renewal",

    "Ip Ownership Assignment": "IP Ownership",
    "Joint Ip Ownership": "IP Ownership",

    "No-Solicit Of Employees": "Non-Solicitation",
    "No-Solicit Of Customers": "Non-Solicitation",

    "Rofr/Rofo/Rofn": "Right of First Refusal",
}


def map_label(category):
    return LABEL_MAP.get(category, category)
