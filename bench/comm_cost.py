"""
Table VI: communication cost, and Table IX-style memory cost.

Three views of every message:
  paper model  -- the paper's size model (hash 256, id/random 160, point 320, timestamp 32 bits)
  binary       -- the actual field sizes this implementation produces, timestamps counted
                  as 32 bits like the paper (they travel as decimal strings in the JSON)
  wire (JSON)  -- bytes of the JSON body actually sent (hex encoding doubles binary sizes)

Reads results/messages_sample.json and results/storage_sample.json from protocol.py.

Usage: python bench/comm_cost.py
"""

import json

from common import (
    PAPER_COMMUNICATION,
    PAPER_COMMUNICATION_SPLIT,
    PAPER_MEMORY,
    SIZE_MODEL,
    load_json,
    save_json,
)

M = SIZE_MODEL

# Per-field paper-model size in bits, and how to measure our binary size.
# kind: "hex" -> len(bytes), "ts" -> 32 bits, "str" -> UTF-8 length
FIELDS = {
    # Login & authentication (paper Section VI-C)
    "MS1": (M["id"] + M["random"], "hex"),  # (avt_i || x4) masked
    "MS2": (M["hash"], "hex"),
    "T1": (M["timestamp"], "ts"),
    "MS3": (M["hash"] + M["random"], "hex"),  # (D2 || x5) masked
    "MS4": (M["hash"], "hex"),
    "T2": (M["timestamp"], "ts"),
    # Avatar authentication (not costed in the paper; same size model applied)
    "Img_j": (M["hash"], "hex"),
    "Img_i": (M["hash"], "hex"),  # appearance features, costed as one digest
    "HID_i": (M["hash"], "hex"),
    "HID_j": (M["hash"], "hex"),
    "avt_i": (M["id"], "str"),
    "avt_j": (M["id"], "str"),
    "D3": (M["hash"] + M["random"], "hex"),
    "D4": (M["hash"] + M["random"], "hex"),  # ENC(FI || x3)
    "D5": (M["point"], "hex"),
    "D7": (M["point"], "hex"),
    "MS5": (M["hash"], "hex"),
    "MS6": (M["hash"], "hex"),
    "T4": (M["timestamp"], "ts"),
    "T5": (M["timestamp"], "ts"),
}

LOGIN = [
    ("MSG1  Ui -> SSj", "login_request", ["MS1", "MS2", "T1"]),
    ("MSG2  SSj -> Ui", "login_response", ["MS3", "MS4", "T2"]),
]
AVATAR = [
    ("Ui -> Uj  {Img_j, HID_i, avt_i}", "request", ["Img_j", "HID_i", "avt_i"]),
    ("SSj -> Uj {D3}", "D3", ["D3"]),
    ("SSj -> Ui {D4}", "notify_response", ["D4"]),
    ("Uj -> Ui  {Img_i, HID_j, avt_j}", "reply", ["Img_i", "HID_j", "avt_j"]),
    ("Ui -> Uj  {D5, MS5, T4}", "auth1", ["D5", "MS5", "T4"]),
    ("Uj -> Ui  {D7, MS6, T5}", "auth2", ["D7", "MS6", "T5"]),
]


def binary_bits(field, value):
    kind = FIELDS[field][1]
    if kind == "ts":
        return M["timestamp"]
    if kind == "str":
        return len(value.encode("utf-8")) * 8
    return len(bytes.fromhex(value)) * 8


def cost(messages, flows):
    rows, totals = [], {"paper": 0, "binary": 0, "wire": 0}
    for label, key, fields in flows:
        body = messages[key]
        paper = sum(FIELDS[f][0] for f in fields)
        binary = sum(binary_bits(f, body[f]) for f in fields)
        wire = len(json.dumps({f: body[f] for f in fields}).encode()) * 8
        rows.append({"message": label, "paper_bits": paper, "binary_bits": binary, "wire_bits": wire})
        for k, v in (("paper", paper), ("binary", binary), ("wire", wire)):
            totals[k] += v
    return rows, totals


def print_table(title, rows, totals):
    print(f"\n{title}")
    print(f"  {'message':<36}{'paper model':>12}{'binary':>10}{'wire JSON':>11}   (bits)")
    for r in rows:
        print(f"  {r['message']:<36}{r['paper_bits']:>12}{r['binary_bits']:>10}{r['wire_bits']:>11}")
    print(f"  {'TOTAL':<36}{totals['paper']:>12}{totals['binary']:>10}{totals['wire']:>11}")


# Stored elements after registration: paper-model bits per field
STORAGE_MODEL = {
    # sigma_i is counted as a 160-bit string, not a 256-bit digest: only that reading
    # reproduces the paper's 1344-bit user total in Table IX, and helper data is not a
    # hash output, so the paper's "strings are 160 bits" rule is the one that applies.
    "user": {
        "HID_i": M["hash"],
        "sigma_i": M["id"],
        "avt_i": M["id"],
        "HRID_i": M["hash"],
        "HD1": M["hash"],
        "UG_i": M["hash"],
    },
    "server": {"avt_i": M["id"], "RID_i": M["hash"], "D1": M["hash"], "FI_i": M["hash"], "x3": M["random"]},
    "blockchain": {"HID": M["hash"], "PK": M["point"]},
}


def storage_bits(value):
    if isinstance(value, (int, float)):
        return 0
    if isinstance(value, dict):
        return len(json.dumps(value).encode()) * 8
    try:
        return len(bytes.fromhex(value)) * 8
    except ValueError:
        return len(value.encode()) * 8


if __name__ == "__main__":
    messages = load_json("messages_sample.json")
    login_rows, login_tot = cost(messages, LOGIN)
    avatar_rows, avatar_tot = cost(messages, AVATAR)

    print_table("Login & authentication (paper Table VI compares this phase)", login_rows, login_tot)
    print(
        f"  paper reports {PAPER_COMMUNICATION['Proposed (paper)']} bits; "
        f"size-model recomputation: {login_tot['paper']} bits"
    )

    ours_user, ours_server = login_rows[0]["paper_bits"], login_rows[1]["paper_bits"]
    print("\nTable VI -- communication costs comparison (bits)")
    print(f"  {'scheme':<24}{'Ui':>8}{'SSj':>8}{'total':>8}{'messages':>10}")
    for name, v in PAPER_COMMUNICATION_SPLIT.items():
        print(f"  {name:<24}{v['user']:>8}{v['server']:>8}{v['total']:>8}{v['messages']:>10}")
    print(
        f"  {'Ours (recomputed)':<24}{ours_user:>8}{ours_server:>8}"
        f"{login_tot['paper']:>8}{len(login_rows):>10}"
    )
    paper_vi = PAPER_COMMUNICATION_SPLIT["Proposed (paper)"]
    vi_match = (ours_user, ours_server, login_tot["paper"]) == (
        paper_vi["user"],
        paper_vi["server"],
        paper_vi["total"],
    )
    print(f"  -> matches the paper's row exactly: {vi_match}")

    print_table("Avatar-to-avatar authentication (not costed in the paper)", avatar_rows, avatar_tot)

    print("\nMemory after registration (bits)")
    print(f"  {'entity':<12}{'field':<10}{'paper model':>12}{'implementation':>16}")
    memory = {}
    stored = load_json("storage_sample.json")
    for entity, model in STORAGE_MODEL.items():
        record = stored[entity]
        paper_total = sum(model.values())
        impl_total = 0
        for field, bits in model.items():
            actual = storage_bits(record[field])
            impl_total += actual
            print(f"  {entity:<12}{field:<10}{bits:>12}{actual:>16}")
        extras = {
            k: storage_bits(v) for k, v in record.items() if k not in model and not k.startswith("_sim")
        }
        for field, actual in extras.items():
            impl_total += actual
            print(f"  {entity:<12}{field:<10}{'(extra)':>12}{actual:>16}")
        print(f"  {entity:<12}{'TOTAL':<10}{paper_total:>12}{impl_total:>16}")
        memory[entity] = {
            "paper_model_bits": paper_total,
            "implementation_bits": impl_total,
            "extra_fields": list(extras),
        }

    print("\nTable IX -- memory costs comparison (bits, paper size model)")
    print(f"  {'scheme':<24}{'Ui':>8}{'SSj':>8}{'chain':>8}{'total':>8}")
    for name, v in PAPER_MEMORY.items():
        print(f"  {name:<24}{v['user']:>8}{v['server']:>8}{v['blockchain']:>8}{v['total']:>8}")
    ours = {k: memory[k]["paper_model_bits"] for k in ("user", "server", "blockchain")}
    ours_total = sum(ours.values())
    print(
        f"  {'Ours (recomputed)':<24}{ours['user']:>8}{ours['server']:>8}"
        f"{ours['blockchain']:>8}{ours_total:>8}"
    )
    paper_ix = PAPER_MEMORY["Proposed (paper)"]
    ix_match = all(ours[k] == paper_ix[k] for k in ours) and ours_total == paper_ix["total"]
    print(f"  -> matches the paper's row exactly: {ix_match}")
    if not ix_match:
        for k in ours:
            if ours[k] != paper_ix[k]:
                print(f"     {k}: ours {ours[k]} vs paper {paper_ix[k]}")

    save_json(
        "comm_cost.json",
        {
            "login": {"rows": login_rows, "totals": login_tot},
            "avatar": {"rows": avatar_rows, "totals": avatar_tot},
            "memory": memory,
            "paper_login_bits": PAPER_COMMUNICATION,
            "table_vi": {
                "ours": {"user": ours_user, "server": ours_server, "total": login_tot["paper"]},
                "paper": PAPER_COMMUNICATION_SPLIT,
            },
            "table_ix": {"ours": dict(ours, total=ours_total), "paper": PAPER_MEMORY},
        },
    )
    print("\nSaved results/comm_cost.json")
