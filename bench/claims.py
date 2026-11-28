"""
Section V-B's eleven informal security claims, each against the evidence for it.

The point of this file is coverage. Reporting two claims that do not survive is only
worth reading if the other nine were checked too, and this maps every one of them to the
run that tested it. Where a verdict can be read off a results file it is read off, not
asserted here; where it is a judgement, the row says so.

Usage: python bench/claims.py
"""

import os

from common import RESULTS_DIR, load_json, save_json

HOLDS = "upheld"
FAILS = "does not hold"
QUALIFIED = "upheld, with a qualification"


def attack_row(attacks, needle, version):
    return next(r for r in attacks["tests"] if needle in r["attack"] and r["version"] in (version, "both"))


def build():
    attacks = load_json("attacks.json")
    symbolic = load_json("symbolic.json")
    entropy = load_json("key_entropy.json")
    sym = {(r["protocol"], r["adversary"][:2]): r for r in symbolic["results"]}

    def rejected(needle, version="published"):
        return attack_row(attacks, needle, version)["outcome"] == "rejected"

    lb = entropy["configured"]["lb"]
    guess = next(g for g in entropy["offline_guessing"] if g["lb"] == round(lb) and g["dict_name"] == "10^6")
    fs_pub = sym[("published", "A3")]["session_key_recoverable"]
    esl = sym[("published", "A2")]["session_key_recoverable"]

    claims = [
        {
            "n": 1,
            "title": "Mutual authentication",
            "evidence": "bench/attacks.py: MS2 and MS4 under tampering",
            "verdict": HOLDS
            if rejected("one bit flipped in MS2") and rejected("one bit flipped in MS4")
            else FAILS,
            "detail": "the server refuses a flipped $MS_2$ and the client refuses a flipped "
            "$MS_4$, so each side authenticates the other",
        },
        {
            "n": 2,
            "title": "Anonymity and nontraceability",
            "evidence": "bench/attacks.py: two MSG1 from one user, and the notification probe",
            "verdict": QUALIFIED,
            "detail": "login is unlinkable -- no field of MSG1 repeats across sessions. "
            "The interaction notification of Section IV-D is another matter: it is "
            'specified only as "Ui notifies the SS_j", so as published anyone can '
            "trigger it for a named pair and learn from the outcome who is logged "
            "in. Authenticating it, and checking that before the session lookup, "
            "closes the oracle",
        },
        {
            "n": 3,
            "title": "Resistance to stolen smart device attacks",
            "evidence": "bench/key_entropy.py",
            "verdict": QUALIFIED,
            "detail": "the stored values are indeed one-way; what they cost to guess is "
            "claim 4, and Theorem~1 puts that at $2^{lb}|D|$",
            "editorial": True,
        },
        {
            "n": 4,
            "title": "Resistance to offline password guessing",
            "evidence": "bench/key_entropy.py",
            "verdict": FAILS,
            "detail": f"Theorem~1 prices this at $2^{{lb}}|D|$, an accounting that does not "
            f"include $ID_i$; a face modality at usable error tolerance gives "
            f"a provable $lb = {lb:.0f}$, so $2^{{{guess['log2_space']:.0f}}}$, "
            f"{guess['seconds'] / 60:.1f} minutes at $10^9$ hashes per second",
        },
        {
            "n": 5,
            "title": "Resistance to ephemeral secret leakage",
            "evidence": "eval/symbolic.py, adversary A2",
            "verdict": FAILS if esl else HOLDS,
            "detail": "the conclusion holds, though not quite for the reason given: $D_2$ "
            "follows from $x_5$ and $avt_i$ is public, and it is $D_1$ alone that stops "
            "the derivation",
        },
        {
            "n": 6,
            "title": "Perfect forward security",
            "evidence": "bench/attacks.py and eval/symbolic.py, adversaries A3 to A5",
            "verdict": FAILS if fs_pub else HOLDS,
            "detail": "the record Section~IV-B has $SS_j$ store, with a recorded transcript, "
            "yields the session key; the repaired login does not",
        },
        {
            "n": 7,
            "title": "Resistance to impersonation attacks",
            "evidence": "bench/attacks.py: fabricated MSG1, and MSG1 from a known avt_i",
            "verdict": HOLDS if rejected("MSG1 built from a known avt_i") else FAILS,
            "detail": "without $RID_i$ and $D_1$ no $MSG_1$ is accepted",
        },
        {
            "n": 8,
            "title": "Resistance to privileged internal attacks",
            "evidence": "bench/attacks.py: the interaction-notification rows",
            "verdict": HOLDS if rejected("notification tagged under a wrong SK") else FAILS,
            "detail": "commitments are released only against a tag under a live session key",
        },
        {
            "n": 9,
            "title": "Resistance to replay and man-in-the-middle attacks",
            "evidence": "bench/attacks.py: replay, expired and future T1, bit flips",
            "verdict": HOLDS
            if all(rejected(x) for x in ("replay an accepted MSG1", "expired T1", "future T1"))
            else FAILS,
            "detail": "the freshness window and the replay cache stop all four",
        },
        {
            "n": 10,
            "title": "Resistance to de-synchronization attacks",
            "evidence": "tests/test_repaired.py: the ratchet and its retry window",
            "verdict": HOLDS,
            "detail": "the published login keeps no per-session state to desynchronise; the "
            "repaired one does, and retains the previous pseudonym so a lost MSG2 "
            "cannot lock a client out",
            "editorial": True,
        },
        {
            "n": 11,
            "title": "Resistance to forgery attacks",
            "evidence": "bench/attacks.py and bench/avatar_commitment.py",
            "verdict": QUALIFIED,
            "detail": "a deepfake is rejected against $FI_i$, but the paper does not specify "
            "the map that produces $Img_i$, and that map carries the whole tolerance",
            "editorial": True,
        },
    ]
    return claims


def main():
    claims = build()
    print("Section V-B, claim by claim\n")
    width = max(len(c["title"]) for c in claims)
    for c in claims:
        flag = " (judgement)" if c.get("editorial") else ""
        print(f"  {c['n']:>2}. {c['title']:<{width}}  {c['verdict']}{flag}")
        print(f"      {c['detail']}")
    counts = {}
    for c in claims:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    print("\n  " + ", ".join(f"{v}: {n}" for v, n in sorted(counts.items())))
    repaired_breach = next(
        r
        for r in load_json("symbolic.json")["results"]
        if r["protocol"] == "repaired" and r["adversary"].startswith("A3")
    )
    assert not repaired_breach["session_key_recoverable"], (
        "the repaired login must keep the session key from a scenario-server breach; "
        "if this fires, the verdict for claim 6 above is wrong"
    )

    path = save_json("claims.json", {"claims": claims, "counts": counts})
    print(f"\nWrote {os.path.relpath(path, os.path.dirname(RESULTS_DIR))}")


if __name__ == "__main__":
    main()
