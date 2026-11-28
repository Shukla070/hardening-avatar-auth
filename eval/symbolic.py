"""
Symbolic analysis of both login protocols: what a Dolev-Yao adversary can derive.

Forward secrecy asks whether a session key stays secret once long-term values leak. For
one recorded session that is not an unbounded verification problem -- it is a question
about a finite set of terms: is SK in the deductive closure of what the adversary holds?
This file answers it by building that closure.

The term algebra is the one the protocol uses:

    h(t1, ..., tn)      a free, one-way function: computable from all its arguments,
                        and not invertible
    xorm(p, k)          a masked value. Self-inverse, so the adversary recovers p from
                        the mask and k, and k from the mask and p
    pair(t1, ..., tn)   concatenation of fields of public length, freely split and joined
    dh(S)               a Diffie-Hellman value g^(prod S). From dh(S') and the exponents
                        in S \\ S' the adversary reaches dh(S); from dh({a}) and dh({b})
                        alone it does not reach dh({a, b})

Two protocols, six adversaries, two goals. The last adversary is a control: it holds both
the long-term values and the session randomness, so both protocols must fall to it. A
checker that reported the repaired protocol secure there would be telling us nothing.

The second goal is context rather than a finding: an adversary holding a user's long-term
credentials can forge that user's MSG1 under either protocol, as it can under any
authentication scheme. It is tabulated so the secrecy rows can be read against it -- the
repaired protocol keeps past session keys from an adversary who can nonetheless
impersonate the user from here on.

What this does and does not establish.

  Sound for what it claims. Secrecy of one recorded session against a fixed knowledge set
  is a closure question over finitely many terms, and the rules below are complete for
  this algebra, so a "secret" verdict means the term is genuinely not derivable and a
  "recovered" verdict comes with the derivation.

  Masks are stronger here than in the protocol. The model treats xorm(p, k) as covering
  the whole of p, where eval of the real sizes (bench/masking.py) shows the 256-bit digest
  leaves 64 bits of MS1 and 160 of MS3 uncovered. The published protocol is therefore
  given a better mask than it has, and still falls.

  XOR is modelled with self-inversion only, not with its full algebra. That loses nothing
  here: the two masks of a session are keyed on different inputs, and both keys take a
  timestamp, so masked values neither combine within a session nor across sessions.

  Out of scope. Unbounded sessions, injective agreement, and anything about the ratchet
  across logins. One consequence of the last: the repaired server accepts the previous
  pseudonym until the client presents the next one, so an adversary that has recorded a
  login can still present that pseudonym. It gains nothing by it -- the rows below show
  it must hold RID_i and D1 to get past MS2 regardless -- but the model does not see it.

Usage: python eval/symbolic.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))

from common import RESULTS_DIR  # noqa: E402

# ---------------------------------------------------------
# Terms
# ---------------------------------------------------------
# An atom is a str. A compound is a tuple whose head is one of the operators below.
H, XORM, PAIR, DH = "h", "xorm", "pair", "dh"


def h(*args):
    return (H, *args)


def xorm(payload, key):
    return (XORM, payload, key)


def pair(*fields):
    return (PAIR, *fields)


def dh(*exponents):
    """g raised to the product of `exponents`; the set is what identifies the value."""
    return (DH, frozenset(exponents))


def pretty(t):
    if isinstance(t, str):
        return t
    if t[0] == DH:
        return "g^" + "".join(sorted(t[1])) if t[1] else "g"
    if t[0] == XORM:
        return f"({pretty(t[1])} xor {pretty(t[2])})"
    if t[0] == PAIR:
        return "(" + " || ".join(pretty(x) for x in t[1:]) + ")"
    return f"h({', '.join(pretty(x) for x in t[1:])})"


# ---------------------------------------------------------
# Deduction
# ---------------------------------------------------------
class Attacker:
    """A Dolev-Yao adversary's knowledge, closed under decomposition."""

    def __init__(self, terms):
        self.known = set()
        for t in terms:
            self.known.add(t)
        self._saturate()

    def _saturate(self):
        """
        Apply the decomposition rules to a fixpoint.

        Only strict subterms are ever added, so this terminates. Unmasking is tested with
        `derivable` rather than set membership, because a mask key such as h(RID, D1, T1)
        is computed by the adversary and never received.
        """
        changed = True
        while changed:
            changed = False
            for t in list(self.known):
                if not isinstance(t, tuple):
                    continue
                if t[0] == PAIR:
                    for field in t[1:]:
                        if field not in self.known:
                            self.known.add(field)
                            changed = True
                elif t[0] == XORM:
                    payload, key = t[1], t[2]
                    if payload not in self.known and self.derivable(key):
                        self.known.add(payload)
                        changed = True
                    if key not in self.known and self.derivable(payload):
                        self.known.add(key)
                        changed = True

    def derivable(self, t, _stack=None):
        """Can the adversary construct t from what it knows?"""
        if t in self.known:
            return True
        _stack = _stack or set()
        if t in _stack or not isinstance(t, tuple):
            return False
        _stack = _stack | {t}
        if t[0] in (H, PAIR, XORM):
            return all(self.derivable(arg, _stack) for arg in t[1:])
        if t[0] == DH:
            target = t[1]
            for known in self.known:
                if isinstance(known, tuple) and known[0] == DH and known[1] <= target:
                    missing = target - known[1]
                    if all(e in self.known for e in missing):
                        return True
            return False
        return False


# ---------------------------------------------------------
# The two protocols, as one recorded session
# ---------------------------------------------------------
PUBLIC = ["avt", "SID", "T1", "T2"]
LONG_TERM = ["RID", "D1"]


def published():
    """MSG1 = {MS1, MS2, T1}, MSG2 = {MS3, MS4, T2}, as the paper specifies them."""
    x4, x5 = "x4", "x5"
    D2 = h("avt", "SID", x5)
    SK = h("avt", x4, D2, x5, "SID", "D1")
    wire = [
        xorm(pair("avt", x4), h("RID", "D1", "T1")),  # MS1
        h("RID", "D1", "avt", x4, "T1"),  # MS2
        xorm(pair(D2, x5), h("avt", "D1", "T2")),  # MS3
        h(D2, x5, "D1", SK, "T2"),  # MS4
    ]
    # A forged MSG1 for a timestamp of the adversary's choosing, with its own nonce
    forgery = h("RID", "D1", "avt", "xA", "TA")
    return {"name": "published", "wire": wire, "SK": SK, "ephemeral": [x4, x5], "forgery": forgery}


def repaired():
    """The repaired MSG1 carries a pseudonym and an ephemeral point where x4 was."""
    R_u, R_s, Z = dh("ru"), dh("rs"), dh("ru", "rs")
    D2 = h("avt", "SID", R_s)
    SK = h("avt", R_u, D2, R_s, "SID", "D1", Z)
    wire = [
        h("RID", "D1", "zero"),  # P, the one-time pseudonym, sent in clear
        xorm(pair("avt", R_u), h("RID", "D1", "T1")),  # MS1
        h("RID", "D1", "avt", R_u, "T1"),  # MS2
        xorm(pair(D2, R_s), h("avt", "D1", "T2")),  # MS3
        h(D2, R_s, "D1", SK, "T2"),  # MS4
    ]
    forgery = h("RID", "D1", "avt", dh("rA"), "TA")
    return {"name": "repaired", "wire": wire, "SK": SK, "ephemeral": ["ru", "rs"], "forgery": forgery}


# ---------------------------------------------------------
# Adversary classes, matching the ones Section V argues about
# ---------------------------------------------------------
def adversaries(proto):
    eph = proto["ephemeral"]
    return [
        ("A1 passive eavesdropper", "the public channel only", []),
        ("A2 ephemeral leak", "+ this session's randomness", eph),
        ("A3 scenario-server breach", "+ {avt, RID, D1, FI, x3} as SS_j stores it", [*LONG_TERM, "FI", "x3"]),
        ("A4 device breach", "+ RID_i and D1 recovered from the device", LONG_TERM),
        ("A5 every long-term value", "the wording of Section V-6", [*LONG_TERM, "FI", "x3", "skSS"]),
        (
            "A6 control: long-term and ephemeral",
            "must break both, or the checker is wrong",
            [*LONG_TERM, "FI", "x3", *eph],
        ),
    ]


def analyse():
    results = []
    for proto in (published(), repaired()):
        for name, note, extra in adversaries(proto):
            # the adversary chooses its own nonce and timestamp for a forgery
            # public: the curve generator, the adversary's own keypair, and the
            # domain separator in the pseudonym
            base = [*PUBLIC, dh(), "xA", "TA", dh("rA"), "rA", "zero", *proto["wire"], *extra]
            atk = Attacker(base)
            results.append(
                {
                    "protocol": proto["name"],
                    "adversary": name,
                    "note": note,
                    "holds": sorted(e for e in extra),
                    "session_key_recoverable": atk.derivable(proto["SK"]),
                    "can_forge_msg1": atk.derivable(proto["forgery"]),
                }
            )
    return results


# ---------------------------------------------------------
# The checker has to be checked
# ---------------------------------------------------------
def self_test():
    """Positive and negative controls on the deduction rules themselves."""
    a = Attacker(["k", xorm("secret", "k")])
    assert a.derivable("secret"), "unmasking with a known key must work"

    b = Attacker([xorm("secret", "k")])
    assert not b.derivable("secret"), "a mask with an unknown key must hide its payload"
    assert not b.derivable("k"), "and the key must not fall out of the mask alone"

    c = Attacker(["x", "y"])
    assert c.derivable(h("x", "y")), "a hash is computable from its arguments"
    assert not Attacker([h("x", "y")]).derivable("x"), "a hash must not be invertible"

    d = Attacker([xorm(pair("a", "b"), "k"), "k"])
    assert d.derivable("b"), "fields of an unmasked pair must be reachable"

    e = Attacker([dh("a"), dh("b")])
    assert not e.derivable(dh("a", "b")), "CDH: two public values must not give the secret"
    assert Attacker([dh("a"), "b"]).derivable(dh("a", "b")), "...but one exponent suffices"
    assert Attacker([dh("a", "b")]).derivable(dh("a", "b")), "a known value is known"

    # a mask key that has to be constructed, not received
    f = Attacker(["RID", "D1", "T1", xorm("payload", h("RID", "D1", "T1"))])
    assert f.derivable("payload"), "a computed mask key must be used for unmasking"

    # knowing the payload yields the mask key as a value, but not its preimage
    g = Attacker(["avt", "x4", xorm(pair("avt", "x4"), h("RID", "D1", "T1"))])
    assert g.derivable(h("RID", "D1", "T1")), "the key must fall out of a known payload"
    assert not g.derivable("D1"), "...without disclosing what went into it"

    # unmasking has to chain: the key for the second message comes from the first
    i = Attacker(
        [
            "RID",
            "D1",
            "T1",
            "T2",
            "avt",
            "SID",
            xorm(pair("avt", "x4"), h("RID", "D1", "T1")),
            xorm(pair(h("avt", "SID", "x5"), "x5"), h("avt", "D1", "T2")),
        ]
    )
    assert i.derivable("x5"), "chained unmasking must reach the second message's fields"

    # the generator must not help against CDH
    j = Attacker([dh(), dh("a"), dh("b")])
    assert not j.derivable(dh("a", "b")), "a public generator must not weaken CDH"
    return 10


def main():
    checks = self_test()
    print(f"Deduction rules: {checks} controls pass\n")

    rows = analyse()
    print("Is the session key of one recorded login in the adversary's deductive closure?")
    print(f"  {'adversary':<38} {'published':>12} {'repaired':>12}")
    for name in [r["adversary"] for r in rows if r["protocol"] == "published"]:
        cell = {r["protocol"]: r for r in rows if r["adversary"] == name}
        pub = "RECOVERED" if cell["published"]["session_key_recoverable"] else "secret"
        rep = "RECOVERED" if cell["repaired"]["session_key_recoverable"] else "secret"
        print(f"  {name:<38} {pub:>12} {rep:>12}")

    print("\nCan it forge an MSG1 the server accepts, at a timestamp of its choosing?")
    print(f"  {'adversary':<38} {'published':>12} {'repaired':>12}")
    for name in [r["adversary"] for r in rows if r["protocol"] == "published"]:
        cell = {r["protocol"]: r for r in rows if r["adversary"] == name}
        pub = "yes" if cell["published"]["can_forge_msg1"] else "no"
        rep = "yes" if cell["repaired"]["can_forge_msg1"] else "no"
        print(f"  {name:<38} {pub:>12} {rep:>12}")

    control = [r for r in rows if r["adversary"].startswith("A6")]
    assert all(r["session_key_recoverable"] for r in control), (
        "the control adversary must break both protocols; if it does not, the checker is "
        "proving secrecy vacuously and nothing above can be trusted"
    )
    print("\n  Control (A6) breaks both, as it must.")

    path = os.path.join(RESULTS_DIR, "symbolic.json")
    with open(path, "w", newline="\n") as f:
        json.dump({"controls_passed": checks, "results": rows}, f, indent=2)
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
