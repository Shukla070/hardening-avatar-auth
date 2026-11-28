# Formal verification (Tamarin)

Symbolic models of both login protocols, checked with Tamarin 1.12.0 and Maude 3.1.

| File | What it models |
|---|---|
| `published.spthy` | The base scheme's login, as published |
| `hardened.spthy` | The hardened login: ephemeral Diffie-Hellman (R1) and the pseudonym (R2) |
| `unlinkability.spthy` | Two logins by one user versus logins by two users, as observational equivalence |
| `*_proof.txt` | Tamarin's full output for each, including the attack traces |

Run:

    tamarin-prover --prove published.spthy
    tamarin-prover --prove hardened.spthy
    tamarin-prover --diff --prove unlinkability.spthy

Results:

| Lemma | Published | Hardened |
|---|---|---|
| executable | verified | verified |
| key_secrecy_user | verified | verified |
| key_secrecy_server | verified | verified |
| perfect_forward_secrecy (user side) | **falsified** (attack, 21 steps) | verified |
| perfect_forward_secrecy_server | **falsified** (attack, 15 steps) | verified |
| user_authenticates_server | verified | verified |
| server_authenticates_user_injective | verified | verified |
| server_record_allows_impersonation (exists-trace) | attack exists | attack exists |
| unlinkability (observational equivalence) | -- | verified |

Abstractions: a mask covering its whole payload is symmetric encryption under the hash
key; timestamps are fresh public values and the replay cache is a uniqueness restriction;
the device's values open only with the password and the biometric key, both
high-entropy (off-line guessing of a low-entropy password is the analytical 2^lb |D|
term, outside the symbolic model). The unlinkability model is a bounded scenario of two
consecutive logins.
