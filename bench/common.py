"""Shared helpers for the performance evaluation scripts (paper Section VI)."""

import json
import os
import sys
import time

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BENCH_DIR, "results")
SRC_DIR = os.path.join(BENCH_DIR, "..", "src", "core")
os.makedirs(RESULTS_DIR, exist_ok=True)
sys.path.insert(0, SRC_DIR)

# ---------------------------------------------------------
# Values reported in the paper, for side-by-side comparison
# ---------------------------------------------------------
# Table IV: primitive timings in ms (user device = Honor V20, server = Dell laptop)
PAPER_PRIMITIVES = {
    "Th": {"user": 0.0066, "server": 0.0037},
    "Ta": {"user": 0.089, "server": 0.083},
    "Tm": {"user": 15.6, "server": 12.1},
    "Tbp": {"user": 21.8, "server": 10.2},
    "Tf": {"user": 21.0, "server": 17.0},
    "Tbh": {"user": 0.03, "server": 0.01},
}

# Table V: login & authentication computation cost in ms (user, server)
PAPER_COMPUTATION = {
    "Patwe and Mane [48]": (67.833, 34.4148),
    "Kim et al. [14]": (62.493, 56.7148),
    "Ryu et al. [12]": (62.6018, 60.6015),
    "Li et al. [11]": (109.233, 93.1015),
    "Son et al. [10]": (62.4528, 58.6148),
    "Proposed (paper)": (21.0528, 0.0222),
}

# Table VI: login & authentication communication cost in bits
PAPER_COMMUNICATION = {
    "Patwe and Mane [48]": 1504,
    "Kim et al. [14]": 1600,
    "Ryu et al. [12]": 1440,
    "Li et al. [11]": 2336,
    "Son et al. [10]": 1856,
    "Proposed (paper)": 1312,
}

# Section VI-C size model, in bits
SIZE_MODEL = {"hash": 256, "id": 160, "random": 160, "point": 320, "timestamp": 32}

# Operation counts of the proposed scheme's login phase implied by Table V:
# user 21.0528 = Tf + 8*Th (0.0066), server 0.0222 = 6*Th (0.0037)
PAPER_LOGIN_OPS = {"user": {"Tf": 1, "Th": 8}, "server": {"Th": 6}}


def time_ms(fn, iterations):
    """Mean wall time of fn() in milliseconds over `iterations` runs."""
    fn()  # warm-up
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    return (time.perf_counter() - start) * 1000 / iterations


def save_json(name, data):
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path


def load_json(name):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return json.load(f)


def machine_info():
    import platform

    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------
# Table III: device parameters used in the paper's evaluation
# ---------------------------------------------------------
PAPER_DEVICES = {
    "Honor V20 (user)": {"os": "HarmonyOS 4", "cpu": "HiSilicon Kirin 980", "memory": "4GB"},
    "DELL (server)": {"os": "Windows 11", "cpu": "Intel Core i7-10510U, 1800 MHz", "memory": "6GB"},
}

# Table V: the operation formula each scheme's cost is derived from.
PAPER_COMPUTATION_OPS = {
    "Patwe and Mane [48]": ("5Th + 3Tm + Tf", "4Th + 2Tm + Tbp"),
    "Kim et al. [14]": ("5Th + 4Tm + 2Tbh", "4Th + 3Tm + 2Tbp"),
    "Ryu et al. [12]": ("8Th + Ta + 4Tm + 2Tbh", "5Th + Ta + 5Tm"),
    "Li et al. [11]": ("5Th + 7Tm", "5Th + Ta + 6Tm + 2Tbp"),
    "Son et al. [10]": ("8Th + 4Tm", "4Th + 4Tm + 2Tbp"),
    "Proposed (paper)": ("8Th + Tf", "6Th"),
}

# Table VI: communication cost split per side, in bits, plus the message count.
PAPER_COMMUNICATION_SPLIT = {
    "Patwe and Mane [48]": {"user": 928, "server": 576, "total": 1504, "messages": 2},
    "Kim et al. [14]": {"user": 1056, "server": 544, "total": 1600, "messages": 2},
    "Ryu et al. [12]": {"user": 832, "server": 608, "total": 1440, "messages": 2},
    "Li et al. [11]": {"user": 1920, "server": 416, "total": 2336, "messages": 3},
    "Son et al. [10]": {"user": 1248, "server": 608, "total": 1856, "messages": 2},
    "Proposed (paper)": {"user": 608, "server": 704, "total": 1312, "messages": 2},
}

# Table VII: voltage and current of the three devices the paper measured with the
# "Ampere" application. The energy in Table VIII is derived from these, not measured.
PAPER_ENERGY_DEVICES = {
    "E1": {"volts": 3.85, "milliamps": 280},
    "E2": {"volts": 12.6, "milliamps": 45},
    "E3": {"volts": 5.0, "milliamps": 320},
}

# Table VIII: energy cost per device. The paper labels the unit uJ, but U(V) * I(A) * t(s)
# on these values gives millijoules and every entry reproduces exactly at that scale.
PAPER_ENERGY = {
    "Patwe and Mane [48]": {"E1": 73.124, "E2": 38.461, "E3": 108.533},
    "Kim et al. [14]": {"E1": 67.367, "E2": 35.434, "E3": 99.989},
    "Ryu et al. [12]": {"E1": 67.485, "E2": 35.495, "E3": 100.163},
    "Li et al. [11]": {"E1": 117.753, "E2": 61.935, "E3": 174.773},
    "Son et al. [10]": {"E1": 67.324, "E2": 35.411, "E3": 99.924},
    "Proposed (paper)": {"E1": 22.695, "E2": 11.937, "E3": 33.684},
}

# Table IX: memory cost after registration, in bits.
PAPER_MEMORY = {
    "Patwe and Mane [48]": {"user": 1568, "server": 928, "blockchain": 640, "total": 3136},
    "Kim et al. [14]": {"user": 1952, "server": 672, "blockchain": 512, "total": 3136},
    "Ryu et al. [12]": {"user": 1312, "server": 928, "blockchain": 896, "total": 3136},
    "Li et al. [11]": {"user": 1568, "server": 928, "blockchain": 896, "total": 3392},
    "Son et al. [10]": {"user": 1248, "server": 1120, "blockchain": 576, "total": 2944},
    "Proposed (paper)": {"user": 1344, "server": 1088, "blockchain": 576, "total": 3008},
}


def local_device():
    """Table III-style description of the machine this is running on."""
    import platform
    import subprocess

    info = {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "memory": "unknown",
    }
    try:
        if platform.system() == "Windows":
            out = subprocess.run(
                ["wmic", "computersystem", "get", "TotalPhysicalMemory"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.split()
            for token in out:
                if token.isdigit():
                    info["memory"] = f"{round(int(token) / 1024**3)}GB"
        else:
            with open("/proc/meminfo") as f:
                info["memory"] = f"{round(int(f.readline().split()[1]) / 1024**2)}GB"
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return info


# ---------------------------------------------------------
# Coding theory, in pure Python
# ---------------------------------------------------------
# Kept free of galois so the one script that has to run on whatever interpreter has
# a webcam attached (eval/face_bits.py) needs nothing but numpy. bench/key_entropy.py
# asserts this agrees with the galois decoder at n = 63 wherever galois is installed.
def bch_family(n):
    """
    (t, k) for every primitive binary BCH code of length n = 2^m - 1.

    The defining set for designed distance 2t+1 is the union of the cyclotomic cosets of
    1..2t modulo n over GF(2), and k = n - |defining set|. Several designed distances can
    give the same dimension; the largest t is kept for each k. Agrees exactly with the
    galois package at n = 63 (asserted in main).
    """
    coset = {}
    for s in range(1, n):
        if s in coset:
            continue
        c, x = set(), s
        while x not in c:
            c.add(x)
            x = (x * 2) % n
        for v in c:
            coset[v] = c
    best, defining, t = {}, set(), 1
    while 2 * t < n:
        defining |= coset[2 * t - 1] | coset[2 * t]
        k = n - len(defining)
        if k <= 0:
            break
        best[k] = t
        t += 1
    return sorted(((t, k) for k, t in best.items()), reverse=True)
