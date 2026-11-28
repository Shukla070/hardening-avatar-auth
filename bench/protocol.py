"""
Table V: computation cost of the protocol phases, measured end-to-end.

Runs the real client and server code in one process (server on a local
thread) and separates, per side:
  - computation time: client wall time minus time spent waiting on HTTP,
    and server time spent inside the endpoint handler
  - operation counts: h(.) calls, Rep (Tf), EC multiplications, key generations,
    symmetric/ECIES operations -- counted per thread, i.e. per party
Also records one sample of every protocol message for comm_cost.py.

Usage: python bench/protocol.py [--runs N] [--label laptop]
"""

import argparse
import contextlib
import io
import os
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("METAVERSE_AUTH_DATA_DIR", tempfile.mkdtemp(prefix="metaverse_auth_bench_"))

import requests
from werkzeug.serving import make_server

# common puts src/ on sys.path, but the sorted import block below would otherwise reach
# the src modules first. Do it here explicitly, as eval/biometric_roc.py does.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "core"))

import biometric_sim
import crypto_utils
import mobile_client_sim as client
import server
from common import (
    PAPER_COMPUTATION,
    PAPER_COMPUTATION_OPS,
    PAPER_LOGIN_OPS,
    load_json,
    machine_info,
    save_json,
)

# ---------------------------------------------------------
# Instrumentation: per-thread operation counters and HTTP wait time
# ---------------------------------------------------------
counters = {}  # thread name -> Counter
counters_lock = threading.Lock()


def count(op):
    name = threading.current_thread().name
    with counters_lock:
        counters.setdefault(name, Counter())[op] += 1


def counted(op, fn):
    def wrapper(*a, **kw):
        count(op)
        return fn(*a, **kw)

    return wrapper


def instrument():
    h_counted = counted("Th", crypto_utils.h)
    crypto_utils.h = h_counted  # used by mask()/h_mask() internally
    server.h = h_counted
    client.h = h_counted
    client.Rep_BIO = counted("Tf", crypto_utils.Rep_BIO)
    client.Gen_BIO = counted("Tf_gen", crypto_utils.Gen_BIO)
    ECCurveSim = crypto_utils.ECCurveSim
    ECCurveSim.derive_shared_secret = staticmethod(counted("Tm", ECCurveSim.derive_shared_secret))
    ECCurveSim.generate_private_key = staticmethod(counted("T_keygen", ECCurveSim.generate_private_key))
    for mod in (client, server):
        for name, op in (
            ("sym_ENC", "T_sym_enc"),
            ("sym_DEC", "T_sym_dec"),
            ("asym_ENC", "T_ecies_enc"),
            ("asym_DEC", "T_ecies_dec"),
        ):
            if hasattr(mod, name):
                setattr(mod, name, counted(op, getattr(mod, name)))

    # Stable biometric so FE false rejects (~0.7%) do not interrupt the benchmark
    real_rescan = biometric_sim.rescan_biometric
    client.rescan_biometric = lambda emb, noise_std=0.005: real_rescan(emb, noise_std)


http_wait = {}  # thread name -> seconds spent inside requests calls


def track_http():
    for verb in ("get", "post", "put", "delete"):
        real = getattr(requests, verb)

        def timed(*a, _real=real, **kw):
            start = time.perf_counter()
            try:
                return _real(*a, **kw)
            finally:
                name = threading.current_thread().name
                with counters_lock:
                    http_wait[name] = http_wait.get(name, 0.0) + time.perf_counter() - start

        setattr(requests, verb, timed)


server_time = Counter()  # endpoint -> total seconds inside the handler
server_ops = {}  # endpoint -> Counter of ops (collected from handler threads)
captured = {}  # message type -> one sample body


def time_endpoints():
    for endpoint in ("register", "login", "interact_notify"):
        real = server.app.view_functions[endpoint]

        def timed(*a, _real=real, _ep=endpoint, **kw):
            name = threading.current_thread().name
            with counters_lock:
                before = Counter(counters.get(name, Counter()))
            start = time.perf_counter()
            try:
                return _real(*a, **kw)
            finally:
                elapsed = time.perf_counter() - start
                with counters_lock:
                    server_time[_ep] += elapsed
                    delta = Counter(counters.get(name, Counter()))
                    delta.subtract(before)
                    server_ops.setdefault(_ep, Counter()).update(+delta)

        server.app.view_functions[endpoint] = timed

    real_deliver = server.deliver

    def capture_deliver(to, msg_type, sender, body):
        captured.setdefault(msg_type, body)
        return real_deliver(to, msg_type, sender, body)

    server.deliver = capture_deliver

    real_post = requests.post

    def capture_post(url, json=None, **kw):
        resp = real_post(url, json=json, **kw)
        for path, name in (("/api/login", "login"), ("/api/interact/notify", "notify")):
            if url.endswith(path) and resp.status_code == 200:
                captured.setdefault(f"{name}_request", json)
                captured.setdefault(f"{name}_response", resp.json())
        return resp

    requests.post = capture_post


def reset_measurements():
    with counters_lock:
        counters.clear()
        http_wait.clear()
        server_time.clear()
        server_ops.clear()


def party_ops(thread_name):
    return dict(counters.get(thread_name, Counter()))


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def run(runs, server_addr):
    main = threading.current_thread().name
    users = []
    for i in range(2):
        tag = f"bench{i}_{os.getpid()}"
        u = {"profile": tag, "id": tag, "pw": f"pw_{tag}", "avt": f"Avt_{tag}", "seed": 500 + i}
        assert quiet(
            client.run_register,
            client.parse_args(
                [
                    "register",
                    server_addr,
                    "--user",
                    u["profile"],
                    "--id",
                    u["id"],
                    "--pw",
                    u["pw"],
                    "--avatar",
                    u["avt"],
                    "--bio-seed",
                    str(u["seed"]),
                ]
            ),
        )
        users.append(u)

    def args(u, command, *extra):
        return client.parse_args(
            [command, server_addr, "--user", u["profile"], "--id", u["id"], "--pw", u["pw"], *extra]
        )

    # ---- Login & authentication (the phase the paper's Table V compares) ----
    login = {"user_ms": [], "server_ms": [], "user_ops": None, "server_ops": None}
    for _ in range(runs):
        reset_measurements()
        start = time.perf_counter()
        assert quiet(client.run_login, args(users[0], "login"))
        total = time.perf_counter() - start
        login["user_ms"].append((total - http_wait.get(main, 0.0)) * 1000)
        login["server_ms"].append(server_time["login"] * 1000)
        login["user_ops"] = party_ops(main)
        login["server_ops"] = dict(server_ops.get("login", {}))

    # ---- Avatar-to-avatar authentication ----
    # comp_ms comes from run_interact and covers only the Phase 4 steps, not its login
    avatar = {"initiator_ms": [], "responder_ms": [], "server_ms": [], "server_ops": None}
    alice, bob = users
    for _ in range(max(runs // 5, 3)):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="responder") as pool:
            reset_measurements()
            with contextlib.redirect_stdout(io.StringIO()):
                fut = pool.submit(client.run_interact, args(bob, "interact", "--listen"))
                end = time.time() + 15
                while requests.get(f"http://{server_addr}/api/scene/{bob['avt']}").status_code != 200:
                    assert time.time() < end
                    time.sleep(0.02)
                a = client.run_interact(args(alice, "interact", "--peer", bob["avt"]))
                b = fut.result(timeout=60)
            assert a and b and a["SK_ij"] == b["SK_ij"]
            avatar["initiator_ms"].append(a["comp_ms"])
            avatar["responder_ms"].append(b["comp_ms"])
            avatar["server_ms"].append(server_time["interact_notify"] * 1000)
            avatar["server_ops"] = dict(server_ops.get("interact_notify", {}))
    return login, avatar


def summarize(samples):
    return {
        "mean": statistics.mean(samples),
        "median": statistics.median(samples),
        "stdev": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "n": len(samples),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--label", default="this-machine")
    args = parser.parse_args()

    instrument()
    track_http()
    time_endpoints()
    srv = make_server("127.0.0.1", 0, server.app, threaded=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    addr = f"127.0.0.1:{srv.server_port}"

    login, avatar = run(args.runs, addr)
    srv.shutdown()

    try:
        prim = load_json(f"primitives_{args.label}.json")["ms"]
    except FileNotFoundError:
        prim = None
        print(f"(run bench/primitives.py --label {args.label} first for op-count cost estimates)")

    def estimate(ops):
        if not prim or not ops:
            return None
        return sum(n * prim[op] for op, n in ops.items() if op in prim)

    print(f"\nLogin & authentication phase, {args.runs} runs on {args.label}")
    print(
        f"  user   computation: {summarize(login['user_ms'])['median']:8.3f} "
        f"ms (median)   ops {login['user_ops']}"
    )
    print(
        f"  server computation: {summarize(login['server_ms'])['median']:8.3f} "
        f"ms (median)   ops {login['server_ops']}"
    )
    est_u, est_s = estimate(login["user_ops"]), estimate(login["server_ops"])
    if est_u is not None:
        print(f"  op-count estimate : user {est_u:.4f} ms, server {est_s:.4f} ms")
        paper_u = PAPER_LOGIN_OPS["user"]["Tf"] * prim["Tf"] + PAPER_LOGIN_OPS["user"]["Th"] * prim["Th"]
        paper_s = PAPER_LOGIN_OPS["server"]["Th"] * prim["Th"]
        print(
            f"  paper's op model (user Tf+8Th, server 6Th) with our "
            f"timings: user {paper_u:.4f} ms, server {paper_s:.4f} ms"
        )
    print(
        f"  paper reported    : user {PAPER_COMPUTATION['Proposed (paper)'][0]} "
        f"ms, server {PAPER_COMPUTATION['Proposed (paper)'][1]} ms"
    )

    print("\nTable V -- computational costs comparison (ms)")
    header = (
        f"  {'scheme':<23} {'Ui operations':<23} {'Ui':>9}  {'SSj operations':<23} {'SSj':>9} {'total':>9}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    def table_v_row(name, ops_user, user_ms, ops_server, server_ms):
        print(
            f"  {name[:23]:<23} {ops_user[:23]:<23} {user_ms:>9.4f}  "
            f"{ops_server[:23]:<23} {server_ms:>9.4f} {user_ms + server_ms:>9.4f}"
        )

    for name, (u, s) in PAPER_COMPUTATION.items():
        ops_u, ops_s = PAPER_COMPUTATION_OPS.get(name, ("", ""))
        table_v_row(name, ops_u, u, ops_s, s)
    if prim:
        model_u = PAPER_LOGIN_OPS["user"]["Tf"] * prim["Tf"] + PAPER_LOGIN_OPS["user"]["Th"] * prim["Th"]
        model_s = PAPER_LOGIN_OPS["server"]["Th"] * prim["Th"]
        table_v_row("Ours (paper op model)", "8Th + Tf", model_u, "6Th", model_s)
    table_v_row(
        "Ours (measured)",
        "",
        summarize(login["user_ms"])["median"],
        "",
        summarize(login["server_ms"])["median"],
    )
    print("  The operation columns are the paper's; our two rows apply the same op model")
    print("  and the measured end-to-end phase time to this implementation.")

    print(f"\nAvatar-to-avatar authentication phase, {len(avatar['initiator_ms'])} runs")
    print(f"  initiator Ui computation: {summarize(avatar['initiator_ms'])['median']:8.3f} ms (median)")
    print(f"  responder Uj computation: {summarize(avatar['responder_ms'])['median']:8.3f} ms (median)")
    print(
        f"  server (D3/D4)          : {summarize(avatar['server_ms'])['median']:8.3f} "
        f"ms (median)   ops {avatar['server_ops']}"
    )

    path = save_json(
        f"protocol_{args.label}.json",
        {
            "label": args.label,
            "machine": machine_info(),
            "runs": args.runs,
            "login": {
                "user_ms": summarize(login["user_ms"]),
                "server_ms": summarize(login["server_ms"]),
                "user_ops": login["user_ops"],
                "server_ops": login["server_ops"],
                "estimate_ms": {"user": est_u, "server": est_s},
            },
            "avatar": {k: summarize(v) for k, v in avatar.items() if k.endswith("_ms")}
            | {"server_ops": avatar["server_ops"]},
        },
    )
    save_json("messages_sample.json", captured)

    # What each party keeps after registration (for the memory cost)
    local = client.load_client_db()[f"bench0_{os.getpid()}"]
    save_json(
        "storage_sample.json",
        {
            "user": local,
            "server": server.find_record_by_avatar(server.load_db(), local["avt_i"]),
            "blockchain": {"HID": local["HID_i"], "PK": server.blockchain.retrieve(local["HID_i"])},
        },
    )
    print(f"\nSaved {os.path.relpath(path)}, results/messages_sample.json and results/storage_sample.json")
