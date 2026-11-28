"""
Demo launcher
=============
Starts the Scenario Server and/or one device agent per user, then prints the
URLs to open -- on this laptop, or on a phone sharing the same Wi-Fi.

One laptop (everything):
    python run_demo.py --fresh

Two laptops on the same Wi-Fi / hotspot:
    laptop A:  python run_demo.py --role server --fresh
    laptop B:  python run_demo.py --role devices --server <A's IP> --fresh

Other options:
    python run_demo.py --users alice bob carol     # more users
    python run_demo.py --bio camera                # real faces from the webcam
    python run_demo.py --port 5000 --device-port 5101

Each device agent is the user's own smart device SD_i: it holds that user's
stored values and does every client-side computation itself. The scenario
server never sees a password, a biometric, r_i or sk_i -- which the console
at the server's own URL lets you demonstrate rather than assert.

Ctrl-C stops everything.
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "core"))
from serve import lan_ip  # noqa: E402

procs = []


def free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def spawn(args, name, data_dir):
    # Windows consoles often default to a legacy code page; force UTF-8 so the
    # protocol trace prints cleanly without the user setting PYTHONIOENCODING.
    env = dict(os.environ, PYTHONIOENCODING="utf-8", METAVERSE_AUTH_DATA_DIR=os.path.abspath(data_dir))
    p = subprocess.Popen([sys.executable] + args, cwd=ROOT, env=env)
    procs.append((name, p))
    return p


def stop(*_):
    for _name, p in procs:
        if p.poll() is None:
            p.terminate()
    for _name, p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
    print("\nStopped.")
    sys.exit(0)


def wait_up(url, what, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        try:
            if requests.get(url, timeout=2).ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.4)
    print(f"[!] {what} did not answer at {url}")
    return False


def main():
    sys.stdout.reconfigure(line_buffering=True)  # show the URLs immediately, even when piped
    ap = argparse.ArgumentParser(description="Run the MetaverseAuth demo")
    ap.add_argument(
        "--role",
        choices=["all", "server", "devices"],
        default="all",
        help="all: everything on this laptop; server: SS_j + console; devices: user devices only",
    )
    ap.add_argument(
        "--server", default=None, help="devices role: the scenario server as IP or IP:PORT (the other laptop)"
    )
    ap.add_argument("--users", nargs="+", default=["alice", "bob"])
    ap.add_argument("--port", type=int, default=5000, help="scenario server port")
    ap.add_argument("--device-port", type=int, default=5101, help="first device agent port")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--fresh", action="store_true", help="wipe this laptop's demo state before starting")
    ap.add_argument(
        "--bio",
        choices=["sim", "camera"],
        default="sim",
        help="camera: users log in with their real face via the webcam; sim: simulated faces (default)",
    )
    args = ap.parse_args()

    run_server = args.role in ("all", "server")
    run_devices = args.role in ("all", "devices")
    if args.role == "devices" and not args.server:
        sys.exit("--role devices needs --server <IP of the laptop running the server>")
    server_addr = args.server or f"127.0.0.1:{args.port}"
    if ":" not in server_addr:
        server_addr += f":{args.port}"

    if args.fresh and os.path.isdir(args.data_dir):
        for name in os.listdir(args.data_dir):
            if name == ".gitkeep":  # tracked placeholder that keeps data/ in the repo
                continue
            path = os.path.join(args.data_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
    os.makedirs(args.data_dir, exist_ok=True)
    # data/ is git-ignored but tracked via .gitkeep; --fresh must not delete it.
    open(os.path.join(args.data_dir, ".gitkeep"), "a").close()

    ports = ([args.port] if run_server else []) + (
        [args.device_port + i for i in range(len(args.users))] if run_devices else []
    )
    busy = [p for p in ports if not free(p)]
    if busy:
        sys.exit(
            f"Ports already in use: {busy}. Stop whatever is on them (an earlier demo?), "
            f"or pass --port / --device-port."
        )

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    if run_server:
        spawn([os.path.join("src", "demo", "console.py"), "--port", str(args.port)], "server", args.data_dir)
        wait_up(f"http://127.0.0.1:{args.port}/api/ping", "scenario server")
    elif not wait_up(f"http://{server_addr}/api/ping", "scenario server", timeout=6):
        print("    Check the IP, that the server laptop is running, and its Windows Firewall prompt.")

    if run_devices and args.bio == "camera":
        try:
            import biometric_camera
            import cv2  # noqa: F401
            import galois  # noqa: F401
        except ImportError as e:
            sys.exit(f"Camera mode needs extra packages ({e.name}): pip install -r requirements.txt")
        biometric_camera.ensure_models()  # ~37 MB once, from the OpenCV model zoo

    if run_devices:
        for i, user in enumerate(args.users):
            spawn(
                [
                    os.path.join("src", "demo", "device_app.py"),
                    "--profile",
                    user,
                    "--port",
                    str(args.device_port + i),
                    "--server",
                    server_addr,
                    "--data-dir",
                    args.data_dir,
                    "--bio",
                    args.bio,
                ],
                user,
                args.data_dir,
            )
        for i in range(len(args.users)):
            wait_up(f"http://127.0.0.1:{args.device_port + i}/api/health", f"device {args.users[i]}")

    ip = lan_ip()
    line = "=" * 70
    print(f"\n{line}\n  MetaverseAuth demo is running  ({args.role})\n{line}")
    if run_server:
        print(f"  Console (project this)   http://127.0.0.1:{args.port}")
        print(f"                           http://{ip}:{args.port}   from other devices")
        if args.role == "server":
            print(
                f"\n  On the other laptop run:\n    python run_demo.py --role devices --server {ip} --fresh"
            )
    if run_devices:
        for i, user in enumerate(args.users):
            print(f"  {user + ' device':<24} http://127.0.0.1:{args.device_port + i}")
        print(f"  Scenario server          {server_addr}")
    if run_devices and args.bio == "camera":
        print("\n  Faces: REAL CAMERA. Open the device pages as http://127.0.0.1:<port> on this laptop")
        print("  (browsers only allow the camera on localhost). First start loads the models (~10 s).")
    print("\n  Tip: press 'Presenter' on the console for a guided walkthrough.")
    print(f"  State in {os.path.abspath(args.data_dir)}   |   Ctrl-C to stop\n{line}\n")

    try:
        while True:
            for name, p in procs:
                if p.poll() is not None:
                    print(f"[!] '{name}' exited with code {p.returncode}")
                    stop()
            time.sleep(1)
    except KeyboardInterrupt:
        stop()


if __name__ == "__main__":
    main()
