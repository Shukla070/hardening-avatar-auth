"""
Runs a Flask app for the demo.

Uses waitress when it is installed: it keeps HTTP connections alive, which the
Flask development server does not. Without keep-alive every poll from the
browser and the device agents opens a new TCP connection, and on Windows the
closed ones pile up until no local ports are left (ERR_ADDRESS_IN_USE).
"""

import socket


def lan_ip():
    """This machine's address on the local network (127.0.0.1 if offline)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packet is sent; just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def serve(app, port, debug=False):
    """Serves `app` on all interfaces at `port` (waitress, or Flask's server when debugging)."""
    if not debug:
        try:
            from waitress import serve as waitress_serve
        except ImportError:
            print("[!] waitress is not installed (pip install waitress); using the Flask dev server")
        else:
            # Long-polling receivers each hold a thread for a few seconds
            waitress_serve(app, host="0.0.0.0", port=port, threads=48, ident="metaverse-auth")
            return
    app.run(host="0.0.0.0", port=port, debug=debug, threaded=True)
