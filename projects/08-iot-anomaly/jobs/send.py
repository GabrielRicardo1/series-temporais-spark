"""Serve sensor readings on a socket, one JSON per line, for jobs/deploy.py to read.

    python jobs/send.py                          # the six readings from the course, port 9999
    python jobs/send.py --file readings.jsonl --delay 0.5

Does the job of `nc -lk 9999` without netcat: waits for the Spark socket source
to connect, then sends the lines.
"""
import argparse
import json
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import iot_anomaly as ia  # noqa: E402


def listen(host="127.0.0.1", port=0):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    return srv


def serve(srv, lines, delay=1.0, hold=5.0):
    """Accept one connection, send the lines with `delay` seconds between them and
    keep the connection open for `hold` seconds so the last batch is read."""
    conn, _ = srv.accept()
    with conn:
        for line in lines:
            conn.sendall((line.rstrip("\n") + "\n").encode())
            time.sleep(delay)
        time.sleep(hold)
    srv.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--file", default=None, help="JSON lines; default: the course readings")
    parser.add_argument("--delay", type=float, default=1.0)
    args = parser.parse_args(argv)

    if args.file:
        lines = Path(args.file).read_text().splitlines()
    else:
        lines = [json.dumps(r) for r in ia.COURSE_STREAM]
    srv = listen(args.host, args.port)
    print(f"waiting for a connection on {args.host}:{args.port}", flush=True)
    serve(srv, lines, args.delay)


if __name__ == "__main__":
    main()
