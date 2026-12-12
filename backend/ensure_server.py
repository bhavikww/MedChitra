"""Ensure a single MedChitra Uvicorn server is running on port 8000."""

import errno
import fcntl
import os
import signal
import socket
import subprocess
import sys
import time

HOST = "127.0.0.1"
PORT = 8000
LOCK_PATH = "/tmp/medchitra_server_8000.lock"


def is_port_in_use(host: str = HOST, port: int = PORT) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        rc = sock.connect_ex((host, port))
        if rc == 0:
            return True
        if rc not in (errno.EPERM, errno.EACCES):
            return False

    # Fallback when outbound connect is restricted (e.g. sandboxed shell)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return False
        except OSError as err:
            return err.errno == errno.EADDRINUSE


def announce_ready() -> None:
    print("INFO:     Started server process [shared]", flush=True)
    print(f"INFO:     Uvicorn running on http://{HOST}:{PORT} (ready)", flush=True)


def main() -> int:
    if is_port_in_use():
        announce_ready()
        return 0

    lock_file = open(LOCK_PATH, "w")
    fcntl.flock(lock_file, fcntl.LOCK_EX)

    try:
        if is_port_in_use():
            announce_ready()
            return 0

        backend_dir = os.path.dirname(os.path.abspath(__file__))
        uvicorn_bin = os.path.join(backend_dir, "venv", "bin", "uvicorn")
        if not os.path.exists(uvicorn_bin):
            uvicorn_bin = "uvicorn"

        proc = subprocess.Popen(
            [
                uvicorn_bin,
                "main:app",
                "--reload",
                "--host",
                HOST,
                "--port",
                str(PORT),
            ],
            cwd=backend_dir,
        )

        def _forward_signal(signum: int, _frame: object) -> None:
            if proc.poll() is None:
                proc.send_signal(signum)

        signal.signal(signal.SIGINT, _forward_signal)
        signal.signal(signal.SIGTERM, _forward_signal)

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if proc.poll() is not None or is_port_in_use():
                break
            time.sleep(0.2)
    finally:
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()

    return proc.wait()


if __name__ == "__main__":
    sys.exit(main())
