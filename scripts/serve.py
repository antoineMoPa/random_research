"""Serve the research website and Jupyter; Ctrl+C stops both owned servers."""

import argparse
import errno
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from pathlib import Path
import signal
import subprocess
import sys
from threading import Event, Thread


def refresh_radiance_exports(root, stop):
    exporter = root / "radiance-fields-experiments/model-viewer/export.py"
    if not exporter.is_file():
        return
    while not stop.is_set():
        subprocess.run([sys.executable, str(exporter), "--if-available"], cwd=root, check=False)
        stop.wait(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-port", type=int, default=8000)
    parser.add_argument("--notebook-port", type=int, default=8888)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if importlib.util.find_spec("notebook") is None:
        parser.exit(1, "Install dependencies first: "
                    f"{sys.executable} -m pip install -r notebooks/requirements-neural-sdf.txt\n")
    if not all(1 <= port <= 65515 for port in (args.web_port, args.notebook_port)):
        parser.error("Ports must be between 1 and 65515 (with room for automatic retries).")

    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    for port in range(args.web_port, args.web_port + 21):
        try:
            web = ThreadingHTTPServer(("127.0.0.1", port), handler)
            break
        except OSError as error:
            if error.errno != errno.EADDRINUSE or port == args.web_port + 20:
                raise

    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    notebook = None
    started = False
    stop_refresh = Event()
    try:
        Thread(target=web.serve_forever, daemon=True).start()
        Thread(target=refresh_radiance_exports, args=(root, stop_refresh), daemon=True).start()
        started = True
        print(f"Research website: http://127.0.0.1:{web.server_port}/", flush=True)
        print("Notebooks: use the localhost Jupyter URL printed below (no token required).", flush=True)
        print("Busy ports are skipped. Press Ctrl+C to stop both servers.\n", flush=True)
        notebook = subprocess.Popen([
            sys.executable, "-m", "notebook", "--no-browser",
            "--ServerApp.ip=127.0.0.1",
            "--IdentityProvider.token=",
            "--PasswordIdentityProvider.hashed_password=",
            f"--ServerApp.root_dir={root}",
            "--ServerApp.default_url=/tree/radiance-fields-experiments"
            if (root / "radiance-fields-experiments").is_dir() else "--ServerApp.default_url=/tree/notebooks",
            f"--ServerApp.port={args.notebook_port}",
            "--ServerApp.port_retries=20",
        ], cwd=root, start_new_session=True)
        return notebook.wait()
    except KeyboardInterrupt:
        print("\nStopping research website and notebooks…", flush=True)
        return 0
    finally:
        stop_refresh.set()
        if notebook is not None and notebook.poll() is None:
            notebook.terminate()
            try:
                notebook.wait(timeout=10)
            except subprocess.TimeoutExpired:
                notebook.kill()
                notebook.wait()
        if started:
            web.shutdown()
        web.server_close()


if __name__ == "__main__":
    sys.exit(main())
