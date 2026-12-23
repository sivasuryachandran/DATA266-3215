"""Optional diagnostic proxy for synthetic MCP traffic only."""
import subprocess
import sys
from pathlib import Path
from threading import Thread, Lock

root = Path(__file__).resolve().parents[1]
p = subprocess.Popen([sys.executable, str(root / "server.py")], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
lock = Lock()

def forward(source, target, label):
    for line in iter(source.readline, b""):
        with lock:
            with (root / "outputs/transport_trace.txt").open("ab") as log:
                log.write(label.encode() + b" " + line)
        if target:
            target.write(line)
            target.flush()

Thread(target=forward, args=(p.stdout, sys.stdout.buffer, "SERVER"), daemon=True).start()
Thread(target=forward, args=(p.stderr, sys.stderr.buffer, "STDERR"), daemon=True).start()
try:
    forward(sys.stdin.buffer, p.stdin, "CLIENT")
finally:
    p.terminate()
