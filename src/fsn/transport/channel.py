"""Mutual-TLS channel between sites and the coordinator. TLS 1.3 only; the coordinator requires a client certificate
from the federation CA, rejects revoked serials, and authorises each call by the role in the certificate. Messages are
length-prefixed JSON; model vectors travel as base64 float32."""
from __future__ import annotations

import base64
import json
import socket
import socketserver
import ssl
import struct
import threading
from pathlib import Path

import numpy as np
from cryptography import x509

# which roles may call which method, per federation
ACL = {
    ("outcome", "get_model"): {"hospital", "auditor"},
    ("outcome", "submit_update"): {"hospital"},
    ("triage", "get_model"): {"edge", "auditor"},
    ("triage", "submit_update"): {"edge"},
    ("any", "status"): {"hospital", "edge", "auditor"},
}


def pack(v: np.ndarray) -> str:
    return base64.b64encode(np.asarray(v, np.float32).tobytes()).decode()


def unpack(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float32).copy()


def _send(sock, obj) -> int:
    data = json.dumps(obj).encode()
    sock.sendall(struct.pack(">I", len(data)) + data)
    return 4 + len(data)


def _recv(sock):
    head = b""
    while len(head) < 4:
        chunk = sock.recv(4 - len(head))
        if not chunk:
            raise ConnectionError("closed")
        head += chunk
    (n,) = struct.unpack(">I", head)
    if n > 64 << 20:
        raise ValueError("message too large")
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(min(1 << 16, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return json.loads(buf)


class Coordinator:
    """Holds one global model per federation and averages the updates of a round."""

    def __init__(self, models: dict[str, np.ndarray], expected: dict[str, int], revoked: set[int]):
        self.models = models
        self.expected = expected
        self.revoked = revoked
        self.pending: dict[str, list[tuple[str, np.ndarray, float]]] = {k: [] for k in models}
        self.lock = threading.Lock()
        self.round_done = {k: threading.Event() for k in models}
        self.audit: list[dict] = []
        self.round = dict.fromkeys(models, 0)

    def handle(self, cn: str, role: str, msg: dict) -> dict:
        fed, method = msg.get("federation", "any"), msg.get("method")
        allowed = ACL.get((fed, method)) or set()
        self.audit.append({"cn": cn, "role": role, "federation": fed, "method": method, "allowed": role in allowed})
        if role not in allowed:
            return {"error": "forbidden", "detail": f"{role} may not call {method} on {fed}"}
        if method == "status":
            return {"ok": True, "federations": sorted(self.models), "round": self.round}
        if method == "get_model":
            return {"model": pack(self.models[fed]), "round": self.round[fed]}
        if method == "submit_update":
            u = unpack(msg["update"])
            if u.shape != self.models[fed].shape:
                return {"error": "bad shape"}
            with self.lock:
                if int(msg.get("round", self.round[fed])) != self.round[fed]:
                    return {"error": "stale round", "round": self.round[fed]}
                if any(c == cn for c, _, _ in self.pending[fed]):
                    return {"error": "duplicate update for this round"}
                self.pending[fed].append((cn, u, float(msg["weight"])))
                if len(self.pending[fed]) == self.expected[fed]:
                    w = np.array([x[2] for x in self.pending[fed]])
                    agg = sum(x[1] * wi for x, wi in zip(self.pending[fed], w / w.sum(), strict=True))
                    self.models[fed] = (self.models[fed] + agg).astype(np.float32)
                    self.pending[fed] = []
                    self.round[fed] += 1
                    self.round_done[fed].set()
            return {"ok": True}
        return {"error": "unknown method"}


def server_context(ca_pem: Path, cert: Path, key: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_cert_chain(cert, key)
    ctx.load_verify_locations(ca_pem)
    return ctx


def client_context(ca_pem: Path, cert: Path, key: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(cert, key)
    ctx.load_verify_locations(ca_pem)
    ctx.check_hostname = True
    return ctx


def serve(coord: Coordinator, ctx: ssl.SSLContext, host: str = "127.0.0.1", port: int = 0):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                tls = ctx.wrap_socket(self.request, server_side=True)
            except (ssl.SSLError, OSError):
                return
            der = tls.getpeercert(binary_form=True)
            cert = x509.load_der_x509_certificate(der)
            if cert.serial_number in coord.revoked:
                _send(tls, {"error": "revoked"})
                tls.close()
                return
            cn = cert.subject.get_attributes_for_oid(x509.NameOID.COMMON_NAME)[0].value
            role = cert.subject.get_attributes_for_oid(x509.NameOID.ORGANIZATIONAL_UNIT_NAME)[0].value
            try:
                while True:
                    msg = _recv(tls)
                    _send(tls, coord.handle(cn, role, msg))
            except (ConnectionError, ssl.SSLError, OSError, ValueError):
                pass
            finally:
                tls.close()

    srv = socketserver.ThreadingTCPServer((host, port), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class Client:
    def __init__(self, ctx: ssl.SSLContext, host: str, port: int, server_name: str = "coordinator"):
        raw = socket.create_connection((host, port), timeout=10)
        self.sock = ctx.wrap_socket(raw, server_hostname=server_name)
        self.sent = 0

    def call(self, **msg) -> dict:
        self.sent += _send(self.sock, msg)
        return _recv(self.sock)

    def close(self):
        self.sock.close()
