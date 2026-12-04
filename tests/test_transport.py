import ssl

import numpy as np
import pytest

from fsn.transport import channel, pki


@pytest.fixture()
def net(tmp_path):
    ca = pki.CA()
    (tmp_path / "ca.crt").write_bytes(ca.pem)
    srv_c, srv_k = pki.write(tmp_path, "coordinator", ca.issue("coordinator", "coordinator", server=True))
    coord = channel.Coordinator({"outcome": np.zeros(4, np.float32), "triage": np.zeros(2, np.float32)},
                                expected={"outcome": 3, "triage": 1}, revoked=ca.revoked)
    srv = channel.serve(coord, channel.server_context(tmp_path / "ca.crt", srv_c, srv_k))
    yield ca, coord, srv.server_address[1], tmp_path
    srv.shutdown()


def client(ca, tmp, port, name, role, **kw):
    issued = ca.issue(name, role, **kw)
    c, k = pki.write(tmp, name, issued)
    return channel.Client(channel.client_context(tmp / "ca.crt", c, k), "127.0.0.1", port), issued


def test_a_round_over_mutual_tls(net):
    ca, coord, port, tmp = net
    for i, w in enumerate([100, 300, 600]):
        cl, _ = client(ca, tmp, port, f"hospital-{i}", "hospital")
        g = channel.unpack(cl.call(federation="outcome", method="get_model")["model"])
        assert g.shape == (4,)
        assert cl.call(federation="outcome", method="submit_update", update=channel.pack(np.full(4, i + 1.0)), weight=w)["ok"]
        cl.close()
    assert coord.round_done["outcome"].wait(2)
    assert np.allclose(coord.models["outcome"], (1 * 100 + 2 * 300 + 3 * 600) / 1000)


def test_roles_are_enforced(net):
    ca, coord, port, tmp = net
    amb, _ = client(ca, tmp, port, "ambulance-1", "edge")
    assert amb.call(federation="outcome", method="submit_update", update=channel.pack(np.zeros(4)), weight=1)["error"] == "forbidden"
    assert "model" in amb.call(federation="triage", method="get_model")
    amb.close()
    assert any(not a["allowed"] for a in coord.audit)


def test_revoked_certificate_is_refused(net):
    ca, coord, port, tmp = net
    cl, issued = client(ca, tmp, port, "hospital-x", "hospital")
    cl.close()
    ca.revoke(issued.serial)
    cl2 = channel.Client(channel.client_context(tmp / "ca.crt", tmp / "hospital-x.crt", tmp / "hospital-x.key"), "127.0.0.1", port)
    with pytest.raises((ConnectionError, ssl.SSLError, OSError)):
        r = cl2.call(federation="outcome", method="get_model")
        assert r.get("error") == "revoked"
        cl2.call(federation="outcome", method="get_model")


def test_foreign_ca_and_expired_certificates_fail_the_handshake(net):
    ca, coord, port, tmp = net
    other = pki.CA("other-ca")
    c, k = pki.write(tmp, "intruder", other.issue("intruder", "hospital"))
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        cl = channel.Client(channel.client_context(tmp / "ca.crt", c, k), "127.0.0.1", port)
        cl.call(federation="outcome", method="get_model")
    c, k = pki.write(tmp, "old", ca.issue("old", "hospital", days=1, valid_from_days=-10))
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        cl = channel.Client(channel.client_context(tmp / "ca.crt", c, k), "127.0.0.1", port)
        cl.call(federation="outcome", method="get_model")


def test_stale_round_updates_are_refused(net):
    ca, coord, port, tmp = net
    cl, _ = client(ca, tmp, port, "hospital-late", "hospital")
    r = cl.call(federation="outcome", method="submit_update", update=channel.pack(np.zeros(4)), weight=1, round=5)
    assert r["error"] == "stale round"
    cl.close()


def test_hospital_processes_train_a_model_over_mutual_tls(tmp_path):
    from fsn.transport import node
    r = node.demo(["geneva_cc", "milan_cc", "lyon_pc"], rounds=5, workdir=tmp_path)
    assert r["coordinator"]["rounds"] == 5 and r["coordinator"]["denied"] == 0
    assert len(r["sites"]) == 3
    gain = [s["auroc_final"] - s["auroc_round0"] for s in r["sites"]]
    assert np.mean(gain) > 0.1 and min(s["auroc_final"] for s in r["sites"]) > 0.6   # from a random start to a useful model
    audit = (tmp_path / "out" / "audit.json").read_text()
    assert "patient" not in audit and "glucose" not in audit     # the coordinator log holds calls, not records
