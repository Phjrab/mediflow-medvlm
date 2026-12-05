import json

import pytest

from mediflow_medvlm import cli, devices


@pytest.mark.parametrize(
    ("host", "user"),
    [(None, None), ("device.example", None), (None, "operator")],
)
def test_unconfigured_inventory_writes_blocked_receipt_without_ssh(tmp_path, monkeypatch, host, user):
    monkeypatch.delenv("MEDVLM_JETSON_HOST", raising=False)
    monkeypatch.delenv("MEDVLM_JETSON_USER", raising=False)
    monkeypatch.setattr(devices, "execute", lambda *a, **kw: pytest.fail("unexpected device access"))

    result = devices.device_run(tmp_path, host=host, user=user)

    assert result["status"] == "BLOCKED_ACCESS"
    assert result["reason_code"] == "DEVICE_TARGET_UNCONFIGURED"
    assert result["device_outcome"] == "NOT_RUN"
    assert result["evidence_level"] == "IMPLEMENTED_ONLY"
    for filename in ("run_manifest.json", "summary.json"):
        assert json.loads((tmp_path / filename).read_text()) == result


@pytest.mark.parametrize("explicit", [False, True])
def test_inventory_resolves_environment_and_cli_target(tmp_path, monkeypatch, capsys, explicit):
    monkeypatch.setenv("MEDVLM_JETSON_HOST", "first.example")
    monkeypatch.setenv("MEDVLM_JETSON_USER", "operator")
    calls = []

    def mock_execute(host, user, remote_python, payload, timeout):
        calls.append((host, user, remote_python, payload, timeout))
        return 0, '{"status":"SUCCEEDED"}', ""

    monkeypatch.setattr(devices, "execute", mock_execute)
    args = ["device", "inventory", "--output", str(tmp_path)]
    if explicit:
        args += ["--host", "second.example", "--user", "reviewer"]
    cli.main(args)

    target = ("second.example", "reviewer") if explicit else ("first.example", "operator")
    assert calls == [(*target, "python3", {"action": "inventory"}, 30)]
    assert json.loads(capsys.readouterr().out)["status"] == "SUCCEEDED"
