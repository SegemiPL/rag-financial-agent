from score_5090 import blind_id
from validate_5090 import read_completed, server_command


def test_server_command_uses_single_slot_and_reasoning_mode():
    model = {
        "id": "candidate",
        "hf_model": "owner/repo:Q4_K_M",
        "gguf_file": "model.gguf",
        "context_size": 8192,
        "enable_thinking": False,
    }
    command = server_command("llama-server", model, 8080)
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("--reasoning") + 1] == "off"
    assert "owner/repo:Q4_K_M" in command


def test_server_command_can_use_local_model(tmp_path):
    model_path = tmp_path / "model.gguf"
    model_path.touch()
    model = {
        "id": "candidate",
        "hf_model": "owner/repo:Q4_K_M",
        "gguf_file": "model.gguf",
    }
    command = server_command("llama-server", model, 8080, tmp_path)
    assert command[command.index("--model") + 1] == str(model_path)
    assert "-hf" not in command


def test_completed_results_ignore_errors(tmp_path):
    results = tmp_path / "candidate.jsonl"
    results.write_text(
        '{"test_id":"A","trial":1,"answer":"ok"}\n{"test_id":"B","trial":1,"error":"timeout"}\n',
        encoding="utf-8",
    )
    assert read_completed(results) == {("A", 1)}


def test_blind_id_is_stable_and_salted():
    assert blind_id("model-a", "salt") == blind_id("model-a", "salt")
    assert blind_id("model-a", "salt") != blind_id("model-a", "other")
