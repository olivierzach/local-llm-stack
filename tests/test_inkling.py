import json
from pathlib import Path

import yaml

from tools.spark_cluster.gateway import validate_registry


ROOT = Path(__file__).resolve().parents[1]
MODEL = "local-inkling-2-mini"
REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
IMAGE = "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"


def test_inkling_compose_is_immutable_and_matches_the_live_contract():
    compose = yaml.safe_load((ROOT / "cluster/inkling-2-mini.compose.yml").read_text())
    service = compose["services"]["inkling-2-mini"]
    command = service["command"]

    assert service["image"] == IMAGE
    assert service["network_mode"] == "host"
    assert service["restart"] == "unless-stopped"
    assert command[0].endswith(f"/snapshots/{REVISION}")
    assert command[command.index("--served-model-name") + 1] == MODEL
    assert command[command.index("--port") + 1] == "8125"
    assert command[command.index("--max-model-len") + 1] == "262144"
    assert command[command.index("--reasoning-parser") + 1] == "inkling"
    assert command[command.index("--tool-call-parser") + 1] == "inkling"


def test_inkling_replica_route_is_valid_and_matches_litellm():
    registry = json.loads((ROOT / "cluster/routes/inkling-2-mini.json").read_text())
    validate_registry(registry)
    route = registry["routes"][MODEL]
    replicas = route["replicas"]

    assert route["context_tokens"] == 262144
    assert route["max_output_tokens"] == 8192
    assert route["model_root"].endswith(f"/snapshots/{REVISION}")
    assert [item["base_url"] for item in replicas] == [
        "http://10.10.20.1:8125/v1",
        "http://10.10.20.2:8125/v1",
    ]

    litellm = yaml.safe_load((ROOT / "config/litellm.yaml").read_text())
    entries = [item for item in litellm["model_list"] if item["model_name"] == MODEL]
    assert [item["litellm_params"]["api_base"] for item in entries] == [
        "http://10.10.20.1:8125/v1",
        "http://10.10.20.2:8125/v1",
    ]
