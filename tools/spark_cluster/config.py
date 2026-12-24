"""Strict versioned configuration and side-effect-free deployment planning."""
from __future__ import annotations

import hashlib
import ipaddress
import json
from pathlib import Path
import re


class ConfigError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ConfigError(message)


def fields(value, required, optional=()):
    require(isinstance(value, dict), "expected an object")
    require(not (set(required) - value.keys()), f"missing fields: {set(required) - value.keys()}")
    require(not (value.keys() - set(required) - set(optional)),
            f"unknown fields: {value.keys() - set(required) - set(optional)}")


def name(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", value),
            f"invalid identifier: {value!r}")
    return value


def integer(value, low, high):
    require(type(value) is int and low <= value <= high, f"expected integer {low}..{high}")


def absolute(value):
    require(isinstance(value, str) and value.startswith("/") and
            ".." not in Path(value).parts and not any(c in value for c in "\n\r\x00:$"),
            "expected an absolute path without traversal or Compose interpolation")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def validate_inventory(inv):
    fields(inv, ("version", "nodes"))
    require(inv["version"] == 1, "unsupported inventory version")
    require(isinstance(inv["nodes"], dict) and inv["nodes"], "nodes must be a nonempty mapping")
    hosts, ips = set(), set()
    for key, node in inv["nodes"].items():
        name(key)
        fields(node, ("hostname", "ssh", "architecture", "gpus", "cache", "projects", "fabric"))
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", node["hostname"]), "invalid hostname")
        require(node["hostname"] not in hosts, "duplicate hostname")
        hosts.add(node["hostname"])
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]*", node["ssh"]), "invalid SSH target")
        require(node["architecture"] in ("aarch64", "x86_64"), "unsupported architecture")
        integer(node["gpus"], 1, 8)
        absolute(node["cache"])
        absolute(node["projects"])
        require(isinstance(node["fabric"], list) and node["fabric"], "fabric required")
        interfaces = set()
        for rail in node["fabric"]:
            fields(rail, ("interface", "ip", "rdma"))
            for key in ("interface", "rdma"):
                require(re.fullmatch(r"[A-Za-z0-9_]+", rail[key]), "invalid interface")
            ipaddress.IPv4Address(rail["ip"])
            require(rail["ip"] not in ips and rail["interface"] not in interfaces,
                    "duplicate fabric address/interface")
            ips.add(rail["ip"])
            interfaces.add(rail["interface"])


def is_deepseek(recipe):
    return 'deepseek_v4' in recipe or recipe.get('kind') == 'tensorfold'


def deepseek_concurrency(recipe):
    if is_deepseek(recipe) and recipe['max_num_seqs'] > 1:
        return sorted({1, 2, recipe['max_num_seqs']})
    return []


def validate_recipe(r):
    if isinstance(r, dict) and r.get("kind") == "tensorfold":
        from .tensorfold import validate
        return validate(r)
    fields(r, ("version", "kind", "image", "model", "revision", "alias", "context_tokens",
               "max_output_tokens", "capabilities", "dtype", "gpu_memory_utilization",
               "min_available_mib", "max_num_seqs", "extra_args", "parallelism", "validation"),
           ("tool_call_parser", "default_chat_template_kwargs", "image_processing", "runtime_cache", "load_strategy", "mamba_cache_mode", "speculative_config", "async_scheduling", "nccl_launch_order_implicit", "flashinfer_sampler", "disable_pynccl", "nccl_library", "deepseek_v4", "glm53", "cuda_error_logging", "prefix_caching", "kv_transfer"))
    require(r["version"] == 1 and r["kind"] == "vllm", "unsupported recipe version/kind")
    require(re.fullmatch(r"[a-zA-Z0-9./_-]+@sha256:[0-9a-f]{64}", r["image"]),
            "image must be an immutable registry digest")
    require(re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", r["model"]), "invalid HF model")
    require(re.fullmatch(r"[0-9a-f]{40}", r["revision"]), "model revision must be a commit SHA")
    name(r["alias"])
    integer(r["context_tokens"], 256, 2097152)
    integer(r["max_output_tokens"], 1, r["context_tokens"] - 1)
    integer(r["min_available_mib"], 1024, 4194304)
    integer(r["max_num_seqs"], 1, 4096)
    require(type(r["gpu_memory_utilization"]) in (float, int) and
            0.01 <= r["gpu_memory_utilization"] <= 0.95, "invalid GPU memory utilization")
    require(r["dtype"] in ("auto", "bfloat16", "float16", "float32"), "invalid dtype")
    fields(r["capabilities"], ("text", "vision", "tools", "streaming"))
    require(all(type(v) is bool for v in r["capabilities"].values()), "capabilities must be booleans")
    require(r.get("tool_call_parser") in (None, "hermes", "deepseek_v4", "glm47"), "unsupported tool parser")
    require(r["capabilities"]["tools"] == bool(r.get("tool_call_parser")),
            "tool capability requires an explicit supported parser")
    if "default_chat_template_kwargs" in r:
        kwargs = r["default_chat_template_kwargs"]
        if "deepseek_v4" in r:
            fields(kwargs, ("thinking", "reasoning_effort"))
            require(type(kwargs["thinking"]) is bool, "thinking must be a boolean")
            require(kwargs["reasoning_effort"] in ("low", "high", "max"), "unsupported reasoning effort")
            if kwargs["reasoning_effort"] == "max":
                require(r["context_tokens"] >= 393216, "max reasoning requires at least 384K context")
        elif "glm53" in r:
            fields(kwargs, ("enable_thinking", "reasoning_effort"))
            require(type(kwargs['enable_thinking']) is bool, 'enable_thinking must be boolean')
            require(kwargs['reasoning_effort'] in ('low', 'high', 'max'), 'invalid GLM reasoning effort')
        else:
            fields(kwargs, ("enable_thinking",))
            require(type(kwargs["enable_thinking"]) is bool, "enable_thinking must be a boolean")
    if "deepseek_v4" in r:
        ds = r["deepseek_v4"]
        fields(ds, ("backend", "kv_cache_dtype", "block_size", "max_num_batched_tokens"),
               ("cudagraph_capture_size", "attention_backend", "linear_backend", "disable_shared_experts_stream", "cuda_launch_blocking", "source_overlays", "moe_force_a16"))
        require(ds["backend"] in ("b12x", "flashinfer_b12x"), "unsupported DeepSeek V4 backend")
        if ds["backend"] == "flashinfer_b12x":
            require(ds.get("linear_backend") == "auto", "Mia requires its explicit auto linear backend")
            require(ds.get("moe_force_a16") is True, "Mia requires BF16 expert activations")
            require(not ds.get("source_overlays"), "eugr source overlays cannot be applied to Mia")
        else:
            require(ds.get("linear_backend", "b12x") == "b12x", "eugr requires the B12X linear backend")
        if "source_overlays" in ds:
            overlays = ds["source_overlays"]
            allowed = {"vllm/models/deepseek_v4/nvidia/model.py", "vllm/models/deepseek_v4/nvidia/mtp.py", "b12x/_lib/dense_gemm.py"}
            require(isinstance(overlays, list) and 1 <= len(overlays) <= len(allowed), "invalid DeepSeek source overlays")
            seen = set()
            for overlay in overlays:
                fields(overlay, ("path", "sha256"))
                require(overlay["path"] in allowed and overlay["path"] not in seen, "unsupported or duplicate source overlay")
                seen.add(overlay["path"])
                require(isinstance(overlay["sha256"], str) and re.fullmatch(r"[a-f0-9]{64}", overlay["sha256"]), "invalid source overlay SHA-256")
        if "cuda_launch_blocking" in ds:
            require(type(ds["cuda_launch_blocking"]) is bool, "CUDA launch blocking must be boolean")
            require("--enforce-eager" in r["extra_args"], "CUDA launch blocking requires eager execution")
        if "disable_shared_experts_stream" in ds:
            require(type(ds["disable_shared_experts_stream"]) is bool, "shared expert stream switch must be boolean")
        if "moe_force_a16" in ds:
            require(type(ds["moe_force_a16"]) is bool, "MoE A16 switch must be boolean")
        if "attention_backend" in ds:
            require(ds["backend"] == "b12x", "alternate attention is an eugr diagnostic only")
            require(ds["attention_backend"] in ("b12x", "flashinfer-sm120"), "unsupported DeepSeek V4 attention backend")
            require("speculative_config" not in r, "alternate attention is a non-speculative diagnostic only")
        require(ds["kv_cache_dtype"] == "fp8", "unsupported DeepSeek V4 KV dtype")
        require(type(ds["block_size"]) is int and ds["block_size"] == 256, "DeepSeek V4 requires block size 256")
        integer(ds["max_num_batched_tokens"], 256, 32768)
        if "cudagraph_capture_size" in ds:
            integer(ds["cudagraph_capture_size"], 1, 128)
            require("--enforce-eager" not in r["extra_args"], "CUDA graphs conflict with eager execution")
        require(r["model"] == "deepseek-ai/DeepSeek-V4-Flash-0731", "DeepSeek V4 profile requires the 0731 checkpoint")
        require(r.get("tool_call_parser") == "deepseek_v4", "DeepSeek V4 requires its tokenizer/tool parser")
    elif r.get("tool_call_parser") == "deepseek_v4":
        raise ConfigError("DeepSeek V4 parser requires its runtime profile")
    if 'glm53' in r:
        require('deepseek_v4' not in r, 'runtime profiles are mutually exclusive')
        glm = r['glm53']
        fields(glm, ('backend', 'block_size', 'kv_cache_dtype', 'max_num_batched_tokens', 'max_images', 'source_overlays'))
        require(glm['backend'] == 'w4a16-marlin', 'unsupported GLM backend')
        require(r['model'] == 'canada-quant/glm-5.3-w4a16-mtp' and r.get('tool_call_parser') == 'glm47', 'GLM profile requires its model and parser')
        require(type(glm['block_size']) is int and glm['block_size'] == 2304, 'unsupported GLM block size')
        require(glm['kv_cache_dtype'] == 'fp8_e4m3', 'unsupported GLM KV dtype')
        integer(glm['max_num_batched_tokens'], 2048, 16384)
        integer(glm['max_images'], 1, 4)
        require('--enforce-eager' in r['extra_args'], 'GLM candidate requires eager execution')
        require('image_processing' not in r, 'GLM uses its native image processor')
        allowed = {'chat_template_mm.jinja', 'vllm/v1/core/kv_cache_coordinator.py',
                   'vllm/model_executor/layers/sparse_attn_indexer_kpool.py', 'vllm/models/glm5next/nvidia/model.py'}
        require(isinstance(glm['source_overlays'], list), 'GLM source overlays must be a list')
        seen = set()
        for overlay in glm['source_overlays']:
            fields(overlay, ('path', 'sha256'))
            require(overlay['path'] in allowed and overlay['path'] not in seen, 'unsupported or duplicate GLM overlay')
            seen.add(overlay['path'])
            require(isinstance(overlay['sha256'], str) and re.fullmatch(r'[a-f0-9]{64}', overlay['sha256']), 'invalid GLM overlay SHA-256')
        require('chat_template_mm.jinja' in seen, 'GLM needs the pinned multimodal chat template')
    elif r.get('tool_call_parser') == 'glm47':
        raise ConfigError('GLM parser requires its runtime profile')
    if "mamba_cache_mode" in r:
        require(r["mamba_cache_mode"] in ("none", "align"), "unsupported hybrid cache mode")
    if "async_scheduling" in r:
        require(type(r["async_scheduling"]) is bool, "async_scheduling must be a boolean")
    if "prefix_caching" in r:
        require(type(r["prefix_caching"]) is bool, "prefix_caching must be a boolean")
        require("--enable-prefix-caching" not in r["extra_args"],
                "prefix_caching must not also be set through extra_args")
    if "kv_transfer" in r:
        transfer = r["kv_transfer"]
        fields(transfer, ("role", "side_channel_port", "buffer_device", "transport"))
        require(transfer["role"] in ("kv_producer", "kv_consumer"), "unsupported KV transfer role")
        integer(transfer["side_channel_port"], 1024, 65535)
        require(transfer["buffer_device"] in ("cuda", "cpu"), "unsupported KV buffer device")
        require(transfer["transport"] in ("rdma", "tcp"), "unsupported KV transport")
        require(r["parallelism"] == ["single"], "KV transfer supports single mode only")
        require("speculative_config" not in r, "KV transfer does not support speculation")
    if "cuda_error_logging" in r:
        require(type(r["cuda_error_logging"]) is bool, "cuda_error_logging must be a boolean")
    if "nccl_launch_order_implicit" in r:
        require(type(r["nccl_launch_order_implicit"]) is bool,
                "nccl_launch_order_implicit must be a boolean")
    if "flashinfer_sampler" in r:
        require(type(r["flashinfer_sampler"]) is bool, "flashinfer_sampler must be a boolean")
    if "disable_pynccl" in r:
        require(type(r["disable_pynccl"]) is bool, "disable_pynccl must be a boolean")
    if "nccl_library" in r:
        fields(r['nccl_library'], ('version', 'sha256'))
        require(isinstance(r['nccl_library']['version'], str) and re.fullmatch(r'2\.[0-9]+\.[0-9]+', r['nccl_library']['version']), 'invalid NCCL version')
        require(isinstance(r['nccl_library']['sha256'], str) and re.fullmatch(r'[a-f0-9]{64}', r['nccl_library']['sha256']), 'invalid NCCL SHA-256')
    if "speculative_config" in r:
        speculative = r["speculative_config"]
        require(isinstance(speculative, dict), "speculative_config must be an object")
        if speculative.get("method") == "dspark":
            fields(speculative, ("method", "num_speculative_tokens", "draft_sample_method", "attention_backend"))
            require("deepseek_v4" in r, "DSpark requires the DeepSeek V4 runtime profile")
            require(speculative["draft_sample_method"] == "probabilistic", "unsupported DSpark sampling")
            expected_attention = ("FLASHINFER_MLA_SPARSE_DSV4"
                                  if r["deepseek_v4"]["backend"] == "flashinfer_b12x" else "B12X")
            require(speculative["attention_backend"] == expected_attention,
                    "DSpark attention must match the DeepSeek runtime backend")
        elif speculative.get('method') == 'dflash':
            fields(speculative, ('method', 'model', 'revision', 'num_speculative_tokens'))
            require('glm53' in r, 'DFlash requires the GLM runtime profile')
            require(speculative['model'] == 'incoai/GLM-5.3-Flash-DFlash2', 'unsupported DFlash model')
            require(isinstance(speculative['revision'], str) and re.fullmatch(r'[a-f0-9]{40}', speculative['revision']), 'DFlash revision must be pinned')
            require(type(speculative['num_speculative_tokens']) is int and speculative['num_speculative_tokens'] == 7, 'GLM DFlash candidate requires K=7')
        else:
            fields(speculative, ("method", "num_speculative_tokens"))
            require(speculative["method"] == "mtp", "unsupported speculative method")
            require("deepseek_v4" not in r, "0731 carries DSpark, not an MTP head")
        integer(speculative["num_speculative_tokens"], 1, 8)
    if "load_strategy" in r:
        require(r["load_strategy"] in ("lazy", "eager", "prefetch"), "unsupported weight load strategy")
    if "runtime_cache" in r:
        require(type(r["runtime_cache"]) is bool, "runtime_cache must be a boolean")
    if "image_processing" in r:
        require(r["capabilities"]["vision"], "image processing requires vision capability")
        image = r["image_processing"]
        fields(image, ("max_images", "min_pixels", "max_pixels"))
        integer(image["max_images"], 1, 8)
        integer(image["min_pixels"], 1024, 16777216)
        integer(image["max_pixels"], image["min_pixels"], 16777216)
    # Keep lifecycle-critical options under manifest control. Extend this allowlist
    # alongside a pinned runtime recipe and its validation, not arbitrary overrides.
    require(isinstance(r["extra_args"], list) and
            all(a in ("--enforce-eager", "--enable-prefix-caching", "--disable-custom-all-reduce")
                for a in r["extra_args"]), "unsupported extra vLLM argument")
    require(isinstance(r["parallelism"], list) and r["parallelism"] and
            set(r["parallelism"]) <= {"single", "tensor", "pipeline"}, "invalid parallelism")


def load(root, inventory, deployment, recipe_file=None):
    inv = read(inventory)
    validate_inventory(inv)
    d = read(deployment)
    fields(d, ("version", "name", "recipe", "nodes", "coordinator", "mode",
               "tensor_parallel", "pipeline_parallel", "port"), ("master_port",))
    require(d["version"] == 1, "unsupported deployment version")
    name(d["name"])
    name(d["recipe"])
    require(isinstance(d["nodes"], list) and d["nodes"] and
            all(isinstance(n, str) for n in d["nodes"]), "nodes must be a nonempty list")
    require(len(set(d["nodes"])) == len(d["nodes"]), "duplicate node placement")
    require(set(d["nodes"]) <= inv["nodes"].keys(), "unknown node")
    require(d["coordinator"] in d["nodes"], "coordinator must be a deployment member")
    integer(d["port"], 1024, 65535)
    if "master_port" in d:
        integer(d["master_port"], 1024, 65535)
        require(d["master_port"] != d["port"], "master and API ports must differ")
    integer(d["tensor_parallel"], 1, 64)
    integer(d["pipeline_parallel"], 1, 64)
    r = read(recipe_file if recipe_file is not None else
             Path(root) / "cluster" / "recipes" / (d["recipe"] + ".json"))
    validate_recipe(r)
    require(d["mode"] in r["parallelism"], "recipe does not support this parallelism mode")
    gpus = sum(inv["nodes"][n]["gpus"] for n in d["nodes"])
    require(d["tensor_parallel"] * d["pipeline_parallel"] == gpus,
            "TP × PP must equal allocated GPUs; use independent deployments for replicas")
    if d["mode"] == "single":
        require(len(d["nodes"]) == 1 and gpus == 1, "single mode requires one GPU on one node")
    elif d["mode"] == "tensor":
        require(d["tensor_parallel"] > 1 and d["pipeline_parallel"] == 1, "invalid tensor placement")
    elif d["mode"] == "pipeline":
        require(d["pipeline_parallel"] > 1, "invalid pipeline placement")
    return inv, r, d


def runtime_cache_name(recipe, deployment, node_id, architecture):
    # Validation, naming, loading and diagnostic logging do not change compiled computation.
    compute = {key: value for key, value in recipe.items()
               if key not in ("validation", "alias", "load_strategy", "cuda_error_logging")}
    ordered = [deployment["coordinator"]] + [n for n in deployment["nodes"] if n != deployment["coordinator"]]
    identity = {"cache_format": 1, "recipe": compute, "architecture": architecture,
                "mode": deployment["mode"], "tensor_parallel": deployment["tensor_parallel"],
                "pipeline_parallel": deployment["pipeline_parallel"], "rank": ordered.index(node_id)}
    return "spark-runtime-" + hashlib.sha256(canonical(identity).encode()).hexdigest()


def plan(inv, recipe, deployment):
    """Return an immutable desired state. Rendering never contacts a host."""
    require(deployment["mode"] in recipe["parallelism"], "recipe does not support this parallelism mode")
    if "kv_transfer" in recipe:
        require(deployment["mode"] == "single" and len(deployment["nodes"]) == 1 and
                inv["nodes"][deployment["nodes"][0]]["gpus"] == 1 and
                deployment["tensor_parallel"] == deployment["pipeline_parallel"] == 1,
                "KV transfer requires one GPU on one node in single mode")
        require("speculative_config" not in recipe, "KV transfer does not support speculation")
        require(recipe["kv_transfer"]["side_channel_port"] not in
                (deployment["port"], deployment.get("master_port")),
                "KV side-channel and API/master ports must differ")
    if 'glm53' in recipe:
        require(deployment['tensor_parallel'] == 2 and deployment['pipeline_parallel'] == 1 and len(deployment['nodes']) == 2,
                'GLM runtime candidate supports two-node TP2 only')
    if recipe.get("speculative_config"):
        require(deployment["pipeline_parallel"] == 1,
                "MTP with pipeline parallelism is not validated by this controller")
    if deployment["mode"] != "single":
        require("master_port" in deployment, "distributed deployments require an explicit master_port")
    identity = {"renderer": 2, "recipe": recipe, "deployment": deployment,
                "nodes": {n: inv["nodes"][n] for n in deployment["nodes"]}}
    digest = hashlib.sha256(canonical(identity).encode()).hexdigest()
    owner = deployment["name"] + "-" + digest[:12]
    result = {"version": 1, "owner": owner, "digest": digest, **identity, "compose": {}}
    for node_id, node in identity["nodes"].items():
        if recipe["kind"] == "tensorfold":
            from .tensorfold import compose
            result["compose"][node_id] = compose(result, node_id)
            continue
        ip = node["fabric"][0]["ip"]
        model_path = "/cache/hub/models--" + recipe["model"].replace("/", "--") + "/snapshots/" + recipe["revision"]
        cmd = ["-m", "vllm.entrypoints.openai.api_server", "--model", model_path,
               "--served-model-name", recipe["alias"], "--host", ip,
               "--port", str(deployment["port"]), "--dtype", recipe["dtype"],
               "--max-model-len", str(recipe["context_tokens"]),
               "--gpu-memory-utilization", str(recipe["gpu_memory_utilization"]),
               "--max-num-seqs", str(recipe["max_num_seqs"])] + recipe["extra_args"]
        if "mamba_cache_mode" in recipe:
            cmd += ["--mamba-cache-mode", recipe["mamba_cache_mode"]]
        if "speculative_config" in recipe:
            speculative = dict(recipe['speculative_config'])
            if speculative.get('method') == 'dflash':
                speculative['model'] = '/cache/hub/models--' + speculative['model'].replace('/', '--') + '/snapshots/' + speculative.pop('revision')
            cmd += ["--speculative-config", canonical(speculative)]
        if "async_scheduling" in recipe:
            cmd += ["--async-scheduling" if recipe["async_scheduling"] else "--no-async-scheduling"]
        if "prefix_caching" in recipe:
            cmd += ["--enable-prefix-caching" if recipe["prefix_caching"] else "--no-enable-prefix-caching"]
        if "kv_transfer" in recipe:
            transfer = recipe["kv_transfer"]
            cmd += ["--kv-transfer-config", canonical({
                "kv_connector": "NixlConnector", "kv_role": transfer["role"],
                "kv_buffer_device": transfer["buffer_device"],
                "kv_load_failure_policy": "fail", "kv_connector_extra_config": {"backends": ["UCX"]}})]
        if "load_strategy" in recipe:
            cmd += ["--safetensors-load-strategy", recipe["load_strategy"]]
        if recipe.get("tool_call_parser"):
            cmd += ["--enable-auto-tool-choice", "--tool-call-parser", recipe["tool_call_parser"]]
        if "default_chat_template_kwargs" in recipe:
            cmd += ["--default-chat-template-kwargs", canonical(recipe["default_chat_template_kwargs"])]
        if "deepseek_v4" in recipe:
            ds = recipe["deepseek_v4"]
            cmd += ["--tokenizer-mode", "deepseek_v4", "--reasoning-parser", "deepseek_v4",
                    "--reasoning-config", canonical({"reasoning_parser": "deepseek_v4", "reasoning_start_str": "", "reasoning_end_str": ""}),
                    "--kv-cache-dtype", ds["kv_cache_dtype"], "--block-size", str(ds["block_size"]),
                    "--max-num-batched-tokens", str(ds["max_num_batched_tokens"]),
                    "--moe-backend", ds["backend"], "--linear-backend", ds.get("linear_backend", "b12x"),
                    "--attention-backend", "FLASHINFER_MLA_SPARSE_DSV4"
                    if ds["backend"] == "flashinfer_b12x" or ds.get("attention_backend") == "flashinfer-sm120" else "B12X"]
            if "cudagraph_capture_size" in ds:
                cmd += ["--max-cudagraph-capture-size", str(ds["cudagraph_capture_size"]),
                        "--compilation-config", canonical({"cudagraph_mode": "FULL_AND_PIECEWISE", "custom_ops": ["all"]})]
        if 'glm53' in recipe:
            glm = recipe['glm53']
            cmd += ['--reasoning-parser', 'glm45', '--moe-backend', 'marlin',
                    '--kv-cache-dtype', glm['kv_cache_dtype'], '--block-size', str(glm['block_size']),
                    '--max-num-batched-tokens', str(glm['max_num_batched_tokens']),
                    '--no-enable-flashinfer-autotune', '--chat-template', '/opt/spark-runtime/chat_template_mm.jinja',
                    '--limit-mm-per-prompt', canonical({'image': glm['max_images'], 'video': 0})]
        if "image_processing" in recipe:
            image = recipe["image_processing"]
            cmd += ["--limit-mm-per-prompt", canonical({"image": image["max_images"], "video": 0}),
                    "--mm-processor-kwargs", canonical({"min_pixels": image["min_pixels"], "max_pixels": image["max_pixels"]})]
        service = {
            "image": recipe["image"], "pull_policy": "never", "init": True,
            "container_name": "spark-" + owner, "labels": {"io.spark.owner": owner, "io.spark.digest": digest},
            "network_mode": "host", "ipc": "host", "gpus": "all", "restart": "no",
            "entrypoint": ["python3"], "command": cmd,
            "environment": {"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                            "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"},
            "volumes": [{"type": "bind", "source": node["cache"], "target": "/cache", "read_only": True}],
            "logging": {"driver": "json-file", "options": {"max-size": "20m", "max-file": "3"}},
            "healthcheck": {"test": ["CMD", "python3", "-c",
                           f"import urllib.request; urllib.request.urlopen('http://{ip}:{deployment['port']}/health', timeout=2)"],
                            "interval": "10s", "timeout": "3s", "retries": 6, "start_period": "180s"}
        }
        if "kv_transfer" in recipe:
            transfer = recipe["kv_transfer"]
            rail = node["fabric"][0]
            rdma = transfer["transport"] == "rdma"
            service["environment"].update({
                "VLLM_NIXL_SIDE_CHANNEL_HOST": ip,
                "VLLM_NIXL_SIDE_CHANNEL_PORT": str(transfer["side_channel_port"]),
                "UCX_NET_DEVICES": rail["rdma"] + ":1" if rdma else rail["interface"],
                "UCX_TLS": ("rc,ud" if rdma else "tcp") + ",sm,self,cuda_copy,cuda_ipc"})
            service["devices"] = ["/dev/infiniband:/dev/infiniband"]
            service["cap_add"] = ["IPC_LOCK"]
            service["ulimits"] = {"memlock": {"soft": -1, "hard": -1}}
        if recipe.get("cuda_error_logging"):
            service["environment"].update({"CUDA_LOG_FILE": "stderr", "TORCH_SHOW_CPP_STACKTRACES": "1"})
        if "flashinfer_sampler" in recipe:
            service["environment"]["VLLM_USE_FLASHINFER_SAMPLER"] = (
                "1" if recipe["flashinfer_sampler"] else "0")
        if 'glm53' in recipe:
            service['environment'].update({'TORCH_CUDA_ARCH_LIST': '12.1a', 'FLASHINFER_CUDA_ARCH_LIST': '12.1a',
                'FLASHINFER_DISABLE_VERSION_CHECK': '1', 'VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS': '3600',
                'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'TILELANG_CACHE_DIR': '/root/.cache/tilelang',
                'NCCL_NET': 'IB', 'NCCL_NVLS_ENABLE': '0', 'NCCL_CUMEM_ENABLE': '0',
                'NCCL_IB_MERGE_NICS': '0', 'NCCL_CROSS_NIC': '0', 'NCCL_IGNORE_CPU_AFFINITY': '1',
                'TORCH_NCCL_ASYNC_ERROR_HANDLING': '1'})
            for overlay in recipe['glm53']['source_overlays']:
                source = str(Path(node['cache']).parent / 'runtime-overlays' / overlay['sha256'] / overlay['path'])
                target = ('/opt/spark-runtime/' if overlay['path'].endswith('.jinja') else '/usr/local/lib/python3.12/dist-packages/') + overlay['path']
                service['volumes'].append({'type': 'bind', 'source': source, 'target': target, 'read_only': True})
        if "deepseek_v4" in recipe:
            # Fixed, reviewed kernel switches; no arbitrary environment overrides
            # can replace admission, offline loading or the direct fabric settings.
            service["environment"].update({
                "CUTE_DSL_ARCH": "sm_121a", "VLLM_USE_AOT_COMPILE": "1",
                "VLLM_USE_BREAKABLE_CUDAGRAPH": "0", "VLLM_USE_MEGA_AOT_ARTIFACT": "1",
                "VLLM_MEMORY_PROFILE_INCLUDE_ATTN": "1", "VLLM_USE_B12X_WO_PROJECTION": "1",
                "VLLM_USE_B12X_MHC": "1", "VLLM_USE_B12X_FP8_GEMM": "1",
                "VLLM_USE_B12X_MOE": "1", "VLLM_USE_B12X_SPARSE_INDEXER": "1",
                "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_MOE_SKIP_PADDING": "0",
                "B12X_MLA_SM120_UNIFIED": "1", "B12X_MOE_FORCE_A8": "1"})
            if "moe_force_a16" in recipe["deepseek_v4"]:
                a16 = recipe["deepseek_v4"]["moe_force_a16"]
                a16_env = ("B12X_MOE_FORCE_A16" if recipe["deepseek_v4"]["backend"] == "flashinfer_b12x"
                           else "VLLM_B12X_MOE_FP4_FORCE_A16")
                service["environment"][a16_env] = "1" if a16 else "0"
                if a16:
                    service["environment"].pop("B12X_MOE_FORCE_A8")
            if "disable_shared_experts_stream" in recipe["deepseek_v4"]:
                service["environment"]["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = (
                    "1" if recipe["deepseek_v4"]["disable_shared_experts_stream"] else "0")
            if "cuda_launch_blocking" in recipe["deepseek_v4"]:
                service["environment"]["CUDA_LAUNCH_BLOCKING"] = (
                    "1" if recipe["deepseek_v4"]["cuda_launch_blocking"] else "0")
            for overlay in recipe["deepseek_v4"].get("source_overlays", []):
                source = str(Path(node['cache']).parent / 'runtime-overlays' / overlay['sha256'] / overlay['path'])
                target = '/usr/local/lib/python3.12/dist-packages/' + overlay['path']
                service['volumes'].append({'type': 'bind', 'source': source, 'target': target, 'read_only': True})
        if "disable_pynccl" in recipe:
            service["environment"]["VLLM_DISABLE_PYNCCL"] = (
                "1" if recipe["disable_pynccl"] else "0")
        if "nccl_library" in recipe:
            library = recipe['nccl_library']
            source = str(Path(node['cache']).parent / 'runtime-libraries/nccl' / library['sha256'] / 'libnccl.so.2')
            target = '/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2'
            service['volumes'].append({'type': 'bind', 'source': source, 'target': target, 'read_only': True})
            service['environment']['VLLM_NCCL_SO_PATH'] = target
        if recipe.get("runtime_cache"):
            service["volumes"].append({"type": "volume", "source": "runtime-cache", "target": "/root/.cache"})
            service["environment"].update({"VLLM_CACHE_ROOT": "/root/.cache/vllm",
                "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/torchinductor", "TRITON_CACHE_DIR": "/root/.cache/triton",
                "CUDA_CACHE_PATH": "/root/.cache/nvidia"})
        if deployment["mode"] != "single":
            # Pinned vLLM 0.25.1 supports native multi-node MP. Each container is
            # supervised by Docker; coordinator rank is a deployment choice.
            coordinator = deployment["coordinator"]
            master_ip = inv["nodes"][coordinator]["fabric"][0]["ip"]
            ordered = [coordinator] + [n for n in deployment["nodes"] if n != coordinator]
            service["entrypoint"] = ["vllm"]
            service["command"] = ["serve", model_path] + cmd[4:] + [
                "--distributed-executor-backend", "mp",
                "--tensor-parallel-size", str(deployment["tensor_parallel"]),
                "--pipeline-parallel-size", str(deployment["pipeline_parallel"]),
                "--nnodes", str(len(ordered)), "--node-rank", str(ordered.index(node_id)),
                "--master-addr", master_ip, "--master-port", str(deployment["master_port"])]
            if node_id != coordinator:
                service["command"].append("--headless")
            service["environment"].update({
                "VLLM_HOST_IP": ip, "NCCL_SOCKET_IFNAME": "=" + node["fabric"][0]["interface"],
                "GLOO_SOCKET_IFNAME": node["fabric"][0]["interface"],
                "NCCL_IB_HCA": "=" + ",".join(r["rdma"] + ":1" for r in node["fabric"]),
                "NCCL_IB_GID_INDEX": "3", "NCCL_IB_DISABLE": "0",
                "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,NET"})
            if "nccl_launch_order_implicit" in recipe:
                service["environment"]["NCCL_LAUNCH_ORDER_IMPLICIT"] = (
                    "1" if recipe["nccl_launch_order_implicit"] else "0")
            service["devices"] = ["/dev/infiniband:/dev/infiniband"]
            service["cap_add"] = ["IPC_LOCK"]
            service["ulimits"] = {"memlock": {"soft": -1, "hard": -1}}
            service["healthcheck"]["test"][-1] = (
                f"import urllib.request; urllib.request.urlopen('http://{master_ip}:{deployment['port']}/health', timeout=2)")
        result["compose"][node_id] = {"name": "spark-" + owner, "services": {"worker": service}}
        if recipe.get("runtime_cache"):
            result["compose"][node_id]["volumes"] = {"runtime-cache": {
                "name": runtime_cache_name(recipe, deployment, node_id, node["architecture"]), "external": True}}
    coordinator = inv["nodes"][deployment["coordinator"]]
    result["endpoint"] = {"alias": recipe["alias"],
                          "base_url": f"http://{coordinator['fabric'][0]['ip']}:{deployment['port']}/v1",
                          "context_tokens": recipe["context_tokens"],
                          "max_output_tokens": recipe["max_output_tokens"],
                          "capabilities": recipe["capabilities"], "ready": False}
    return result


def validate_saved_plan(p):
    """Validate recovery identity without re-rendering an older deployment.

    Saved plans are recovery handles, not signatures. Remote operations still
    verify the on-host reservation, container IDs and ownership labels.
    """
    fields(p, ("version", "owner", "digest", "recipe", "deployment", "nodes", "compose", "endpoint"),
           ("renderer",))
    require(p["version"] == 1, "unsupported saved plan version")
    validate_inventory({"version": 1, "nodes": p["nodes"]})
    validate_recipe(p["recipe"])
    identity = {k: p[k] for k in ("recipe", "deployment", "nodes")}
    if "renderer" in p:
        integer(p["renderer"], 1, 2147483647)
        identity["renderer"] = p["renderer"]
    digest = hashlib.sha256(canonical(identity).encode()).hexdigest()
    require(p["digest"] == digest and p["owner"] == p["deployment"]["name"] + "-" + digest[:12],
            "saved plan identity does not match its inputs")
    require(set(p["compose"]) == set(p["nodes"]) == set(p["deployment"]["nodes"]),
            "saved plan node membership mismatch")
    require(p["deployment"]["coordinator"] in p["nodes"], "invalid saved coordinator")
    if p["recipe"]["kind"] == "tensorfold":
        expected = plan({"nodes": p["nodes"]}, p["recipe"], p["deployment"])
        require(p == expected, "TensorFold saved plan differs from the pinned rank and sidecar definitions")
        return
    for compose in p["compose"].values():
        require(compose["name"] == "spark-" + p["owner"] and set(compose["services"]) == {"worker"},
                "saved Compose ownership mismatch")
        worker = compose["services"]["worker"]
        require(worker["container_name"] == "spark-" + p["owner"] and
                worker["labels"] == {"io.spark.owner": p["owner"], "io.spark.digest": digest} and
                worker["image"] == p["recipe"]["image"], "saved worker ownership mismatch")
