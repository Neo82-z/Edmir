"""Read the driver's cumulative per-link payload via NVML without resetting it."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def read_nvml():
    # NVIDIA nvidia-ml-py; vLLM also ships the binding in its locked image.
    try:
        import pynvml as nv
    except ImportError:
        from vllm.third_party import pynvml as nv

    nv.nvmlInit()
    try:
        fields = {"tx": nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX,
                  "rx": nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX}
        types = {nv.NVML_VALUE_TYPE_UNSIGNED_INT: "uiVal", nv.NVML_VALUE_TYPE_UNSIGNED_LONG: "ulVal",
                 nv.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: "ullVal"}
        count = nv.nvmlDeviceGetCount()
        if count != 8:
            raise ValueError(f"expected eight visible GPUs, got {count}")
        gpus = {}
        for index in range(count):
            handle = nv.nvmlDeviceGetHandleByIndex(index)
            uuid = nv.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            # An A100 SXM4 GPU has twelve links; hardware qualification requires
            # the complete fabric. Reject inactive or unreadable endpoints.
            links = {}
            requested = [(field, link) for link in range(12) for field in fields.values()]
            for (field, link), v in zip(requested, nv.nvmlDeviceGetFieldValues(handle, requested), strict=True):
                if (v.fieldId, v.scopeId) != (field, link) or v.nvmlReturn != nv.NVML_SUCCESS:
                    raise ValueError(f"GPU[{index}] {uuid} link {link} field {field}: "
                                     f"NVML status {v.nvmlReturn}, returned {v.fieldId}:{v.scopeId}")
                if v.valueType not in types:
                    raise ValueError(f"NVML integer counter expected, got type {v.valueType}")
                direction = "tx" if field == fields["tx"] else "rx"
                cell = links.setdefault(str(link), {})
                cell[direction + "_kib"] = int(getattr(v.value, types[v.valueType]))
                cell[direction + "_sample_us"] = v.timestamp
            gpus[uuid] = links
        return dict(monotonic_ns=time.monotonic_ns(), gpus=gpus, backend="nvml-scoped-field", timestamp_source="nvml")
    finally:
        nv.nvmlShutdown()


def parse_cli(raw, host_us):
    gpus = {}
    uuid = None
    for line in raw.splitlines():
        header = re.fullmatch(r"GPU [0-9]+: .* \(UUID: (GPU-[A-Fa-f0-9-]+)\)", line.strip())
        if header:
            uuid = header[1]
            if uuid in gpus:
                raise ValueError("duplicate GPU in NVLink CLI output")
            gpus[uuid] = {}
            continue
        record = re.fullmatch(r"Link (\d+): Data (Tx|Rx): ([0-9]+) KiB", line.strip())
        if record and uuid:
            link, direction, value = record.groups()
            key = direction.lower() + "_kib"
            cell = gpus[uuid].setdefault(link, {})
            if key in cell:
                raise ValueError("duplicate link field")
            cell[key] = int(value)
            cell[direction.lower() + "_sample_us"] = host_us
    if (len(gpus) != 8 or any(set(links) != {str(i) for i in range(12)}
                              or any("tx_kib" not in v or "rx_kib" not in v for v in links.values())
                              for links in gpus.values())):
        raise ValueError("expected all eight GPUs with twelve bidirectional counters each")
    return dict(backend="nvidia-smi nvlink --getthroughput d", monotonic_ns=time.monotonic_ns(),
                timestamp_source="host CLI sample end", gpus=gpus, raw=raw)


def read_counters():
    try:
        return read_nvml()
    except Exception as primary:
        cmd = subprocess.run(["nvidia-smi", "nvlink", "--getthroughput", "d"],
                             capture_output=True, text=True, timeout=15)
        if cmd.returncode:
            raise RuntimeError(f"NVML error {primary!r}; nvidia-smi exit {cmd.returncode}: {cmd.stderr}") from primary
        try:
            result = parse_cli(cmd.stdout, time.time_ns() // 1000)
        except ValueError as exc:
            raise ValueError(f"NVML error {primary!r}; CLI parse error {exc!r}: {cmd.stdout}") from exc
        result["nvml_error"] = repr(primary)
        return result


def delta(before, after, iterations):
    if before.get("backend") != after.get("backend"):
        raise ValueError("counter backend changed during the observation")
    if iterations <= 0 or set(before["gpus"]) != set(after["gpus"]) or len(after["gpus"]) != 8:
        raise ValueError("incomplete GPU inventory or iteration count")
    endpoints = {}
    for uuid, old in before["gpus"].items():
        new = after["gpus"][uuid]
        if set(old) != {str(i) for i in range(12)} or set(old) != set(new):
            raise ValueError(f"{uuid}: incomplete per-link observations")
        links = {}
        for link in old:
            values = {}
            for d in ("tx", "rx"):
                difference = new[link][d + "_kib"] - old[link][d + "_kib"]
                if difference < 0 or new[link][d + "_sample_us"] < old[link][d + "_sample_us"]:
                    raise ValueError(f"{uuid}/{link}/{d}: counter or sample clock decreased")
                values[d + "_bytes"] = difference * 1024
            links[link] = values
        total = {d + "_bytes_per_iteration": sum(link[d + "_bytes"] for link in links.values()) / iterations
                 for d in ("tx", "rx")}
        endpoints[uuid] = dict(links=links, **total)
    return endpoints


def smoke(out):
    command = ["nvidia-smi", "nvlink", "--getthroughput", "d"]
    try:
        cli = subprocess.run(command, capture_output=True, text=True, timeout=15)
        raw = dict(argv=command, exit=cli.returncode, stdout=cli.stdout, stderr=cli.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raw = dict(argv=command, error=repr(exc))
    receipt = dict(schema="edmir.nvlink-capability.v1", raw_cli=raw)
    try:
        receipt.update(status="readable", baseline=read_counters())
    except Exception as exc:
        receipt.update(status="unavailable", error=repr(exc))
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["status"], receipt.get("error", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    smoke(parser.parse_args().out)
