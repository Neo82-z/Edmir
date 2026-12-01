"""Activate matching native-output capture in the parent and spawned vLLM workers."""
import os

if os.environ.get("EDMIR_FULL_ROUTED_CAPTURE") == "1":
    from edmir.benchmark import vllm0201_capture
    from capture_extension import enable
    enable(vllm0201_capture)
