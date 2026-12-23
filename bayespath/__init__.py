import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"      # a forked engine deadlocks on the encoder's CPU threads
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"           # compiled at startup, which requires the CUDA toolkit
os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
