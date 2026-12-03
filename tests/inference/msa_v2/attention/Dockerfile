FROM nvidia/cuda:13.4.3-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv ca-certificates git ninja-build \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/msa-venv
ENV PATH=/opt/msa-venv/bin:/usr/local/cuda/bin:${PATH}
ENV CUDA_HOME=/usr/local/cuda PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130 \
    && python -m pip install 'nvidia-cutlass-dsl[cu13]>=4.8.1' \
       apache-tvm-ffi==0.1.13 numpy pytest tqdm packaging
RUN python -m pip install cuda-python==13.0.3 cuda-bindings==13.0.3
WORKDIR /workspace/msa
