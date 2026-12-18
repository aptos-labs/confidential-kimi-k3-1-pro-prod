# vLLM v0.35.0 for Kimi K3.1 Pro under Intel TDX and multi-GPU NVIDIA confidential computing.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:v0.35.0-x86_64@sha256:2bc6605febd23ee04e059289f098f85346c403fb43c674df16279ed1aeb7d9ff
ARG SIDECAR_IMAGE=ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d
FROM ${SIDECAR_IMAGE} AS sidecar
FROM ${VLLM_BASE_IMAGE}

ENV VLLM_CONFIDENTIAL_COMPUTE=1 \
    VLLM_KIMI_K3_LATENT_MOE_TAIL_FUSION=0

# The porter stops the build when a source file is not v0.35.0 or an anchor does not match once.
# patched-sha256.txt holds the hashes of the patched files in the image that was tested on the GPUs.
# The patched vLLM imports kimi_exit_record, so the file goes next to the vllm package.
# /var/lib/kimi-exit is the mount point of the exit record volume: the root filesystem is read-only.
COPY patches/ /tmp/patches/
RUN python3 /tmp/patches/port_patches_035.py && \
    cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')" && \
    cp /tmp/patches/kimi_exit_record.py kimi_exit_record.py && \
    cd vllm && \
    sha256sum -c /tmp/patches/patched-sha256.txt && \
    python3 -I -c 'import kimi_exit_record' && \
    mkdir -p /var/lib/kimi-exit && \
    rm -rf /tmp/patches

# The CVM shim reaches vLLM through Tinfoil's inference sidecar. The sidecar stays process 1.
# It starts the exit recorder, and the recorder starts vLLM.
COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "python3", "-I", "-m", "kimi_exit_record", "vllm", "serve"]
CMD []
