# Confidential Kimi K3.1 Pro production runtime

This repository is the public, signed Tinfoil release provenance for the
production Kimi K3.1 Pro confidential-inference CVM. The CVM runs on an
8x NVIDIA B300 host with Intel TDX and NVIDIA GPU confidential computing
(multi-GPU protected PCIe mode, encrypted NVLink).

## What is attested

`tinfoil-config.yml` is the exact measured runtime exported from the production
CVM specification. It pins the Kimi K3.1 Pro model reference and MPK, the DSpark
draft model and its MPK, the vLLM image digest, resource allocation, the
container environment, and the complete vLLM command line.

From v0.0.3 the vLLM image is built in this repository and pinned by digest. It
is `vllm/vllm-openai:v0.35.0` (pinned by digest) with the patches in `patches/`
and Tinfoil's inference sidecar. The patches are the two patches of Tinfoil's
[`confidential-kimi-k3-1-pro`](https://github.com/tinfoilsh/confidential-kimi-k3-1-pro)
image ported to v0.35.0, the NVLS multicast fallback of vLLM PR 65664, and one
fix: the device-to-host copy thread selects the worker's GPU, so a
tensor-parallel rank no longer opens a CUDA context on GPU 0. The
`VLLM_DISABLE_UVA` part of Tinfoil's first patch is not applied: v0.35.0 turns
UVA off under confidential computing by itself. Releases v0.0.1 and v0.0.2 used
Tinfoil's v0.0.3 image.

The environment and flags follow Tinfoil's release, with these differences:

- vLLM returns `X-Request-Id`, and the model is also served as
  `moonshotai/Kimi-K3.1-Pro`.
- vLLM does not take `mm_processor_kwargs` from requests (no
  `--trust-request-mm-kwargs`, from v0.0.2).
- From v0.0.3: `VLLM_CONFIDENTIAL_COMPUTE=1` replaces `VLLM_DISABLE_UVA=1` and
  `VLLM_USE_V2_MODEL_RUNNER=1` (v0.35.0 has only the V2 runner, and it turns UVA
  off under confidential computing). The draft model is
  `Inferact/Kimi-K3.1-Pro-DSpark`, with vLLM's default attention backend and KV
  cache type for it. The prefix match unit is 1280 tokens (the block size of the
  draft model's cache groups), the prefill schedule interval is 4, the
  extensible KV cache is off, and `--mamba-cache-mode` is gone.

The release workflow uses Tinfoil's pinned measurement action to publish a
Sigstore-signed deployment record and expected TDX measurements. A verifier
compares those expected measurements with a fresh quote from the live CVM and
verifies the attested TLS/HPKE key binding.

## The vLLM image

The `Image` workflow builds `Dockerfile` when a push to a branch other than
`main` changes an image input. It pushes
`ghcr.io/aptos-labs/confidential-kimi-k3-1-pro-prod` with the tags
`sha-<commit>` and `run-<run id>-<attempt>`, and attests the build provenance.
Each build has its own digest, also for the same commit. A release pins the
digest of the build that was tested on the production hardware, so a release
does not rebuild the image.

`patches/port_patches_035.py` checks the hash of every source file before it
changes one, and it stops when an anchor does not match exactly once.
`patches/patched-sha256.txt` holds the hashes of the patched files. The build
fails when the result differs. The build runs no test of the patched code: the
runs on the production hardware are its only behavior test. The porter's
`uva-env` group is opt-in, and the build does not apply it.

The porter's `exit-record` group and `patches/kimi_exit_record.py` add the exit
record (see below). `tests/` holds the unit tests of `kimi_exit_record.py`. The
tests are not image inputs. Run them with:

```bash
python3 -m unittest discover -s tests -v
```

The `Pinned image` workflow checks every pull request. The pinned image must
have build provenance from the `Image` workflow, anyone must be able to pull
it, and the image inputs of the commit it was built from must equal the image
inputs of the pull request.

`Tinfoil Release` starts the `Image tag` workflow, which tags the pinned image
with the release version. Do not delete old or untagged image versions from the
registry: a production guest pulls its image by digest at every boot.

The v0.0.3 image (`sha256:ce01b45b…`) is from a pull request run, so its build
provenance names the temporary merge commit of that run:
`f40897425813510e0750d2068bfe023434057f71` (`refs/pull/2/merge`), which is
commit `9b0d9835b41be37ff5fed1c3a33561680187a889` merged into
`49f1ab60dbebfcc04fa134084aba95b518f6632e`. The image was built from
`9b0d9835…`, and its `org.opencontainers.image.revision` label names that
commit. Later builds run on a push, and their provenance names the commit that
was built.

The `Model pack id` workflow computes the `mpk` value of each listed model that
fits on a hosted runner (the draft model) with Tinfoil's `modelwrap`. It fails
when the result differs from `tinfoil-config.yml`. It runs for every pull
request, and it packs only when the pull request changes `tinfoil-config.yml`
or the workflow.

The `required checks` ruleset makes `Pinned image` and `Model pack id` required
on `main`: a pull request cannot merge before both pass, and `main` refuses a
push of a commit that did not pass both. The ruleset matches the job names, and
neither workflow has a `paths` filter, because a required check that does not
run blocks the merge.

## The exit record

Docker clears a container's exit code when it restarts the container, and the
guest keeps no container output. The exit record keeps the exit status of one
vLLM run and shows it in `/metrics` of the next run.

- The image starts vLLM through a recorder: Tinfoil's sidecar starts
  `kimi_exit_record`, and the recorder starts vLLM. The recorder relays SIGTERM
  and SIGINT, and it exits with vLLM's status.
- When vLLM ends, the recorder writes one file to the `kimi-exit` volume
  (`/var/lib/kimi-exit`). The volume stays when Docker restarts the container.
  It does not stay when the guest restarts.
- At the next start, the recorder moves the record out of the volume and
  empties the volume. vLLM then exports the record as gauges.
- The patched vLLM adds three values to the record: the exit status of an
  engine process that died, the exit status of the first worker process that
  died, and a flag when the engine reported a fatal error.

| Gauge | Value |
| --- | --- |
| `kimi_last_exit_code` | Exit status of the vLLM API process. 128 + signal number after a signal. |
| `kimi_last_exit_signal` | Signal that ended the vLLM API process. 0 for none. |
| `kimi_last_exit_stop_signal` | Last signal that the recorder relayed before the exit. 0 for none. |
| `kimi_last_exit_time_seconds` | Unix time of the exit. |
| `kimi_last_exit_oom_kills` | Processes of the container that the OOM killer killed during the run. |
| `kimi_last_exit_engine_code`, `kimi_last_exit_engine_signal` | Exit status and signal of the engine process. |
| `kimi_last_exit_engine_dead_message` | 1 when the engine reported a fatal error to the API process. |
| `kimi_last_exit_worker_code`, `kimi_last_exit_worker_signal` | Exit status and signal of the first worker process that died. |

The first four gauges are in every record. Each other gauge is absent when its
value is not known. With no record there are no `kimi_last_exit_*` series. That
is the case after a guest start, and after an exit that the recorder could not
record, for example a SIGKILL of the whole container.

The record holds integers only, one `name value` line for each value. The
recorder and vLLM read it with the same parser: each value has a fixed range,
and one unexpected byte makes the parser refuse the whole file. No log line and
no error text goes into the record or into `/metrics`. The gauges are in
`/metrics` only, which needs authentication. The public status page does not
change.

## Release process

1. Update the production `cvmctl` spec. If an image input changed, first push
   the change to a branch, which builds the image, and test that build. The
   spec pins its digest.
2. Export its exact measured runtime:

   ```bash
   cvmctl export-runtime -f vm-kimi-k31-b300-prod.yml > tinfoil-config.yml
   ```

3. Review and commit the generated `tinfoil-config.yml`.
4. Run the **Tinfoil Release** workflow with a new immutable tag, for example
   `v0.0.1`.
5. Allow the new tag in the attestation collateral service before a guest boots on it.
6. Deploy that exact production specification, setting its metadata repository
   and tag to this repository and release.

Any runtime change, including the model, MPK, image digest, environment or vLLM
arguments, requires a new release before deployment.

## Security boundaries

The shim requires authentication on `/v1/chat/completions`, `/v1/completions`,
`/v1/models`, and `/metrics`. `/health` stays public. It is not proof of
attestation or of successful authenticated inference.

The shim checks keys against the backend-only control-plane namespace
(`control-plane: .../backend/`). That namespace rejects customer keys.
Customers reach this model through the attested router, which authenticates to
this CVM with a scoped backend credential.

This repository intentionally contains no credentials. The certificate
authorization token remains only in the protected host-side CVM specification.

The Tinfoil release attestation establishes that the live CVM matches this
signed runtime configuration. It does not independently establish upstream
model-weight-to-MPK provenance unless that mapping is separately provided and
verified by the model packaging process.
