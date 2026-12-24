# WY7 Volta validation and A/B

Build the experimental Strata executable for sm_70 and compile the auxiliary
WY7 shared library as described in the parent README. The Python environment
for the drafter needs PyTorch with sm_70, NumPy and safetensors. Point
STRATA_DSPINE2_ARTIFACTS to the directory containing:

- libstrata-dspine2-wy7.so
- checkpoint/model.safetensors from tencent/Qwen4-35B-A3B-DSpine2-b8
- target-vocab-bf16.safetensors, exported from the same target GGUF used in the test

The directory defaults to the parent of the Strata checkout. Use a free SM70
GPU for the isolated tests:

    python tools/dspine2/bench/check_wy7_device.py
    python tools/dspine2/bench/check_wy7_worker_ipc.py

The first command verifies peer-process device pointers, compares WY7 to a
Torch triangular solve, checks that the recurrent input is unchanged, and
times kernel launches. The second runs the checkpoint on two synthetic states
and checks that the worker writes valid IDs to the shared GPU allocation.

For the A/B, use four free V100s with bidirectional peer access. Set
STRATA_DSPINE2_PROFILE to a profile JSON with cwd, env and args. Its env
defines CUDA_VISIBLE_DEVICES as the four V100 UUIDs in layer-stage order and
STRATA_NO_ARENA_THP. Its args specify the target GGUF, dense GGUF, Q4S pack,
PLE table, expert profile and cache settings, layer split, and MTP 1207 settings.
The tested split was 11,21,31 with logical devices 0,1,2,3. Set
STRATA_DSPINE2_BINARY to the built executable and STRATA_DSPINE2_PYTHON to the
drafter interpreter when it differs from the benchmark interpreter.

    python tools/dspine2/bench/run_wy7_ab.py output-dir --preflight
    python tools/dspine2/bench/run_wy7_ab.py output-dir

The runner uses serial greedy generation, private FP16 KV, a 2048-token
context budget, and three prompts of 26, 28 and 27 tokens. It excludes a
24-token smoke request from the totals and measures 96 output tokens per
prompt for each arm. The recorded result uses commit f1d78bf. The reference
greedy IDs and the measured A/B are included.

| Arm | Decode tok/s | Accepted / offered | Mean tokens per verification |
| --- | ---: | ---: | ---: |
| DSpine2 WY7 and CUDA IPC | 20.40 | 186 / 634 | 2.82 |
| MTP 1207 | 155.21 | 161 / 223 | 2.27 |

Both arms produced the same 288 token IDs as the greedy no-draft run used as
the reference. The WY7 library launch took 0.0295 ms in an isolated SM70
test. The full WY7 draft worker had a 128.14 ms median on the four-V100 run.
