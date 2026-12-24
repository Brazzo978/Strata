import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

tools = Path(__file__).resolve().parents[1]
repo = tools.parents[1]
root = Path(os.environ.get("STRATA_DSPINE2_ARTIFACTS", repo.parent))
out = Path(sys.argv[1])
profile = json.loads(Path(os.environ["STRATA_DSPINE2_PROFILE"]).read_text())
profile_args = profile["args"]


def option(flag):
    assert profile_args.count(flag) == 1, flag
    return profile_args[profile_args.index(flag) + 1]


target_flags = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--expert-cache",
                "--vram-reserve-mib", "--vram-reserve-later-mib", "--layer-split")
mtp_flags = ("--spec", "--mtp", "--spec-min-p", "--mtp-window", "--mtp-hnorm", "--mtp-q4")
common = [argument for flag in target_flags for argument in (flag, option(flag))]
common += ["--expert-profile", str(out / "expert-profile.bin"), "--split-device", "1,2,3",
           "--ple-io", "mmap", "--prefill", "256", "--max-context", "2048", "--kv", "fp16",
           "--eos-ids", "2147483647", "--prompt-cache", "0", "--conversation-cache-mib", "0", "--suffix-draft", "0", "--pipeline-windows", "0"]
mtp_options = [argument for flag in mtp_flags for argument in (flag, option(flag))]

sys.path[:0] = [str(repo / "terminal"), str(repo / "terminal/tools")]
from strata_tokenizer import Tokenizer
from serve import server

td = Path(option("--pack")) / "tokenizer"
metadata = json.loads((td / "tokenizer.json").read_text())
vocab = json.loads((td / "vocab.json").read_text())
if isinstance(vocab, dict):
    vocab = sorted(vocab, key=vocab.__getitem__)
merges = (td / "merges.txt").read_text().splitlines()
if merges[0].startswith("#version:"):
    merges.pop(0)
tokenizer = Tokenizer(vocab, merges, json.loads((td / "token_type.json").read_text()),
                      metadata["pre"], metadata["special_ids"])
questions = [
    "Write one detailed paragraph explaining why the sky appears blue during clear days.",
    "Write a Python function to merge two sorted lists and add comments explaining each step.",
    "List the planets in order and give one short fact about each of them.",
]
prompts = [tokenizer.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                           parse_special=True) for q in questions]

expected = set(profile["env"]["CUDA_VISIBLE_DEVICES"].split(","))
environment = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
environment.update(CUDA_VISIBLE_DEVICES=profile["env"]["CUDA_VISIBLE_DEVICES"],
                   CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   STRATA_NO_ARENA_THP=profile["env"]["STRATA_NO_ARENA_THP"],
                   STRATA_OOMD_ROOM="0", STRATA_OOMD_PACER="0", STRATA_PREFILL_WARM="0")
if len(sys.argv) > 2 and sys.argv[2] == "--preflight":
    physical = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
                                       text=True)
    v100 = {uuid for uuid, name in (map(str.strip, line.split(",")) for line in physical.splitlines())
            if "V100" in name}
    assert expected <= v100 and len(expected) == 4, (expected, v100)
    assert (root / "target-vocab-bf16.safetensors").stat().st_size > 2_000_000_000
    assert (root / "checkpoint/model.safetensors").stat().st_size > 1_000_000_000
    print("Preflight passed, prompts:", list(map(len, prompts)), "MTP options:", mtp_options)
    raise SystemExit(0)

server.EOS_IDS = set()


def stop(signum, frame):
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


def physical_devices(pid):
    data = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader,nounits"], text=True)
    return {uuid for uuid, owner in (map(str.strip, line.split(",")) for line in data.splitlines())
            if owner == str(pid)}


def draft_worker(address, log):
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    cards = {uuid: int(free) for uuid, free in (map(str.strip, line.split(",")) for line in info.splitlines())
             if uuid in expected}
    board = environment["CUDA_VISIBLE_DEVICES"].split(",")[3]
    assert cards[board] >= 4400, cards
    env = {**environment, "CUDA_VISIBLE_DEVICES": board}
    with log.open("w") as stream:
        process = subprocess.Popen(
            [os.environ.get("STRATA_DSPINE2_PYTHON", sys.executable), str(tools / "serve_draft.py"),
             "serve", str(root / "checkpoint"), str(root / "target-vocab-bf16.safetensors"),
             str(address), "--wy7", str(root / "libstrata-dspine2-wy7.so")], stdout=stream, stderr=subprocess.STDOUT, env=env)
    try:
        until = time.monotonic() + 55
        while "READY cuda" not in log.read_text():
            if process.poll() is not None or time.monotonic() > until:
                raise RuntimeError(log.read_text())
            time.sleep(0.1)
        assert physical_devices(process.pid) == {board}, (board, physical_devices(process.pid))
        print(f"DSpine2 worker active on one of the four physical V100s, {cards[board]} MiB available before start", flush=True)
        return process
    except BaseException:
        end_worker(process)
        raise


def end_worker(process):
    if process is None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def request(engine, prompt, n):
    start = time.perf_counter()
    first = None
    ids = []
    for token in engine.generate(prompt, n, {"temperature": 0.0}, threading.Event()):
        if token is not None:
            if first is None:
                first = time.perf_counter()
            ids.append(token)
    elapsed = time.perf_counter() - start
    assert len(ids) == n and engine.last["generated"] == n, (len(ids), engine.last)
    accepted = engine.last["drafts_accepted"]
    offered = engine.last["drafts_offered"]
    assert 0 <= accepted <= offered, (accepted, offered)
    result = {"ids": ids, "generated": n, "prefill_ms": engine.last["prompt_ms"],
              "decode_ms": engine.last["decode_ms"], "elapsed_ms": elapsed * 1000,
              "ttft_ms": (first - start) * 1000, "accepted": accepted, "offered": offered,
              "reused": engine.last["reused"]}
    print({k: v for k, v in result.items() if k != "ids"}, flush=True)
    return result


def arm(label):
    log = out / (label + ".log")
    worker = None
    engine = None
    options = mtp_options if label == "mtp" else ["--spec", "8"]
    with tempfile.TemporaryDirectory(prefix="strata-dspine2-") as directory:
        address = Path(directory) / "d.sock"
        env = dict(environment)
        if label == "dspine2":
            env["STRATA_DSPINE2_SOCKET"] = str(address)
            env["STRATA_DSPINE2_GPU"] = "1"
        shutil.copyfile(option("--expert-profile"), out / "expert-profile.bin")
        try:
            engine = server.StrataEngine(os.environ.get("STRATA_DSPINE2_BINARY", str(root / "build-sm70/strata")), common + options,
                                         cwd=profile["cwd"], env=env, log=str(log))
            assert physical_devices(engine.proc.pid) == expected, physical_devices(engine.proc.pid)
            print(f"{label}: verified 4 physical V100s", flush=True)
            if label == "dspine2":
                worker = draft_worker(address, out / "drafter.log")
            smoke = request(engine, prompts[0], 24)
            if label == "dspine2":
                assert smoke["accepted"] > 0, smoke
                print("DSpine2 real smoke passed; starting A/B", flush=True)
            bench = [request(engine, prompt, 96) for prompt in prompts]
            return {"smoke": smoke, "bench": bench}
        finally:
            end_worker(worker)
            if engine is not None:
                engine.close()


out.mkdir(parents=True, exist_ok=True)
results = {}
for label in ("dspine2", "mtp"):
    results[label] = arm(label)
    (out / "results.json").write_text(json.dumps(results, indent=2))
plain = json.loads((Path(__file__).resolve().parent / "greedy-short-prompts.json").read_text())
for label, result in results.items():
    data = result["bench"]
    total = sum(row["generated"] for row in data)
    ms = sum(row["decode_ms"] for row in data)
    accepted = sum(row["accepted"] for row in data)
    offered = sum(row["offered"] for row in data)
    same = [sample["ids"] == base["ids"] for sample, base in zip(data, plain, strict=True)]
    print(f"{label}: {total / (ms / 1000):.2f} tok/s, accepted {accepted}/{offered}, greedy exact {same}", flush=True)
