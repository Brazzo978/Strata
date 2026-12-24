"""Reference for the fused causal spine in Tencent Qwen4 DSpine2-b8."""

from argparse import ArgumentParser

import numpy as np


POSITIONS = 7
HEADS = 8
HEAD_DIM = 64
WIDTH = HEADS * HEAD_DIM


def round_bf16(values):
    """Round finite FP32 inputs to BF16, returned as exact FP32 values."""
    values = np.asarray(values, dtype=np.float32)
    bits = values.view(np.uint32)
    nearest_even = bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return (nearest_even & np.uint32(0xFFFF0000)).view(np.float32)


def sigmoid(x):
    return np.float32(0.5) * (np.tanh(np.float32(0.5) * x) + np.float32(1))


def spine_step(hn, en, alibi, gate_bias, rec_bias, prev=None, *, steer=True):
    """Produce FP32 u_next, BF16 u_mod and optional BF16 [e_lat, u_next]."""
    batch = hn.shape[0]
    q, gate_q, context = np.split(round_bf16(hn), 3, axis=-1)
    k, v, adj, gate_e = np.split(round_bf16(en[..., : 4 * WIDTH]), 4, axis=-1)
    q = q.reshape(batch, POSITIONS, HEADS, HEAD_DIM)
    k = k.reshape(batch, POSITIONS, HEADS, HEAD_DIM)
    v = v.reshape(batch, POSITIONS, HEADS, HEAD_DIM)
    attended = np.empty_like(v)

    for i in range(POSITIONS):
        max_score = np.full((batch, HEADS), -1.0e30, dtype=np.float32)
        total_weight = np.zeros_like(max_score)
        weighted_value = np.zeros((batch, HEADS, HEAD_DIM), dtype=np.float32)
        for j in range(i + 1):
            score = (q[:, i] * k[:, j]).sum(axis=-1) * np.float32(0.125)
            score += alibi[:, i, j]
            next_max = np.maximum(max_score, score)
            previous_scale = np.exp(max_score - next_max)
            current_weight = np.exp(score - next_max)
            weighted_value *= previous_scale[..., None]
            weighted_value += current_weight[..., None] * v[:, j]
            total_weight = total_weight * previous_scale + current_weight
            max_score = next_max

        attended[:, i] = weighted_value / total_weight[..., None]

    message = sigmoid(gate_q + gate_e + gate_bias)
    message *= attended.reshape(batch, POSITIONS, WIDTH) + adj
    u_next = message if prev is None else sigmoid(rec_bias) * prev + message
    u_mod = round_bf16(u_next * (np.float32(2) * sigmoid(np.float32(2) * context)))
    steer_in = None
    if steer:
        e_latent = round_bf16(en[..., 4 * WIDTH : 5 * WIDTH])
        if e_latent.shape[-1] != WIDTH:
            raise ValueError("steer=True requires the projected embedding latent")
        steer_in = np.concatenate((e_latent, round_bf16(u_next)), axis=-1)
    return u_next, u_mod, steer_in


def fixture_inputs():
    """Deterministic projected inputs. The first dimension is two distinct requests."""
    rng = np.random.default_rng(20261224)
    hn = round_bf16(rng.standard_normal((2, POSITIONS, 3 * WIDTH)) * 0.45)
    en = round_bf16(rng.standard_normal((2, POSITIONS, 5 * WIDTH)) * 0.35)
    offsets = np.maximum(np.arange(POSITIONS)[:, None] - np.arange(POSITIONS), 0)
    slopes = np.asarray([-0.25 * 2.0 ** (i / (HEADS - 1)) for i in range(HEADS)], dtype=np.float32)
    alibi = slopes[:, None, None] * offsets.astype(np.float32)
    gate_bias = rng.standard_normal(WIDTH, dtype=np.float32) * np.float32(0.15)
    rec_bias = rng.standard_normal(WIDTH, dtype=np.float32) * np.float32(0.25)
    prev = rng.standard_normal((2, POSITIONS, WIDTH), dtype=np.float32) * np.float32(0.20)
    return dict(hn=hn, en=en, alibi=alibi, gate_bias=gate_bias, rec_bias=rec_bias, prev=prev)


def dense_oracle(hn, en, alibi, gate_bias, rec_bias, prev=None):
    """Independent masked-softmax construction in FP64 for portable golden values."""
    batch = hn.shape[0]
    q, gate_q, context = np.split(hn.astype(np.float64), 3, axis=-1)
    k, v, adj, gate_e, latent = np.split(en.astype(np.float64), 5, axis=-1)
    q = q.reshape(batch, POSITIONS, HEADS, HEAD_DIM)
    k = k.reshape(batch, POSITIONS, HEADS, HEAD_DIM)
    v = v.reshape(batch, POSITIONS, HEADS, HEAD_DIM)

    logits = np.einsum("nihd,njhd->nhij", q, k) / np.sqrt(HEAD_DIM) + alibi
    causal_mask = np.tri(POSITIONS, dtype=bool)
    logits = np.where(causal_mask, logits, -np.inf)
    exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)
    attended = np.einsum("nhij,njhd->nihd", probs, v).reshape(batch, POSITIONS, WIDTH)
    u_next = (attended + adj) / (1.0 + np.exp(-(gate_q + gate_e + gate_bias)))
    if prev is not None:
        u_next += prev / (1.0 + np.exp(-rec_bias))
    u_mod = u_next * (1.0 + np.tanh(context))
    steer = np.concatenate((latent, round_bf16(u_next)), axis=-1)
    return u_next.astype(np.float32), round_bf16(u_mod), steer.astype(np.float32)


def bf16_bits(values):
    return (round_bf16(values).view(np.uint32) >> 16).astype("<u2")


def export_fixture(path, *, recurrent):
    inputs = fixture_inputs()
    if not recurrent:
        inputs["prev"] = None
    u_next, u_mod, steer = dense_oracle(**inputs)
    batch, _, stride = inputs["en"].shape
    with open(path, "wb") as file:
        np.asarray([batch, stride, recurrent, 1], dtype="<u4").tofile(file)
        bf16_bits(inputs["hn"]).tofile(file)
        bf16_bits(inputs["en"]).tofile(file)
        if recurrent:
            inputs["prev"].astype("<f4").tofile(file)
        for field in ("alibi", "gate_bias", "rec_bias"):
            inputs[field].astype("<f4").tofile(file)
        u_next.astype("<f4").tofile(file)
        bf16_bits(u_mod).tofile(file)
        bf16_bits(steer).tofile(file)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, help="Destination little-endian binary")
    parser.add_argument("--cold", action="store_true", help="Export without previous recurrent state")
    args = parser.parse_args()
    export_fixture(args.export, recurrent=not args.cold)
