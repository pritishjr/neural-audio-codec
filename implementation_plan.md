# Causal padding & streaming layer design (P2 / P6)

> **Status:** All design decisions below are locked in [`docs/decisions.md`](docs/decisions.md) (**D1**, **D4–D7**) and reflected in [`PLAN.md`](PLAN.md). File paths reflect the post-P0 `src/rvq_codec/` layout.

## TL;DR

1. **Strided convs pad too much (D4).** Change the left pad from `(k-1)·d` to `(k-1)·d + 1 − s`. Currently each latent frame sees only the **first** sample of its own 320-sample block, forcing the decoder to guess 319 samples of future audio.
2. **Define causality per frame, with one hop of delay (D5)**, not per sample. This matches [`PLAN.md`](PLAN.md) §2.2 ("`20 ms` / 1 algorithmic-delay frame").
3. **Fix the receptive-field formula (D6)** in [`PLAN.md`](PLAN.md) §2.4. Accounting for cumulative stride gives **2,662 samples** (`166 ms` at `16 kHz`) instead of `146`.
4. **Use one layer implementation with explicit state (D7)** for both offline and streaming use: `forward(x)` is `step(x, zero_state)`. Do not build separate `streaming/` layer classes, and do not hide mutable buffers inside modules. Equivalence then holds by construction, and the layers export to ONNX cleanly for P7.

---

## 1. What was measured (prototype baseline, default config)

Measured with gradient probes on the pre-P2 `P = (k - 1)·d` padding:

| Probe | Result |
|---|---|
| Latent frame 4 (block `[1280, 1599]`) depends on input | `[0, 1280]`, so **319 samples of its own block are never seen** |
| Output sample 1599 depends on input up to | `1280` (it extrapolates 319 samples) |

The causality test passes, but only because the model is *over*-causal. The decoder must predict up to `20 ms` of future speech from nothing. Under the reconstruction loss, that gives muffled or smeared transients. This is a quality problem, not a correctness problem.

### Root cause: the math

For a conv with stride `s`, effective span `K = (k−1)·d + 1`, and left pad `P`, output `j` reads original samples `[j·s − P, j·s + K − 1 − P]`.

- For a chunk of length `L` (a multiple of `s`), the last output of the chunk must use only samples inside the chunk. That requires `K − 1 − P ≤ s − 1`, so **`P ≥ K − s`**.
- `P = K − s` is the tightest choice: there is no lookahead and no wasted samples. Output count stays `T/s`.
- Currently `P = K − 1`, which wastes `s − 1` samples per strided layer. The waste compounds through `2, 4, 5, 8` to a full hop minus 1.
- Stride-1 layers are unchanged, because `K − s = K − 1` when `s = 1`.

### Prototype verification of the fix

| Check | Result |
|---|---|
| Latent frame 30 (block `[9600, 9919]`) depends on | `[7258, 9919]`: exactly its own block plus past context |
| Shapes `T → T/320 → T` | Pass |
| Change input at `t = 4·hop`: output before `t` is bit-identical (`torch.equal`) | Pass |
| Change input at a non-aligned `t`: output in `[t−hop, t)` changes | Pass (expected: block-causal, one hop of delay) |
| Measured receptive field | **2,662 samples** (`166 ms` at `16 kHz`), equal to the D6 formula |

---

## 2. Locked decisions (recorded in [`docs/decisions.md`](docs/decisions.md))

### D4. Padding rule
`CausalConv.causal_padding = (k−1)·d + 1 − s`. Assert `K ≥ s` and guard `P == 0` (`1×1` convs carry no state).
`CausalConvTranspose` stays as is in `forward`: trim `k − s` from the right, so output block `j` depends only on frames `≤ j`.

### D5. Causality definition (P2 gate)
> The codec is **block-causal with a delay of one hop**. For any `t` that is a multiple of `hop`, changing the input at `≥ t` leaves the output before `t` bit-identical.

Paired with a **no-waste test**: latent frame `j` must depend on input sample `(j+1)·hop − 1` and must not depend on sample `(j+1)·hop`.

### D6. Receptive field formula
$$RF = 1 + \sum_l (k_l - 1)\, d_l \prod_{i<l} s_i$$
Lives in `src/rvq_codec/streaming/receptive_field.py`, verified against the measured gradient/impulse span (`2,662` for the default config).

### D7. Offline vs streaming layers: one implementation, explicit state

| Option | Equivalence | ONNX (P7 needs state shapes in the manifest) | Duplication |
|---|---|---|---|
| **A. Same classes, `step(x, state) → (y, state')`; `forward = step(x, zeros)` (locked)** | By construction | State is explicit tensor input/output | None |
| B. Separate `streaming/` classes, with weights copied from the trained model | Must be tested; drift risk | OK | 2× layer code |
| C. Internal mutable buffers (EnCodec/Moshi style) | OK | Poor: hidden state, needs rewriting at export | Low |

Per-layer state, where all inputs are `(B, C, L)` and `L` is a multiple of the layer's stride:

| Layer | State | Update |
|---|---|---|
| `CausalConv` (any stride or dilation) | last `P = K − s` input samples | `cat(state, x)[..., −P:]` (none when `P == 0`) |
| `CausalConvTranspose` (`k = 2s`) | last `ceil(k/s) − 1 = 1` input **frame** | run convT on `[prev, x]` and slice `[..., s : s + L·s]` |
| ELU, `1×1` skip convs | none | n/a |

Caching the previous *input frame* for the transposed conv avoids the overlap-add double-bias bug.

---

## 3. Target changes (P2 & P6)

### Layers: [`src/rvq_codec/models/conv.py`](src/rvq_codec/models/conv.py)
- `CausalConv`: apply the D4 pad rule (`P = K - s`, `K >= s`, `P == 0` guard). Add `state_shape(batch)`, `init_state(batch)`, and `step(x, state)`. `forward(x)` delegates to `step(x, init_state)[0]`.
- `CausalConvTranspose`: add `step(x, prev_frame)`. `forward` stays as is, and a test asserts it equals `step`.
- `CausalResBlock`: `step(x, states)` chains its stateful convs. The `1×1` convs have no state.

### Encoder, decoder & codec
- [`src/rvq_codec/models/encoder.py`](src/rvq_codec/models/encoder.py), [`src/rvq_codec/models/decoder.py`](src/rvq_codec/models/decoder.py): keep `nn.Sequential` for `forward`. Add `step(x, states: list[Tensor])` threading state in fixed order and `init_states(batch)`.
- [`src/rvq_codec/models/codec.py`](src/rvq_codec/models/codec.py): add `encode_step` and `decode_step`. The RVQ is stateless per frame.

### New modules
- `src/rvq_codec/streaming/receptive_field.py` (P2): the D6 formula computed from config.
- `src/rvq_codec/streaming/streaming_wrapper.py` (P6): buffers input to hop multiples and flattens state lists/shapes for P7's `manifest.json` with zero layer math.

### Tests: [`tests/unit/test_codec.py`](tests/unit/test_codec.py) (plus P2/P6 gate tests)
1. No-waste alignment test at the default `hop=320` (D5).
2. Frame-aligned causality on the default config with `torch.equal`.
3. RF formula equals the measured span (`2,662`).
4. Per-layer `forward == concat(step over random chunk splits)` for strided, dilated, and transposed layers.
5. Codec streaming equivalence (P6 gate): chunk sizes `320, 640, 960`, max abs diff `< 1e-5`.

> [!NOTE]
> For P7: remove `weight_norm` parametrizations (`torch.nn.utils.parametrize.remove_parametrizations`) before ONNX export, then re-verify streaming equivalence.

---

## 4. Resolved questions

1. **D5 (block-causal, one hop of delay):** Accepted and locked in [`docs/decisions.md`](docs/decisions.md#d5-block-causality--no-waste-alignment-gate).
2. **D7 (explicit state):** Accepted and locked in [`docs/decisions.md`](docs/decisions.md#d7-unified-explicit-state-streaming-layers).
3. **D1 (sample rate):** Locked to **`16 kHz` / `20 ms` (`50 Hz`)** in [`docs/decisions.md`](docs/decisions.md#d1-audio--bitrate-specification).

## 5. Verification

- `make lint && make test` (`uv run ruff`, `uv run mypy`, `uv run pytest`).
