# Causal padding & streaming layer design (P2 / P6)

## TL;DR

1. **Strided convs pad too much.** Change the left pad from `(k-1)·d` to `(k-1)·d + 1 − s`. Today each latent frame sees only the **first** sample of its own 320-sample block. That forces the decoder to guess 319 samples of future audio.
2. **Define causality per frame, with one hop of delay**, not per sample. This matches PLAN §3.6 ("the only algorithmic delay is one hop"). Change the P2 gate to match.
3. **Fix the receptive-field formula** in PLAN §3.4. It ignores stride, so it gives 146 samples when the real value is **2662**.
4. **Use one layer implementation with explicit state** for both offline and streaming use: `forward(x)` is `step(x, zero_state)`. Do not build separate `streaming/` layer classes, and do not hide mutable buffers inside modules. Equivalence then holds by construction, and the layers export to ONNX cleanly for P7.

---

## 1. What I measured (current code, default config)

Measured with gradient probes ([rf_probe.py](file:///Users/pritish/.gemini/antigravity/brain/fd1c7009-72fb-4fd6-9de9-004b4ba66a7b/scratch/rf_probe.py)):

| Probe | Result |
|---|---|
| Latent frame 4 (block `[1280, 1599]`) depends on input | `[0, 1280]`, so **319 samples of its own block are never seen** |
| Output sample 1599 depends on input up to | 1280 (it extrapolates 319 samples) |

The causality test passes, but only because the model is *over*-causal. The decoder must predict up to 20 ms of future speech from nothing. Under the reconstruction loss, that gives muffled or smeared transients. This is a quality problem, not a correctness problem.

### Root cause: the math

For a conv with stride `s`, effective span `K = (k−1)·d + 1`, and left pad `P`, output `j` reads original samples `[j·s − P, j·s + K − 1 − P]`.

- For a chunk of length `L` (a multiple of `s`), the last output of the chunk must use only samples inside the chunk. That requires `K − 1 − P ≤ s − 1`, so **`P ≥ K − s`**.
- `P = K − s` is the tightest choice: there is no lookahead and no wasted samples. Output count stays `T/s`.
- Today `P = K − 1`, which wastes `s − 1` samples per strided layer. The waste compounds through `2, 4, 5, 8` to a full hop minus 1.
- Stride-1 layers are unchanged, because `K − s = K − 1` when `s = 1`.

### Prototype of the fix ([fix_probe.py](file:///Users/pritish/.gemini/antigravity/brain/fd1c7009-72fb-4fd6-9de9-004b4ba66a7b/scratch/fix_probe.py))

| Check | Result |
|---|---|
| Latent frame 30 (block `[9600, 9919]`) depends on | `[7258, 9919]`: exactly its own block plus past context |
| Shapes `T → T/320 → T` | ✅ |
| Change input at `t = 4·hop`: output before `t` is bit-identical (`torch.equal`) | ✅ |
| Change input at a non-aligned `t`: output in `[t−hop, t)` changes | ✅ (expected: block-causal, one hop of delay) |
| Measured receptive field | **2662 samples** (166 ms at 16 kHz), equal to the corrected formula below |

---

## 2. Decisions to record in `docs/decisions.md`

### D1. Padding rule
`CausalConv.causal_padding = (k−1)·d + 1 − s`. Assert `K ≥ s`.
`CausalConvTranspose` stays as is: trim `k − s` from the right, so output block `j` depends only on frames `≤ j`.

### D2. Causality definition (changes the PLAN P2 gate)
> The codec is **block-causal with a delay of one hop**. For any `t` that is a multiple of `hop`, changing the input at `≥ t` leaves the output before `t` bit-identical.

Also add a **no-waste test**: latent frame `j` must depend on input sample `(j+1)·hop − 1` and must not depend on sample `(j+1)·hop`.

### D3. Receptive field formula (fixes PLAN §3.4)
$$RF = 1 + \sum_l (k_l - 1)\, d_l \prod_{i<l} s_i$$
It lives in one place (`receptive_field.py`), and a test checks it against the measured gradient or impulse span (2662 for the default config).

### D4. Offline vs streaming layers: one implementation, explicit state

| Option | Equivalence | ONNX (P7 needs state shapes in the manifest) | Duplication |
|---|---|---|---|
| **A. Same classes, `step(x, state) → (y, state')`; `forward = step(x, zeros)` (recommended)** | By construction | State is explicit tensor input/output | None |
| B. Separate `streaming/` classes, with weights copied from the trained model | Must be tested; drift risk | OK | 2× layer code |
| C. Internal mutable buffers (EnCodec/Moshi style) | OK | Poor: hidden state, needs rewriting at export | Low |

Per-layer state, where all inputs are `(B, C, L)` and `L` is a multiple of the layer's stride:

| Layer | State | Update |
|---|---|---|
| `CausalConv` (any stride or dilation) | last `P = K − s` input samples | `cat(state, x)[..., −P:]` |
| `CausalConvTranspose` (`k = 2s`) | last `ceil(k/s) − 1 = 1` input **frame** | run convT on `[prev, x]` and keep the middle `L·s` samples |
| ELU, 1×1 skip convs | none | n/a |

Caching the previous *input frame* for the transposed conv avoids the overlap-add bias bug. In overlap-add, the bias is added twice when a stored output tail is summed into the next chunk. Recomputing from the cached frame avoids that and adds very little compute.

---

## 3. Proposed changes

### Layers: [convblocks.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/convolution/convblocks.py)
- `CausalConv`: apply the new pad rule from D1. Add `state_shape(batch)`, `init_state(batch)`, and `step(x, state)`. `forward(x)` becomes `step(x, init_state)[0]` (the same as zero-padding).
- `CausalConvTranspose`: add `step(x, prev_frame)`. `forward` stays as is, and a test asserts it equals `step`.
- `CausalResBlock`: `step(x, states)` chains its two convs. The 1×1 convs have no state.

### Encoder and decoder
- [encoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/encoder/encoder.py), [decoder.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/decoder/decoder.py): keep `nn.Sequential` for `forward`. Add `step(x, states: list[Tensor])`, which iterates over the layers and threads state through them in a fixed order. Add `init_states(batch)`.
- [model.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/model.py): add `encode_step` and `decode_step`. The RVQ is stateless per frame, so it needs nothing.

### New modules
- `receptive_field.py`: the D3 formula, computed from the config.
- `streaming/streaming_wrapper.py`: buffers input to chunks that are multiples of `hop`, and holds and flattens the state list. The state shapes it exposes are the ones the P7 manifest needs. It contains no layer math.

### Tests: [test_codec.py](file:///Users/pritish/REPOS/Neural-Audio-Codec/tests/test_codec.py)
1. No-waste alignment test at the default `hop=320` (D2).
2. Frame-aligned causality on the default config with `torch.equal`. The existing toy test already uses an aligned `t`, so it keeps passing.
3. RF formula equals the measured span.
4. Per-layer `forward == concat(step over random chunk splits)`, for strided, dilated, and transposed layers.
5. Codec streaming equivalence: chunk sizes `320, 640, 960`, random signals, max abs diff `< 1e-5`. This is the P6 gate and runs permanently in CI.

### Plan docs
- Update [PLAN.md](file:///Users/pritish/REPOS/Neural-Audio-Codec/PLAN.md) §3.4 (padding and RF formula), the P2 gate (D2), and P6 (state table). Log D1–D4 in `docs/decisions.md`.

> [!IMPORTANT]
> D1 changes the architecture, so any existing checkpoints stop loading. No real training has happened yet (P3 is incomplete), so now is the cheapest time to make this change.

> [!NOTE]
> For P7: remove the `weight_norm` parametrizations (`torch.nn.utils.parametrize.remove_parametrizations`) before ONNX export. The streaming equivalence test should run again after removal.

---

## 4. Open questions

1. **Do you accept D2 (block-causal, one hop of delay)?** Strict per-sample causality with a 320-sample hop forces the decoder to extrapolate, which hurts quality. I recommend D2. It costs no latency beyond the 20 ms frame accumulation that §3.6 already budgets.
2. **Do you accept option A (explicit state)** rather than internal buffers?
3. **Sample rate:** the code comments say 24 kHz / 13.33 ms, but PLAN.md says 16 kHz / 20 ms. The hop of 320 is the same either way, so this doesn't block the work. Which one should the comments and docs use?

## 5. Verification

- `PYTHONPATH=. .venv/bin/python -m unittest discover tests`: all new and existing tests pass.
- Re-run the two scratch probes as regression checks before deleting them.
