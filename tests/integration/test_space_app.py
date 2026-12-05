import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from runtime.jitter_buffer.plc import create_plc

REPO_ROOT = Path(__file__).resolve().parents[2]


def _extract_module_script(html: str) -> str:
    match = re.search(r'<script type="module">(.*?)</script>', html, re.DOTALL)
    assert match is not None, "Missing <script type='module'> block in index.html"
    return match.group(1)


def test_space_deploy_and_static_index_config() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "deploy_space.yaml").read_text(encoding="utf-8")
    )
    steps_text = "\n".join(str(s.get("run", "")) for s in workflow["jobs"]["deploy-space"]["steps"])
    assert "sdk: static" in steps_text
    assert "app_file: index.html" in steps_text

    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    assert "onnxruntime-web" in html
    assert "pritishjr/stream-vq" in html
    assert "innerHTML" not in html


def test_static_space_js_syntax_and_core_parity() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    html = (REPO_ROOT / "index.html").read_text(encoding="utf-8")
    script = _extract_module_script(html)

    # 1. Verify full browser <script type="module"> parses cleanly with Node.
    syntax = subprocess.run(
        [node, "--input-type=module", "--check"],
        input=script,
        text=True,
        capture_output=True,
    )
    assert syntax.returncode == 0, f"index.html JS syntax error:\n{syntax.stderr}"

    # 2. Extract pure math/transport functions (no DOM/WASM) and verify parity against Python.
    start = script.index("function parseNpyFloat32")
    end = script.index("function initZeroStates")
    pure_js = script[start:end]

    rng = np.random.default_rng(7)
    n_stages, k_codes, dim = 4, 16, 8
    cb = rng.standard_normal((n_stages, k_codes, dim)).astype(np.float32)
    z = rng.standard_normal(dim).astype(np.float32)

    # Compute Python RVQ reference.
    residual = z.copy()
    py_codes: list[int] = []
    py_zq = np.zeros(dim, dtype=np.float32)
    for s in range(n_stages):
        dists = np.sum((cb[s] - residual[None, :]) ** 2, axis=1)
        idx = int(np.argmin(dists))
        py_codes.append(idx)
        py_zq += cb[s, idx]
        residual -= cb[s, idx]

    npy_buf = io.BytesIO()
    np.save(npy_buf, cb)
    npy_bytes = list(npy_buf.getvalue())

    harness = """
const vm = require("vm");
const payload = JSON.parse(require("fs").readFileSync(0, "utf8"));
const ctx = {
  manifest: { N: payload.N, K: payload.K, D: payload.D },
  codebooks: null,
  codebookSq: null,
  Uint8Array, Int32Array, Float32Array, DataView, ArrayBuffer, Math, Array, Number, Infinity, Error,
};
vm.runInNewContext(payload.pureJs + "\\nthis.JitterBuffer = JitterBuffer;", ctx);
const npyArr = new Uint8Array(payload.npyBytes);
ctx.codebooks = ctx.parseNpyFloat32(npyArr.buffer);
ctx.codebookSq = new Float32Array(payload.N * payload.K);
for (let s = 0; s < payload.N; s++) {
  for (let k = 0; k < payload.K; k++) {
    let sum = 0;
    const base = (s * payload.K + k) * payload.D;
    for (let d = 0; d < payload.D; d++) sum += ctx.codebooks[base + d] ** 2;
    ctx.codebookSq[s * payload.K + k] = sum;
  }
}
const codes = Array.from(ctx.quantizeFrame(new Float32Array(payload.z), payload.N));
const zq = Array.from(ctx.dequantizeCodes(codes));
const fades = [1, 2, 3, 4].map((k) => Array.from(ctx.makeFadeEnvelope(320, k, 3)));

// JitterBuffer uint16 wrap-around, duplicate, late, and overflow checks.
const jb = new ctx.JitterBuffer(3, 8);
jb.insert({ seq: 65534 });
jb.insert({ seq: 65535 });
jb.insert({ seq: 0 });
jb.insert({ seq: 0 }); // duplicate
jb.insert({ seq: 1 });
jb.insert({ seq: 10 }); // overflow (delta >= 8)
const popped = [jb.popNext()?.seq, jb.popNext()?.seq, jb.popNext()?.seq, jb.popNext()?.seq];
jb.insert({ seq: 65535 }); // late

const pkts = Array.from({ length: 40 }, (_, i) => ({ seq: i, timestamp: i, codes: [0] }));
const simA = ctx.simulateNetwork(pkts, {
  lossRate: 0.15, burstEnabled: false, jitterMs: 10, reorderProb: 0.1, seed: 42, frameMs: 20,
});
const simB = ctx.simulateNetwork(pkts, {
  lossRate: 0.15, burstEnabled: false, jitterMs: 10, reorderProb: 0.1, seed: 42, frameMs: 20,
});

process.stdout.write(JSON.stringify({
  codes,
  zq,
  fades,
  jb: {
    popped,
    droppedLate: jb.droppedLate,
    droppedDuplicate: jb.droppedDuplicate,
    droppedOverflow: jb.droppedOverflow,
  },
  simDeterministic: JSON.stringify(simA) === JSON.stringify(simB),
  simDropped: pkts.length - simA.length,
}));
"""
    proc = subprocess.run(
        [node, "-e", harness],
        input=json.dumps(
            {
                "pureJs": pure_js,
                "N": n_stages,
                "K": k_codes,
                "D": dim,
                "npyBytes": npy_bytes,
                "z": z.tolist(),
            }
        ),
        text=True,
        capture_output=True,
    )
    assert proc.returncode == 0, f"index.html JS parity harness failed:\n{proc.stderr}"
    out = json.loads(proc.stdout)

    assert out["codes"] == py_codes
    assert np.allclose(out["zq"], py_zq, atol=1e-6)

    plc = create_plc("v1", frame_size=320, max_repeats=3)
    for k, js_fade in enumerate(out["fades"], start=1):
        assert np.allclose(js_fade, plc._fade_envelope(k), atol=1e-6)

    assert out["jb"]["popped"] == [65534, 65535, 0, 1]
    assert out["jb"]["droppedDuplicate"] == 1
    assert out["jb"]["droppedOverflow"] == 1
    assert out["jb"]["droppedLate"] == 1
    assert out["simDeterministic"] is True
    assert out["simDropped"] > 0
