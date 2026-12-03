import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnxruntime as ort

Precision = Literal["fp32", "int8"]


class ONNXCodecRuntime:
    """PyTorch-free single-threaded ONNX Runtime CPU + NumPy RVQ streaming codec."""

    def __init__(
        self,
        artifact_dir: str | Path,
        *,
        precision: Precision = "fp32",
        num_threads: int = 1,
    ) -> None:
        if precision not in ("fp32", "int8"):
            raise ValueError(f"precision must be 'fp32' or 'int8', got {precision!r}")
        if num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads}")

        root = Path(artifact_dir)
        self.manifest: dict[str, Any] = json.loads(
            (root / "manifest.json").read_text(encoding="utf-8")
        )
        self.sample_rate = int(self.manifest["sample_rate"])
        self.hop_size = int(self.manifest["hop"])
        self.num_stages = int(self.manifest["N"])
        self.num_embeddings = int(self.manifest["K"])
        self.latent_dim = int(self.manifest["D"])
        self.bits_per_code = int(self.manifest["bits_per_code"])
        self.precision: Precision = precision

        self.codebooks = np.load(root / "codebooks.npy").astype(np.float32, copy=False)
        expected_cb = (self.num_stages, self.num_embeddings, self.latent_dim)
        if self.codebooks.shape != expected_cb:
            raise ValueError(f"Expected codebooks shape {expected_cb}, got {self.codebooks.shape}")
        self._codebook_sq = np.sum(self.codebooks**2, axis=-1, dtype=np.float32)  # (N, K)

        suffix = "_int8" if precision == "int8" else ""
        enc_path = root / f"encoder_step{suffix}.onnx"
        dec_path = root / f"decoder_step{suffix}.onnx"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._enc_sess = ort.InferenceSession(
            str(enc_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._dec_sess = ort.InferenceSession(
            str(dec_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._enc_input_names = [inp.name for inp in self._enc_sess.get_inputs()]
        self._dec_input_names = [inp.name for inp in self._dec_sess.get_inputs()]

        self.enc_states: list[np.ndarray] = []
        self.dec_states: list[np.ndarray] = []
        self.reset()

    def with_fresh_state(self) -> "ONNXCodecRuntime":
        """Return a thread-isolated stream view sharing read-only ONNX sessions and codebooks."""
        clone = object.__new__(type(self))
        clone.manifest = self.manifest
        clone.sample_rate = self.sample_rate
        clone.hop_size = self.hop_size
        clone.num_stages = self.num_stages
        clone.num_embeddings = self.num_embeddings
        clone.latent_dim = self.latent_dim
        clone.bits_per_code = self.bits_per_code
        clone.precision = self.precision
        clone.codebooks = self.codebooks
        clone._codebook_sq = self._codebook_sq
        clone._enc_sess = self._enc_sess
        clone._dec_sess = self._dec_sess
        clone._enc_input_names = self._enc_input_names
        clone._dec_input_names = self._dec_input_names
        clone.enc_states = []
        clone.dec_states = []
        clone.reset()
        return clone

    def reset(self) -> None:
        """Reset all explicit encoder and decoder streaming state tensors to zeros."""
        self.enc_states = [
            np.zeros(tuple(shape), dtype=np.float32)
            for shape in self.manifest["encoder_state_shapes"]
        ]
        self.dec_states = [
            np.zeros(tuple(shape), dtype=np.float32)
            for shape in self.manifest["decoder_state_shapes"]
        ]

    def encode_frame(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Run one hop-sized audio frame (hop,) or (1, 1, hop) through encoder_step.onnx."""
        arr = np.asarray(audio_chunk, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, 1, -1)
        elif arr.ndim == 2:
            arr = arr.reshape(1, arr.shape[0], arr.shape[1])
        if arr.shape != (1, 1, self.hop_size):
            raise ValueError(f"Expected audio chunk (1, 1, {self.hop_size}), got {arr.shape}")

        feed = {self._enc_input_names[0]: arr}
        for name, state in zip(self._enc_input_names[1:], self.enc_states, strict=True):
            feed[name] = state
        outputs = self._enc_sess.run(None, feed)
        z = np.asarray(outputs[0], dtype=np.float32)
        self.enc_states = [np.asarray(s, dtype=np.float32) for s in outputs[1:]]
        return z

    def quantize(
        self,
        z: np.ndarray,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Quantize encoder latent (1, D, T') via NumPy RVQ -> (z_q (1, D, T'), codes (T', N))."""
        active = self.num_stages if num_active_stages is None else num_active_stages
        if active < 1 or active > self.num_stages:
            raise ValueError(f"num_active_stages must be in [1, {self.num_stages}], got {active}")

        z_arr = np.asarray(z, dtype=np.float32)
        if z_arr.ndim != 3 or z_arr.shape[0] != 1 or z_arr.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent shape (1, {self.latent_dim}, T'), got {z_arr.shape}")

        residual = z_arr[0].T.copy()  # (T', D)
        z_q_acc = np.zeros_like(residual)
        all_codes = np.empty((residual.shape[0], active), dtype=np.int64)

        for stage in range(active):
            cb = self.codebooks[stage]  # (K, D)
            r_sq = np.sum(residual**2, axis=1, keepdims=True, dtype=np.float32)
            dists = r_sq - 2.0 * (residual @ cb.T) + self._codebook_sq[stage][None, :]
            idx = np.argmin(dists, axis=1).astype(np.int64)
            q = cb[idx]
            z_q_acc += q
            residual -= q
            all_codes[:, stage] = idx

        return z_q_acc.T[None, :, :].astype(np.float32, copy=False), all_codes

    def dequantize(self, codes: Sequence[int] | np.ndarray) -> np.ndarray:
        """Dequantize RVQ codes (N_active,) or (T', N_active) -> z_q (1, D, T') float32."""
        arr = np.asarray(codes, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or not 1 <= arr.shape[1] <= self.num_stages:
            raise ValueError(f"Expected codes shape (T', 1..{self.num_stages}), got {arr.shape}")
        active = arr.shape[1]
        z_q = np.zeros((arr.shape[0], self.latent_dim), dtype=np.float32)
        for stage in range(active):
            idx = arr[:, stage]
            if int(idx.min()) < 0 or int(idx.max()) >= self.num_embeddings:
                raise ValueError(f"Code index out of bounds [0, {self.num_embeddings - 1}]")
            z_q += self.codebooks[stage, idx]
        return z_q.T[None, :, :].astype(np.float32, copy=False)

    def decode_frame(self, z_q: np.ndarray) -> np.ndarray:
        """Run one latent frame (D,) or (1, D, 1) through decoder_step.onnx -> (1, 1, hop)."""
        arr = np.asarray(z_q, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, self.latent_dim, 1)
        if arr.shape != (1, self.latent_dim, 1):
            raise ValueError(f"Expected z_q shape (1, {self.latent_dim}, 1), got {arr.shape}")

        feed = {self._dec_input_names[0]: arr}
        for name, state in zip(self._dec_input_names[1:], self.dec_states, strict=True):
            feed[name] = state
        outputs = self._dec_sess.run(None, feed)
        audio = np.asarray(outputs[0], dtype=np.float32)
        self.dec_states = [np.asarray(s, dtype=np.float32) for s in outputs[1:]]
        return audio

    def decode_latent_1d(self, latent: np.ndarray) -> np.ndarray:
        """Adapter (D,) -> (hop,) float32 compatible with LatentRepeatPLC.conceal(decode_fn=...)."""
        return self.decode_frame(latent).reshape(self.hop_size)

    def stream_waveform(
        self,
        waveform: np.ndarray,
        *,
        num_active_stages: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stream a 1D waveform (multiple of hop_size) through ONNX encode -> RVQ -> decode."""
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if wav.size == 0 or wav.size % self.hop_size != 0:
            raise ValueError(
                f"Waveform length must be a positive multiple of {self.hop_size}, got {wav.size}"
            )
        self.reset()
        out_frames: list[np.ndarray] = []
        out_codes: list[np.ndarray] = []
        for start in range(0, wav.size, self.hop_size):
            chunk = wav[start : start + self.hop_size]
            z = self.encode_frame(chunk)
            z_q, codes = self.quantize(z, num_active_stages=num_active_stages)
            audio = self.decode_frame(z_q).reshape(self.hop_size)
            out_frames.append(audio)
            out_codes.append(codes)
        return np.concatenate(out_frames, axis=0), np.concatenate(out_codes, axis=0)

    def benchmark_rtf(self, num_frames: int = 200, warmup: int = 20) -> dict[str, float]:
        """Measure single-threaded CPU encode/RVQ/decode latency and RTF."""
        rng = np.random.default_rng(0)
        frames = [
            rng.standard_normal(self.hop_size).astype(np.float32) * 0.2
            for _ in range(warmup + num_frames)
        ]
        self.reset()
        enc_s = 0.0
        rvq_s = 0.0
        dec_s = 0.0

        for idx, frame in enumerate(frames):
            t0 = time.perf_counter()
            z = self.encode_frame(frame)
            t1 = time.perf_counter()
            z_q, _ = self.quantize(z)
            t2 = time.perf_counter()
            self.decode_frame(z_q)
            t3 = time.perf_counter()
            if idx >= warmup:
                enc_s += t1 - t0
                rvq_s += t2 - t1
                dec_s += t3 - t2

        frame_duration_s = self.hop_size / float(self.sample_rate)
        enc_avg_s = enc_s / num_frames
        rvq_avg_s = rvq_s / num_frames
        dec_avg_s = dec_s / num_frames
        return {
            "frame_ms": frame_duration_s * 1000.0,
            "encode_ms_per_frame": enc_avg_s * 1000.0,
            "encode_rtf": enc_avg_s / frame_duration_s,
            "rvq_ms_per_frame": rvq_avg_s * 1000.0,
            "decode_ms_per_frame": dec_avg_s * 1000.0,
            "decode_rtf": dec_avg_s / frame_duration_s,
            "total_rtf": (enc_avg_s + rvq_avg_s + dec_avg_s) / frame_duration_s,
        }
