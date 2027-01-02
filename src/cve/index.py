"""CVDX v1 binary index builder, integrity verifier, and reader.

Binary layout (little-endian):
  1. Header (64 B):
       magic (4s = b"CVDX"), version (uint16 = 1),
       bound_type_id (uint8: 0=SPH, 1=GRP, 2=INT, 3=HYB),
       ref_dtype_id (uint8: 0=float32, 1=bfloat16),
       vocab_size (uint32), hidden_dim (uint32),
       num_clusters (uint32), num_groups (uint32),
       eps_margin_mode (uint8 = 1), weight_dtype_id (uint8: 0=float32, 1=bfloat16),
       reserved (uint16 = 0),
       header_crc32 (uint32),
       payload_sha256_prefix (uint64: first 8 bytes of SHA-256 over bytes [64:]),
       directory_offset (uint64), tables_offset (uint64), blocks_offset (uint64).
  2. Cluster directory (num_clusters * 20 B):
       (offset_bytes: uint64, count: uint32, min_token_id: uint32, block_crc32: uint32).
  3. Centroid / radius / interval tables (tightly packed LE arrays, padded to 4 KB).
  4. Packed original weight blocks (each starting at a 4096-byte aligned offset):
       token_ids: uint32[count]
       weights:   raw weight_dtype[count, hidden_dim] (unchanged original bytes)
       padding:   zero bytes to next 4096-byte boundary.
"""

from __future__ import annotations

import hashlib
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .bounds import (
    BoundType,
    RefDType,
    compute_coordinate_intervals,
    compute_grouped_radii,
    compute_spherical_radii,
    compute_grouped_upper_bounds,
    compute_hybrid_upper_bounds,
    compute_interval_upper_bounds,
    compute_spherical_upper_bounds,
    validate_bound_metadata,
)

MAGIC = b"CVDX"
FORMAT_VERSION = 1
HEADER_STRUCT = struct.Struct("<4sHBBIIIIBBHIQQQQ")
HEADER_SIZE = HEADER_STRUCT.size  # 64 bytes exact
DIR_ENTRY_STRUCT = struct.Struct("<QIII")
DIR_ENTRY_SIZE = DIR_ENTRY_STRUCT.size  # 20 bytes exact
BLOCK_ALIGN = 4096
EPS_MARGIN_MODE_HIGHAM = 1

_BOUND_TO_ID: dict[BoundType, int] = {"SPH": 0, "GRP": 1, "INT": 2, "HYB": 3}
_ID_TO_BOUND: dict[int, BoundType] = {v: k for k, v in _BOUND_TO_ID.items()}

_DTYPE_TO_ID: dict[str, int] = {"float32": 0, "bfloat16": 1}
_ID_TO_DTYPE: dict[int, RefDType] = {0: "float32", 1: "bfloat16"}

ClusteringMode = Literal["kmeans", "random"]


def _align_up(offset: int, alignment: int = BLOCK_ALIGN) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def bf16_uint16_to_float32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw BF16 bit patterns stored as uint16 into float32 numpy array."""
    bits_u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    return bits_u32.view(np.float32)


def float32_to_bf16_uint16(arr: np.ndarray) -> np.ndarray:
    """Round float32 numpy array to BF16 (round-to-nearest-even) packed in uint16."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even bias
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # Preserve NaN bit patterns simply by avoiding overflow on inf/nan
    is_nan = (u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32, u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _compute_header_crc32(header_bytes: bytes) -> int:
    """Compute CRC32 over the 64-byte header with header_crc32 field (bytes 28..32) zeroed."""
    zeroed = header_bytes[:28] + b"\x00\x00\x00\x00" + header_bytes[32:64]
    return zlib.crc32(zeroed) & 0xFFFFFFFF


def _compute_payload_sha256_prefix(path: Path, chunk_size: int = 4 * 1024 * 1024) -> int:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(HEADER_SIZE)
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return struct.unpack("<Q", h.digest()[:8])[0]


def _assign_clusters(
    weights_f32: np.ndarray,
    num_clusters: int,
    clustering: ClusteringMode,
    seed: int,
    kmeans_iters: int = 10,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Partition row indices [0, V) into non-empty clusters.

    Returns (cluster_indices, init_centroids_f32).
    """
    v, d = weights_f32.shape
    if num_clusters <= 0 or num_clusters > v:
        raise ValueError(f"num_clusters must be in [1, V={v}], got {num_clusters}")
    rng = np.random.default_rng(seed)

    if num_clusters == 1:
        idx = np.arange(v, dtype=np.uint32)
        centroid = weights_f32.mean(axis=0, dtype=np.float64).astype(np.float32)[None, :]
        return [idx], centroid

    if clustering == "random":
        perm = rng.permutation(v).astype(np.uint32)
        splits = np.array_split(perm, num_clusters)
        cluster_indices = [np.sort(s) for s in splits]
        centroids = np.empty((num_clusters, d), dtype=np.float32)
        for c_id, idx in enumerate(cluster_indices):
            centroids[c_id] = weights_f32[idx].mean(axis=0, dtype=np.float64).astype(np.float32)
        return cluster_indices, centroids

    if clustering == "kmeans":
        from sklearn.cluster import MiniBatchKMeans

        # Use float32 directly to keep memory well under 16 GB RAM on 151936 x 896
        batch_size = min(v, max(1024, num_clusters * 4))
        mbk = MiniBatchKMeans(
            n_clusters=num_clusters,
            init="k-means++",
            max_iter=max(1, kmeans_iters),
            batch_size=batch_size,
            random_state=seed,
            n_init=1,
            reassignment_ratio=0.01,
        )
        labels = mbk.fit_predict(weights_f32)
        centroids_raw = mbk.cluster_centers_.astype(np.float32)

        # Group indices by label and drop any empty clusters if MiniBatchKMeans left any
        # by reassigning from largest cluster or splitting. Here we compact empty clusters
        # deterministically so every cluster is guaranteed non-empty.
        cluster_indices: list[np.ndarray] = []
        centroids_list: list[np.ndarray] = []
        for c_id in range(num_clusters):
            idx = np.flatnonzero(labels == c_id).astype(np.uint32)
            if idx.size > 0:
                cluster_indices.append(idx)
                centroids_list.append(centroids_raw[c_id])
        centroids = np.stack(centroids_list, axis=0).astype(np.float32)
        return cluster_indices, centroids

    raise ValueError(f"Unsupported clustering mode: {clustering!r}")


@dataclass(frozen=True)
class CVDXHeader:
    version: int
    bound_type: BoundType
    ref_dtype: RefDType
    weight_dtype: RefDType
    vocab_size: int
    hidden_dim: int
    num_clusters: int
    num_groups: int
    eps_margin_mode: int
    header_crc32: int
    payload_sha256_prefix: int
    directory_offset: int
    tables_offset: int
    blocks_offset: int


def build_cvdx_index(
    weights_raw: np.ndarray,
    out_path: str | Path,
    bound_type: BoundType = "SPH",
    num_clusters: int = 256,
    num_groups: int = 8,
    weight_dtype: RefDType = "bfloat16",
    ref_dtype: RefDType = "float32",
    clustering: ClusteringMode = "kmeans",
    seed: int = 42,
    kmeans_iters: int = 10,
    precomputed_clusters: Sequence[np.ndarray] | None = None,
    precomputed_centroids: np.ndarray | None = None,
) -> dict[str, int | str]:
    """Build and write a CVDX v1 binary index file with 4 KB-aligned packed blocks.

    Parameters
    ----------
    weights_raw:
        If weight_dtype == "bfloat16", pass uint16 array of shape (V, d) containing
        exact raw BF16 bit patterns (or float32 which will be converted).
        If weight_dtype == "float32", pass float32 array of shape (V, d).
    """
    if bound_type not in _BOUND_TO_ID:
        raise ValueError(f"Unsupported bound_type: {bound_type!r}")
    if weight_dtype not in _DTYPE_TO_ID or ref_dtype not in _DTYPE_TO_ID:
        raise ValueError(f"Unsupported dtype: weight={weight_dtype!r}, ref={ref_dtype!r}")

    if weights_raw.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {weights_raw.shape}")
    vocab_size, hidden_dim = weights_raw.shape

    if weight_dtype == "bfloat16":
        if weights_raw.dtype == np.uint16:
            raw_storage = np.ascontiguousarray(weights_raw, dtype="<u2")
            weights_f32 = bf16_uint16_to_float32(raw_storage)
        else:
            raw_storage = np.ascontiguousarray(float32_to_bf16_uint16(weights_raw), dtype="<u2")
            weights_f32 = bf16_uint16_to_float32(raw_storage)
    else:
        weights_f32 = np.ascontiguousarray(weights_raw, dtype=np.float32)
        raw_storage = np.ascontiguousarray(weights_f32, dtype="<f4")

    if not np.all(np.isfinite(weights_f32)):
        raise ValueError("Weight matrix contains NaN or Inf values")

    effective_num_groups = num_groups if bound_type in ("GRP", "HYB") else 0

    if precomputed_clusters is not None:
        cluster_indices = [np.sort(np.asarray(idx, dtype=np.uint32)) for idx in precomputed_clusters]
        actual_k = len(cluster_indices)
        if precomputed_centroids is not None:
            centroids = np.ascontiguousarray(precomputed_centroids, dtype="<f4")
        else:
            centroids = np.empty((actual_k, hidden_dim), dtype="<f4")
            for c_id, idx in enumerate(cluster_indices):
                centroids[c_id] = weights_f32[idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    else:
        cluster_indices, centroids = _assign_clusters(
            weights_f32,
            num_clusters=num_clusters,
            clustering=clustering,
            seed=seed,
            kmeans_iters=kmeans_iters,
        )
        centroids = np.ascontiguousarray(centroids, dtype="<f4")
        actual_k = len(cluster_indices)

    # Verify partition covers {0, ..., V-1} exactly once
    all_ids = np.concatenate(cluster_indices)
    if all_ids.size != vocab_size or np.unique(all_ids).size != vocab_size:
        raise ValueError("Cluster partition does not cover [0, V) exactly once")

    # Compute certified tables in float64 against stored centroids / weights
    weights_f64 = weights_f32.astype(np.float64)
    table_blobs: list[bytes] = []

    if bound_type in ("SPH", "GRP", "HYB"):
        table_blobs.append(centroids.tobytes())
    if bound_type in ("SPH", "HYB"):
        radii = compute_spherical_radii(weights_f64, cluster_indices, centroids)
        table_blobs.append(np.ascontiguousarray(radii, dtype="<f8").tobytes())
    if bound_type in ("GRP", "HYB"):
        group_radii = compute_grouped_radii(
            weights_f64, cluster_indices, centroids, num_groups=effective_num_groups
        )
        table_blobs.append(np.ascontiguousarray(group_radii, dtype="<f8").tobytes())
    if bound_type in ("INT", "HYB"):
        w_min, w_max = compute_coordinate_intervals(weights_f64, cluster_indices)
        table_blobs.append(np.ascontiguousarray(w_min, dtype="<f4").tobytes())
        table_blobs.append(np.ascontiguousarray(w_max, dtype="<f4").tobytes())

    directory_offset = HEADER_SIZE
    tables_offset = directory_offset + actual_k * DIR_ENTRY_SIZE
    tables_bytes = sum(len(b) for b in table_blobs)
    blocks_offset = _align_up(tables_offset + tables_bytes, BLOCK_ALIGN)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build cluster directory entries and write payload
    dir_entries: list[bytes] = []
    cur_offset = blocks_offset

    with open(out_path, "wb") as f:
        # Placeholder header (64 B) + placeholder directory
        f.write(b"\x00" * HEADER_SIZE)
        f.write(b"\x00" * (actual_k * DIR_ENTRY_SIZE))

        # Write tables
        for blob in table_blobs:
            f.write(blob)

        # Pad to 4 KB boundary for packed original weight blocks
        pad_len = blocks_offset - (tables_offset + tables_bytes)
        if pad_len > 0:
            f.write(b"\x00" * pad_len)

        # Write 4 KB-aligned packed original weight blocks
        for idx in cluster_indices:
            token_ids_bytes = np.ascontiguousarray(idx, dtype="<u4").tobytes()
            rows_bytes = np.ascontiguousarray(raw_storage[idx]).tobytes()
            block_crc = zlib.crc32(token_ids_bytes) & 0xFFFFFFFF
            block_crc = zlib.crc32(rows_bytes, block_crc) & 0xFFFFFFFF

            count = int(idx.size)
            min_tid = int(idx[0])  # sorted above
            dir_entries.append(
                DIR_ENTRY_STRUCT.pack(cur_offset, count, min_tid, block_crc)
            )
            f.write(token_ids_bytes)
            f.write(rows_bytes)

            written = len(token_ids_bytes) + len(rows_bytes)
            block_end = _align_up(written, BLOCK_ALIGN)
            if block_end > written:
                f.write(b"\x00" * (block_end - written))
            cur_offset += block_end

        # Seek back and write directory
        f.seek(directory_offset)
        for entry in dir_entries:
            f.write(entry)

    # Compute payload SHA-256 prefix and header CRC32
    payload_sha_prefix = _compute_payload_sha256_prefix(out_path)
    header_no_crc = HEADER_STRUCT.pack(
        MAGIC,
        FORMAT_VERSION,
        _BOUND_TO_ID[bound_type],
        _DTYPE_TO_ID[ref_dtype],
        vocab_size,
        hidden_dim,
        actual_k,
        effective_num_groups,
        EPS_MARGIN_MODE_HIGHAM,
        _DTYPE_TO_ID[weight_dtype],
        0,
        0,  # placeholder CRC
        payload_sha_prefix,
        directory_offset,
        tables_offset,
        blocks_offset,
    )
    header_crc = _compute_header_crc32(header_no_crc)
    header_final = header_no_crc[:28] + struct.pack("<I", header_crc) + header_no_crc[32:64]

    with open(out_path, "r+b") as f:
        f.seek(0)
        f.write(header_final)

    total_bytes = out_path.stat().st_size
    index_metadata_bytes = HEADER_SIZE + actual_k * DIR_ENTRY_SIZE + tables_bytes
    return {
        "path": str(out_path),
        "bound_type": bound_type,
        "num_clusters": actual_k,
        "num_groups": effective_num_groups,
        "index_metadata_bytes": index_metadata_bytes,
        "tables_bytes": tables_bytes,
        "directory_bytes": actual_k * DIR_ENTRY_SIZE,
        "blocks_bytes": total_bytes - blocks_offset,
        "total_file_bytes": total_bytes,
    }


class CVDXIndex:
    """Read-only CVDX v1 index with integrity verification and 4 KB-aligned block reader."""

    def __init__(self, path: str | Path, verify_on_open: bool = True) -> None:
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._integrity_ok = False
        self._integrity_error: str | None = None

        file_size = os.fstat(self._file.fileno()).st_size
        if file_size < HEADER_SIZE:
            self.header = None
            self._integrity_error = "File smaller than CVDX header"
            return

        header_raw = self._file.read(HEADER_SIZE)
        (
            magic,
            version,
            bound_type_id,
            ref_dtype_id,
            vocab_size,
            hidden_dim,
            num_clusters,
            num_groups,
            eps_margin_mode,
            weight_dtype_id,
            _reserved,
            header_crc32,
            payload_sha256_prefix,
            directory_offset,
            tables_offset,
            blocks_offset,
        ) = HEADER_STRUCT.unpack(header_raw)

        if magic != MAGIC or version != FORMAT_VERSION:
            self.header = None
            self._integrity_error = f"Invalid magic/version: {magic!r} v{version}"
            return
        if bound_type_id not in _ID_TO_BOUND:
            self.header = None
            self._integrity_error = f"Invalid bound_type_id: {bound_type_id}"
            return
        if ref_dtype_id not in _ID_TO_DTYPE or weight_dtype_id not in _ID_TO_DTYPE:
            self.header = None
            self._integrity_error = "Invalid dtype id"
            return

        self.header = CVDXHeader(
            version=version,
            bound_type=_ID_TO_BOUND[bound_type_id],
            ref_dtype=_ID_TO_DTYPE[ref_dtype_id],
            weight_dtype=_ID_TO_DTYPE[weight_dtype_id],
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_clusters=num_clusters,
            num_groups=num_groups,
            eps_margin_mode=eps_margin_mode,
            header_crc32=header_crc32,
            payload_sha256_prefix=payload_sha256_prefix,
            directory_offset=directory_offset,
            tables_offset=tables_offset,
            blocks_offset=blocks_offset,
        )

        # Verify header CRC32 and basic bounds BEFORE allocating directory/table buffers
        # so a corrupted num_clusters or hidden_dim cannot trigger MemoryError / OOM.
        if _compute_header_crc32(header_raw) != header_crc32:
            self._integrity_error = "Header CRC32 mismatch"
            return

        dir_bytes_len = int(num_clusters) * DIR_ENTRY_SIZE
        if (
            num_clusters <= 0
            or hidden_dim <= 0
            or vocab_size <= 0
            or directory_offset < HEADER_SIZE
            or directory_offset + dir_bytes_len > file_size
            or tables_offset < directory_offset + dir_bytes_len
            or tables_offset > file_size
            or blocks_offset < tables_offset
            or blocks_offset > file_size
        ):
            self._integrity_error = "Corrupted header dimensions or section offsets"
            return

        # Load directory
        self.block_offsets = np.empty(num_clusters, dtype=np.uint64)
        self.block_counts = np.empty(num_clusters, dtype=np.uint32)
        self.min_token_id = np.empty(num_clusters, dtype=np.uint32)
        self.block_crc32 = np.empty(num_clusters, dtype=np.uint32)

        self._file.seek(directory_offset)
        dir_raw = self._file.read(dir_bytes_len)
        if len(dir_raw) != dir_bytes_len:
            self._integrity_error = "Truncated cluster directory"
            return
        for c_id in range(num_clusters):
            off, cnt, min_tid, crc = DIR_ENTRY_STRUCT.unpack_from(dir_raw, c_id * DIR_ENTRY_SIZE)
            self.block_offsets[c_id] = off
            self.block_counts[c_id] = cnt
            self.min_token_id[c_id] = min_tid
            self.block_crc32[c_id] = crc

        # Load centroid / radius / interval tables
        self.centroids: np.ndarray | None = None
        self.radii: np.ndarray | None = None
        self.group_radii: np.ndarray | None = None
        self.w_min: np.ndarray | None = None
        self.w_max: np.ndarray | None = None
        self._file.seek(tables_offset)

        bt = self.header.bound_type
        if bt in ("SPH", "GRP", "HYB"):
            self.centroids = self._read_array("<f4", (num_clusters, hidden_dim))
        if bt in ("SPH", "HYB"):
            self.radii = self._read_array("<f8", (num_clusters,))
        if bt in ("GRP", "HYB"):
            self.group_radii = self._read_array("<f8", (num_clusters, num_groups))
        if bt in ("INT", "HYB"):
            self.w_min = self._read_array("<f4", (num_clusters, hidden_dim))
            self.w_max = self._read_array("<f4", (num_clusters, hidden_dim))

        self.index_metadata_bytes = int(
            HEADER_SIZE
            + num_clusters * DIR_ENTRY_SIZE
            + sum(
                arr.nbytes
                for arr in (self.centroids, self.radii, self.group_radii, self.w_min, self.w_max)
                if arr is not None
            )
        )
        self.total_file_bytes = int(file_size)

        if verify_on_open:
            self.verify_integrity(verify_blocks=True)
        else:
            self._integrity_ok = self._verify_in_memory_metadata()

    def _read_array(self, dtype: str, shape: tuple[int, ...]) -> np.ndarray | None:
        itemsize = np.dtype(dtype).itemsize
        nbytes = int(np.prod(shape)) * itemsize
        buf = self._file.read(nbytes)
        if len(buf) != nbytes:
            self._integrity_error = f"Truncated table reading shape {shape} dtype {dtype}"
            return None
        return np.frombuffer(buf, dtype=dtype).copy().reshape(shape)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "CVDXIndex":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def integrity_error(self) -> str | None:
        return self._integrity_error

    def _verify_in_memory_metadata(self) -> bool:
        if self.header is None:
            return False
        h = self.header
        if h.vocab_size <= 0 or h.hidden_dim <= 0 or h.num_clusters <= 0:
            self._integrity_error = "Invalid dimensions or cluster count"
            return False
        if not validate_bound_metadata(
            bound_type=h.bound_type,
            hidden_dim=h.hidden_dim,
            num_clusters=h.num_clusters,
            centroids=self.centroids,
            radii=self.radii,
            group_radii=self.group_radii,
            w_min=self.w_min,
            w_max=self.w_max,
            num_groups=h.num_groups,
        ):
            self._integrity_error = "Bound metadata failed finiteness/shape/sign checks"
            return False
        if np.any(self.block_counts == 0):
            self._integrity_error = "Zero-count cluster in directory"
            return False
        if int(np.sum(self.block_counts)) != h.vocab_size:
            self._integrity_error = "Cluster counts do not sum to vocab_size"
            return False
        if np.any(self.min_token_id >= h.vocab_size):
            self._integrity_error = "Out-of-range min_token_id"
            return False
        if np.any((self.block_offsets % BLOCK_ALIGN) != 0):
            self._integrity_error = "Cluster block offset is not 4 KB aligned"
            return False
        return True

    def verify_integrity(self, verify_blocks: bool = True) -> bool:
        """Verify header CRC32, SHA-256 prefix, metadata checks, and optional block CRCs."""
        self._integrity_error = None
        if self.header is None:
            self._integrity_ok = False
            self._integrity_error = "Missing or invalid header"
            return False

        # Re-read header CRC32
        self._file.seek(0)
        header_raw = self._file.read(HEADER_SIZE)
        if len(header_raw) != HEADER_SIZE:
            self._integrity_ok = False
            self._integrity_error = "Header truncated"
            return False
        expected_crc = _compute_header_crc32(header_raw)
        if expected_crc != self.header.header_crc32:
            self._integrity_ok = False
            self._integrity_error = "Header CRC32 mismatch"
            return False

        if not self._verify_in_memory_metadata():
            self._integrity_ok = False
            return False

        if verify_blocks:
            actual_sha_prefix = _compute_payload_sha256_prefix(self.path)
            if actual_sha_prefix != self.header.payload_sha256_prefix:
                self._integrity_ok = False
                self._integrity_error = "Payload SHA-256 prefix mismatch"
                return False

            seen = np.zeros(self.header.vocab_size, dtype=np.uint32)
            itemsize = 2 if self.header.weight_dtype == "bfloat16" else 4
            for c_id in range(self.header.num_clusters):
                off = int(self.block_offsets[c_id])
                cnt = int(self.block_counts[c_id])
                tid_bytes_len = cnt * 4
                w_bytes_len = cnt * self.header.hidden_dim * itemsize
                self._file.seek(off)
                raw_block = self._file.read(tid_bytes_len + w_bytes_len)
                if len(raw_block) != tid_bytes_len + w_bytes_len:
                    self._integrity_ok = False
                    self._integrity_error = f"Truncated block {c_id}"
                    return False
                actual_crc = zlib.crc32(raw_block) & 0xFFFFFFFF
                if actual_crc != int(self.block_crc32[c_id]):
                    self._integrity_ok = False
                    self._integrity_error = f"Block {c_id} CRC32 mismatch"
                    return False
                tids = np.frombuffer(raw_block, dtype="<u4", count=cnt)
                if np.any(tids >= self.header.vocab_size):
                    self._integrity_ok = False
                    self._integrity_error = f"Out-of-range token_id in block {c_id}"
                    return False
                if int(np.min(tids)) != int(self.min_token_id[c_id]):
                    self._integrity_error = f"min_token_id mismatch in block {c_id}"
                    self._integrity_ok = False
                    return False
                np.add.at(seen, tids, 1)

            if not np.all(seen == 1):
                self._integrity_ok = False
                self._integrity_error = "Missing or duplicate token_ids across clusters"
                return False

        self._integrity_ok = True
        return True

    def is_healthy(self) -> bool:
        """Fast check combining cached open-time verification and live metadata checks."""
        return self._integrity_ok and self._verify_in_memory_metadata()

    def compute_safe_upper_bounds(
        self, h: np.ndarray, ref_dtype: RefDType | None = None
    ) -> np.ndarray:
        """Compute certified upward-rounded upper bounds U_C_safe(h) for all clusters."""
        if self.header is None:
            raise ValueError("Cannot compute bounds on invalid CVDX index")
        rd = ref_dtype if ref_dtype is not None else self.header.ref_dtype
        bt = self.header.bound_type
        if bt == "SPH":
            return compute_spherical_upper_bounds(h, self.centroids, self.radii, ref_dtype=rd)
        if bt == "GRP":
            return compute_grouped_upper_bounds(h, self.centroids, self.group_radii, ref_dtype=rd)
        if bt == "INT":
            return compute_interval_upper_bounds(h, self.w_min, self.w_max, ref_dtype=rd)
        if bt == "HYB":
            return compute_hybrid_upper_bounds(
                h,
                self.centroids,
                self.radii,
                self.group_radii,
                self.w_min,
                self.w_max,
                ref_dtype=rd,
            )
        raise ValueError(f"Unsupported bound_type: {bt!r}")

    def read_cluster_block(
        self, c_id: int, as_float32: bool = True
    ) -> tuple[np.ndarray, np.ndarray, int, int]:
        """Read a single cluster's contiguous 4 KB-aligned block.

        Returns (weights, token_ids, logical_bytes, aligned_4k_bytes).
        """
        if self.header is None:
            raise ValueError("Invalid CVDX index")
        off = int(self.block_offsets[c_id])
        cnt = int(self.block_counts[c_id])
        d = self.header.hidden_dim
        itemsize = 2 if self.header.weight_dtype == "bfloat16" else 4
        tid_len = cnt * 4
        w_len = cnt * d * itemsize
        total_len = tid_len + w_len
        aligned_len = _align_up(total_len, BLOCK_ALIGN)

        self._file.seek(off)
        raw = self._file.read(total_len)
        if len(raw) != total_len:
            raise IOError(f"Short read on cluster block {c_id}")

        tids = np.frombuffer(raw, dtype="<u4", count=cnt).copy()
        if self.header.weight_dtype == "bfloat16":
            w_raw = np.frombuffer(raw, dtype="<u2", offset=tid_len).reshape(cnt, d)
            weights = bf16_uint16_to_float32(w_raw) if as_float32 else w_raw.copy()
        else:
            weights = np.frombuffer(raw, dtype="<f4", offset=tid_len).reshape(cnt, d).copy()

        return weights, tids, total_len, aligned_len
