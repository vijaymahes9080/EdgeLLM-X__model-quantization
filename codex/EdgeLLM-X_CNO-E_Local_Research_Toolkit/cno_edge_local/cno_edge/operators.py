"""Direct factorized inference and safe, non-pickle serialization."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import numpy as np

def _finite(x):
    return np.issubdtype(x.dtype, np.floating) and np.isfinite(x).all()

@dataclass
class Operators:
    u: np.ndarray
    v: np.ndarray
    coefficients: np.ndarray
    rows: np.ndarray | None = None
    cols: np.ndarray | None = None

    def __post_init__(self):
        self.u = np.ascontiguousarray(self.u, dtype=np.float32)
        self.v = np.ascontiguousarray(self.v, dtype=np.float32)
        self.coefficients = np.ascontiguousarray(self.coefficients, dtype=np.float32)
        if any(a.ndim != 2 or not a.size or not _finite(a)
               for a in (self.u, self.v, self.coefficients)):
            raise ValueError("Expected nonempty finite 2-D arrays")
        if (self.rows is None) != (self.cols is None):
            raise ValueError("Both sparse index arrays required")
        if self.rows is None:
            if self.u.shape[1] != self.v.shape[1] or self.coefficients.shape[1] != self.u.shape[1]:
                raise ValueError("Incompatible diagonal program")
        else:
            for name, bound in (("rows", self.u.shape[1]), ("cols", self.v.shape[1])):
                a = np.asarray(getattr(self, name))
                if a.shape != self.coefficients.shape or a.dtype.kind not in "iu" or np.any(a < 0) or np.any(a >= bound):
                    raise ValueError(f"Invalid {name}")
                setattr(self, name, np.ascontiguousarray(a, dtype=np.int32))

    @property
    def shape(self):
        return (self.coefficients.shape[0], self.u.shape[0], self.v.shape[0])

    def apply(self, layer, x):
        if not isinstance(layer, (int, np.integer)) or not 0 <= layer < self.shape[0]:
            raise IndexError("Invalid layer")
        x = np.asarray(x, dtype=np.float32)
        if x.ndim not in (1, 2) or x.shape[0] != self.v.shape[0] or not np.isfinite(x).all():
            raise ValueError("Invalid activation")
        z = self.v.T @ x
        a = self.coefficients[layer]
        if self.rows is None:
            h = a * z if x.ndim == 1 else a[:, None] * z
        else:
            h = np.zeros((self.u.shape[1],) + z.shape[1:], dtype=np.float32)
            r, c = self.rows[layer], self.cols[layer]
            np.add.at(h, r, a * z[c] if x.ndim == 1 else a[:, None] * z[c])
        return self.u @ h

    def dense_for_validation(self, layer):
        # Small test matrices only; never called by apply().
        if self.rows is None:
            return (self.u * self.coefficients[layer]) @ self.v.T
        s = np.zeros((self.u.shape[1], self.v.shape[1]), dtype=np.float32)
        np.add.at(s, (self.rows[layer], self.cols[layer]), self.coefficients[layer])
        return self.u @ s @ self.v.T

    def to_bytes(self):
        arrays = dict(u=self.u, v=self.v, coefficients=self.coefficients)
        if self.rows is not None:
            arrays.update(rows=self.rows, cols=self.cols)
        return pack(arrays)

    @classmethod
    def from_bytes(cls, data, max_bytes=64*1024*1024):
        # Reject compressed archive expansion, malformed contents, and extra keys.
        import zipfile
        if len(data) > max_bytes:
            raise ValueError("Package exceeds size limit")
        try:
            with zipfile.ZipFile(BytesIO(data)) as z:
                infos = z.infolist()
                if len(infos) not in (3, 5) or sum(i.file_size for i in infos) > max_bytes:
                    raise ValueError("Invalid package size")
                if any(i.compress_type != zipfile.ZIP_STORED for i in infos):
                    raise ValueError("Compressed package not supported")
                if len({i.filename for i in infos}) != len(infos):
                    raise ValueError("Duplicate array")
            with np.load(BytesIO(data), allow_pickle=False) as f:
                keys = set(f.files)
                if keys not in ({"u","v","coefficients"}, {"u","v","coefficients","rows","cols"}):
                    raise ValueError("Invalid package members")
                arrays = {k: f[k] for k in keys}
                if any(arrays[k].dtype != np.float32 for k in ("u","v","coefficients")):
                    raise ValueError("Invalid factor precision")
                return cls(**arrays)
        except (OSError, EOFError, zipfile.BadZipFile, TypeError) as exc:
            raise ValueError("Invalid CNO package") from exc

def pack(arrays):
    out = BytesIO()
    np.savez(out, **arrays)
    return out.getvalue()

def save(model, path):
    Path(path).write_bytes(model.to_bytes())
