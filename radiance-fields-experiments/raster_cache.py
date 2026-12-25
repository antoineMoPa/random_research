"""Lossless row-compressed training rasters with NumPy-style random access."""
import argparse
import json
from pathlib import Path
import time
import zlib

import numpy as np


class PackedRasters:
    def __init__(self, directory, key, spec):
        self.shape = tuple(spec["shape"])
        self.dtype = np.dtype(spec["dtype"])
        self.nbytes = int(np.prod(self.shape)) * self.dtype.itemsize
        self.offsets = np.load(directory / f"{key}-offsets.npy", mmap_mode="r")
        self.data = np.memmap(directory / f"{key}.pack", dtype=np.uint8, mode="r")
        if len(self.offsets) != len(self) + 1 or int(self.offsets[-1]) != len(self.data):
            raise ValueError(f"Incomplete packed raster file {key}")

    def __len__(self):
        return self.shape[0]

    def row(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        begin, end = self.offsets[index:index + 2]
        raw = zlib.decompress(memoryview(self.data[int(begin):int(end)]))
        return np.frombuffer(raw, dtype=self.dtype).reshape(self.shape[1:])

    def __iter__(self):
        for index in range(len(self)):
            yield self.row(index)

    def __getitem__(self, key):
        if not isinstance(key, tuple):
            key = (key,)
        first, *rest = key
        if isinstance(first, (int, np.integer)):
            return self.row(int(first))[tuple(rest)]
        indices = np.arange(len(self))[first]
        unique, inverse = np.unique(indices, return_inverse=True)
        rows = np.stack([self.row(int(index)) for index in unique]) if len(unique) else np.empty((0, *self.shape[1:]), dtype=self.dtype)
        remapped = inverse.reshape(indices.shape)
        if isinstance(first, slice):
            return rows[remapped][(slice(None), *rest)]
        return rows[(remapped, *rest)]


def load_rasters(cache, key):
    manifest = cache / "rasters-packed.json"
    if manifest.is_file():
        spec = json.loads(manifest.read_text())
        return PackedRasters(cache, key, spec[key])
    try:
        return np.load(cache / f"{key}.npy", mmap_mode="r")
    except FileNotFoundError:
        if manifest.is_file():
            spec = json.loads(manifest.read_text())
            return PackedRasters(cache, key, spec[key])
        raise


def pack(cache):
    """Publish packed rasters only after verifying every row round-trips exactly."""
    ready = np.load(cache / "ready.npy", mmap_mode="r")
    if not ready.all():
        raise ValueError("Finish rendering all training rows before packing the cache")
    manifest = cache / "rasters-packed.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    specs = {}
    for key in ("source", "views"):
        source = np.load(cache / f"{key}.npy", mmap_mode="r")
        offsets = np.zeros(len(source) + 1, dtype=np.int64)
        path = cache / f"{key}.pack"
        pending = path.with_suffix(".pending")
        start = time.time()
        with pending.open("wb") as stream:
            for index, row in enumerate(source):
                raw = row.tobytes()
                compressed = zlib.compress(raw, level=1)
                if zlib.decompress(compressed) != raw:
                    raise ValueError(f"Raster compression failed at {key} row {index}")
                stream.write(compressed)
                offsets[index + 1] = stream.tell()
                if index % 5000 == 0:
                    print(key, index, "rows", flush=True)
        pending.replace(path)
        np.save(cache / f"{key}-offsets.npy", offsets)
        specs[key] = dict(shape=list(source.shape), dtype=source.dtype.str)
        packed = PackedRasters(cache, key, specs[key])
        # Verify the stored bytes and offset index as well as the compressor.
        for index, row in enumerate(source):
            if not np.array_equal(row, packed.row(index)):
                raise ValueError(f"Packed raster verification failed at {key} row {index}")
        print(key, f"{source.nbytes/1e9:.2f} GB → {path.stat().st_size/1e9:.2f} GB",
              f"in {time.time()-start:.1f} seconds", flush=True)
    pending = manifest.with_suffix(".pending")
    pending.write_text(json.dumps(specs, indent=2))
    pending.replace(manifest)


def release_raw(cache):
    """Verify published packed files against raw rasters before removing duplicates."""
    manifest = json.loads((cache / "rasters-packed.json").read_text())
    paths = []
    for key in ("source", "views"):
        path = cache / f"{key}.npy"
        if not path.exists():
            continue
        raw = np.load(path, mmap_mode="r")
        packed = PackedRasters(cache, key, manifest[key])
        if raw.shape != packed.shape or raw.dtype != packed.dtype:
            raise ValueError(f"Raw raster format differs for {key}")
        for index, row in enumerate(raw):
            if not np.array_equal(row, packed.row(index)):
                raise ValueError(f"Raw/packed raster mismatch at {key} row {index}")
        del raw, packed
        paths.append(path)
    for path in paths:
        print("Removing verified duplicate", path.name, flush=True)
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent / "data/.rolling-novel-cache")
    parser.add_argument("--release-raw", action="store_true", help="Verify and remove original duplicate rasters")
    args = parser.parse_args()
    if args.release_raw:
        release_raw(args.cache)
    else:
        pack(args.cache)


if __name__ == "__main__":
    main()
