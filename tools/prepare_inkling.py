"""Offline setup on arm64 macOS. Provide the exact source files and a fresh directory."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tarfile
import tempfile
import numpy as np

ORIGINAL = "f6533d05a0f01d6187160a51dc43e136b39dcc69485c2b819fda7ade0f4611ea"
ADAPTED = "c419c87df0488a849fea6e80ec988887b828c8b69091ebea9b3a5b9554d901f6"
TOKENIZER = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
LLAMA = "2aabc6be47f7287c30c734c6af2118a765b8e1db17bde84af3a34c134561d84b"
ADAPTER = "8238e7dad23e7b23b5bc9aee70a6519f41b2d40ebfc3815842d160b27a3f437e"
HEADERS = {
    "ggml-alloc.h": "d114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d",
    "ggml-backend.h": "31879e16308b7894f2156d34d0fb4fbf62e919c11799ebe656e5f9b2d2415052",
    "ggml-cpp.h": "bc15ba002c68685df23faae42df0d2b3d58032011f88b649021ab92485862c72",
    "ggml-cpu.h": "316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e",
    "ggml-opt.h": "3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2",
    "ggml.h": "2c37ae7e63c6b1db28891fea892d5001d24c27b9bc13dfad8b487f3909b2ba35",
    "gguf.h": "108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa",
    "llama.h": "95139e4abb8300c3d2b13b37499a834bf8cf1a3bb00a53b93f133ab48632c8a4",
}
DYLIBS = {
    "libllama.1.dylib": [
        "llama-b13171/libllama.1.1.1.dylib",
        "8852c9b6e5a2a795f9e645420a835800c7846652decaad08988f53624ce4a17f",
    ],
    "libggml.1.dylib": [
        "llama-b13171/libggml.1.2.0.dylib",
        "584c41dd68ce78b360f4e979217b1510b4b95624de2374fbec8e8db97d46980d",
    ],
    "libggml-cpu.1.dylib": [
        "llama-b13171/libggml-cpu.1.2.0.dylib",
        "f31da83539d94c34957eec3604c27d8fd35995535ac04bf629bd6b16b7bd78a9",
    ],
    "libggml-metal.1.dylib": [
        "llama-b13171/libggml-metal.1.2.0.dylib",
        "cf2b6f2b60b698bd5a9d7e709857b24d4606525a0c26410058383b1e9c58fb15",
    ],
    "libggml-blas.1.dylib": [
        "llama-b13171/libggml-blas.1.2.0.dylib",
        "4b9151acb5060111cb53a78b0e05ae12f713fb2aeb8f7932072ba4818d1e26bc",
    ],
    "libggml-rpc.1.dylib": [
        "llama-b13171/libggml-rpc.1.2.0.dylib",
        "21fd7cccd50ea60487fabb89ebe2da98bdbcec1b61a2272d0c71879c03e65415",
    ],
    "libggml-base.1.dylib": [
        "llama-b13171/libggml-base.1.2.0.dylib",
        "0f51759555ae79a31a2af5ded1a40742a73ed8eed6c00328220e4cc66056785a",
    ],
}
# GGUF type field offset, data offset, number of bytes. Valid only for ORIGINAL.
MATRICES = [
    [11932842, 1270460544, 1769472],
    [11933041, 1272297088, 110592],
    [11934165, 1516741760, 1769472],
    [11934423, 1518587520, 110592],
    [11935547, 1764082816, 1769472],
    [11935805, 1765928576, 110592],
    [11936929, 2010004608, 1769472],
    [11937187, 2011850368, 110592],
    [11938311, 2300753024, 1769472],
    [11938569, 2302598784, 110592],
    [11939393, 2582337664, 147456],
    [11939828, 2590294144, 1769472],
    [11940094, 2592158336, 110592],
    [11940286, 2593907328, 147456],
    [11941347, 2883318912, 1769472],
    [11941605, 2885164672, 110592],
    [11943638, 3279406208, 1769472],
    [11943896, 3281251968, 110592],
    [11945929, 3696266368, 1769472],
    [11946187, 3698112128, 110592],
    [11948220, 4113937536, 1769472],
    [11948478, 4115783296, 110592],
    [11950520, 4626238592, 1769472],
    [11950782, 4628084352, 110592],
    [11952541, 5054541952, 147456],
    [11952983, 5066369152, 1769472],
    [11953253, 5068233344, 110592],
    [11953448, 5070867072, 147456],
    [11955448, 5486795904, 1769472],
    [11955710, 5488641664, 110592],
    [11957774, 5967651968, 1769472],
    [11958036, 5969497728, 110592],
    [11960100, 6364292224, 1769472],
    [11960362, 6366137984, 110592],
    [11962426, 6802902144, 1769472],
    [11962688, 6804747904, 110592],
    [11964752, 7244221568, 1769472],
    [11965014, 7246067328, 110592],
    [11966773, 7715655808, 147456],
    [11967215, 7726542976, 1769472],
    [11967485, 7728407168, 110592],
    [11967680, 7730469504, 147456],
    [11969680, 8163503232, 1769472],
    [11969942, 8165348992, 110592],
    [11971084, 8547222656, 1769472],
    [11971346, 8549068416, 110592],
    [11972488, 8953889920, 1769472],
    [11972750, 8955735680, 110592],
    [11973892, 9359285376, 1769472],
    [11974154, 9361131136, 110592],
    [11975296, 9786799232, 1769472],
    [11975558, 9788644992, 110592],
    [11976395, 10185076864, 147456],
    [11976837, 10194139264, 1769472],
    [11977107, 10196003456, 110592],
    [11977302, 10198065792, 147456],
]


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(path, required):
    if not path.is_file() or sha(path) != required:
        raise ValueError(f"Wrong revision or checksum for {path.name}")
    return path


def verified_copy(src, dst, expected):
    data = check(src, expected).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("File changed")
    with dst.open("xb") as w:
        w.write(data)


def adapt(source, dest):
    # The caller supplies a local, verified, immutable GGUF. Never retype an existing file.
    src = check(source, ORIGINAL).resolve(strict=True)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    library = ct.CDLL(None, use_errno=True)
    clone = library.clonefile
    clone.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int]
    clone.restype = ct.c_int
    if clone(os.fsencode(src), os.fsencode(dest), 0) != 0:
        if shutil.disk_usage(dest.parent).free < src.stat().st_size + 9 * 2**30:
            raise OSError(
                "No APFS clone available. A full copy needs room for the model plus 9 GiB of headroom."
            )
        with src.open("rb") as r, dest.open("xb") as w:
            shutil.copyfileobj(r, w, 2**22)
    if dest.is_symlink() or os.path.samefile(src, dest):
        raise ValueError("Not an independent copy")
    dest.chmod(0o600)
    with dest.open("r+b") as f:
        for offset, data, n in MATRICES:
            f.seek(offset)
            if struct.unpack("<I", f.read(4))[0] != 30:
                raise ValueError("BF16 metadata")
            f.seek(data)
            bits = np.frombuffer(f.read(n), dtype="<u2").astype("<u4")
            before = (bits << 16).view("<f4")
            after = before.astype("<f2")
            if (
                not np.isfinite(after).all()
                or np.abs(before - after.astype("<f4")).max() > 3e-8
            ):
                raise ValueError("Incorrect conversion")
            f.seek(offset)
            f.write(struct.pack("<I", 1))
            f.seek(data)
            f.write(after.tobytes())
        f.flush()
        os.fsync(f.fileno())
    check(dest, ADAPTED)


def runtime(args, folder):
    local = folder / "bin"
    local.mkdir(mode=0o700)
    with tarfile.open(check(args.llama, LLAMA), "r:gz") as package:
        for name, (path, required) in DYLIBS.items():
            member = package.getmember(path)
            if not member.isfile() or member.size > 64 * 2**20:
                raise ValueError("Invalid library")
            out = local / name
            with package.extractfile(member) as r, out.open("xb") as w:
                shutil.copyfileobj(r, w)
            check(out, required).chmod(0o700)
    dst = folder / "adapter.dylib"
    with tempfile.TemporaryDirectory() as tmp:
        inc = Path(tmp)
        for name, sha256 in HEADERS.items():
            verified_copy(args.headers / name, inc / name, sha256)
        src = inc / "adapter.cpp"
        verified_copy(Path(__file__).with_name("inkling_adapter.cpp"), src, ADAPTER)
        subprocess.run(
            [
                "/usr/bin/clang++",
                "-std=c++17",
                "-O2",
                "-dynamiclib",
                "-fPIC",
                "-Wno-deprecated-declarations",
                "-I",
                str(inc),
                str(src),
                *(
                    str(local / k)
                    for k in (
                        "libllama.1.dylib",
                        "libggml.1.dylib",
                        "libggml-base.1.dylib",
                    )
                ),
                "-Wl,-rpath,@loader_path/bin",
                "-o",
                str(dst),
            ],
            check=True,
        )
    return sha(dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("gguf", "tokenizer", "llama", "headers", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        p.error("The supplied runtime is for arm64 macOS")
    dest = args.out.absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Choose a fresh output directory")
    if not dest.parent.is_dir():
        raise ValueError("Create the parent directory first")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".inkling-") as tmp:
        work = Path(tmp) / "reader"
        work.mkdir(mode=0o700)
        verified_copy(args.tokenizer, work / "tokenizer.json", TOKENIZER)
        adapter = runtime(args, work)
        adapt(args.gguf, work / "inkling.gguf")
        manifest = dict(
            gguf=ADAPTED, tokenizer=TOKENIZER, adapter=adapter, source=ADAPTER
        )
        (work / "local-build.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        work.rename(dest)
    print("Prepared local runtime", dest)
    print("Adapter SHA-256", adapter)


if __name__ == "__main__":
    main()
