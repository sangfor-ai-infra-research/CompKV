import os
from functools import cache
from pathlib import Path


@cache
def load_extension():
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parent
    build = Path(os.environ.get("COMPKV_BUILD_DIR", str(Path.home() / ".cache/compkv/build")))
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="compkv_decode_ext",
        sources=[str(root / "extension.cpp"), str(root / "exact.cu")],
        extra_include_paths=[str(root / "vendor/include")],
        extra_cflags=["-O3", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        extra_cuda_cflags=["-O3", "-std=c++17"],
        build_directory=str(build),
        verbose=True,
    )
