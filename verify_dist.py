"""Normalize source archive ownership and compare every runtime file byte for byte."""

import tarfile
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
dist = root / "dist"
(wheel,) = dist.glob("*.whl")
(source,) = dist.glob("*.tar.gz")
prefix = "astro_accel-4.2.0"
assert wheel.name == prefix + "-py3-none-any.whl" and source.name == prefix + ".tar.gz"
pkg = root / "src" / "astro_accel"
files = {
    p.relative_to(root / "src").as_posix(): p
    for p in pkg.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts
}
assert (
    len(
        {
            n.split("/")[2]
            for n in files
            if n.startswith("astro_accel/_kernels/") and n.count("/") > 2
        }
    )
    == 71
)
for name in [
    "py.typed",
    "_kernels/raster/rolling.cpp",
    "_kernels/raster/rolling.cu",
    "_kernels/raster/median.cpp",
    "_kernels/raster/median.cu",
    "_kernels/raster/mode.cpp",
    "_kernels/raster/mode.cu",
    "_kernels/coronagraph/expanding_arc.cpp",
    "_kernels/coronagraph/expanding_arc.h",
    "_kernels/coronagraph/arc.py",
    "coronagraph.py",
    "_kernels/coronagraph/expanding_arc.cu",
    "_kernels/coronagraph/kepler_stack.cpp",
    "_kernels/coronagraph/kepler_stack.cu",
    "_kernels/terrain/terrain.cpp",
    "_kernels/terrain/terrain.cu",
    "_kernels/scintillation/spline.cu",
    "_kernels/nufft/ragged.cu",
    "_kernels/nufft/fused.cu",
    "_kernels/opacity_xsec/opacity_voigt_common.h",
    "_kernels/opacity_xsec/opacity_xsec.cpp",
    "_kernels/opacity_xsec/opacity_xsec.cu",
    "_kernels/relative_binning/relbin.cpp",
    "_kernels/relative_binning/relbin.cu",
    "_kernels/sersic_fit/sersic_common.h",
    "_kernels/sersic_fit/sersic_cpu.cpp",
    "_kernels/sersic_fit/sersic_gpu.cu",
    "_kernels/pta_like/pta.cpp",
    "_kernels/pta_like/pta.cu",
    "_kernels/icecube_stack/icecube_stack_cpu.cpp",
    "_kernels/icecube_stack/icecube_stack_gpu.cu",
    "_kernels/simd/build.sh",
    "_kernels/dust/distance.json",
    "_kernels/occult/upstream/LICENSE",
    "_kernels/transit/upstream/LICENSE",
    "_kernels/kerr_bhpt/teukolsky_common.h",
    "_kernels/kerr_bhpt/teukolsky_grid_cpu.cpp",
    "_kernels/kerr_bhpt/teukolsky_grid_gpu.cu",
    "_kernels/modular_series/ff_bhpt_cpu.cpp",
    "_kernels/modular_series/ff_bhpt_gpu.cu",
]:
    assert "astro_accel/" + name in files, name
for path in files.values():
    assert (
        path.suffix
        in {".py", ".cu", ".cpp", ".c", ".h", ".hpp", ".cuh", ".sh", ".json", ".typed"}
        or path.name == "LICENSE"
    ), path


def normalized(member):
    return member.uid == member.gid == 0 and member.uname == member.gname == ""


with tarfile.open(source) as src:
    if not all(map(normalized, src)):
        temp = source.with_suffix(".tmp")
        with tarfile.open(temp, "w:gz") as dst:
            for member in src:
                stream = src.extractfile(member) if member.isfile() else None
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                for field in ("uid", "gid", "uname", "gname"):
                    member.pax_headers.pop(field, None)
                dst.addfile(member, stream)
        temp.replace(source)

with zipfile.ZipFile(wheel) as z, tarfile.open(source) as tar:
    assert z.testzip() is None and all(map(normalized, tar))
    assert len(z.namelist()) == len(set(z.namelist()))
    assert len(tar.getnames()) == len(set(tar.getnames()))
    wheel_files = {n for n in z.namelist() if not n.startswith(prefix + ".dist-info/")}
    sdist_files = {
        m.name.removeprefix(prefix + "/src/")
        for m in tar
        if m.isfile() and m.name.startswith(prefix + "/src/astro_accel/")
    }
    for actual in (wheel_files, sdist_files):
        assert actual == files.keys(), actual ^ files.keys()
    for name, path in files.items():
        assert (
            tar.extractfile(f"{prefix}/src/{name}").read()
            == z.read(name)
            == path.read_bytes()
        ), name
    for name in ("LICENSE", "NOTICE"):
        assert (
            z.read(f"{prefix}.dist-info/licenses/{name}") == (root / name).read_bytes()
        )
    for path in [
        "CHANGELOG.md",
        "CITATION.cff",
        "LICENSE",
        "NOTICE",
        "README.md",
        "BENCHMARKS.md",
        "benchmarks/matrix.json",
        "benchmarks/v4_benchmarks.json",
        "docs/PRIOR_ART.md",
        "docs/KERNELS.md",
        "docs/astro_accel_v4_benchmarks.png",
        "paper/paper.md",
        *(p.relative_to(root).as_posix() for p in (root / "tests").rglob("*.py")),
    ]:
        assert (
            tar.extractfile(f"{prefix}/{path}").read() == (root / path).read_bytes()
        ), path
print(
    f"Verified {len(files)} runtime files across source, sdist and wheel, including 71 kernel directories."
)
