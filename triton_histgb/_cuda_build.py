"""Build loader for the compiled-CUDA accelerator (library copy).

The extension (_hgb_cuda.cu, shipped inside this package) is compiled
on first use through torch.utils.cpp_extension -- importing the
package never compiles anything. A CUDA toolchain is located in this
order:

1. TRITON_HISTGB_CUDA_HOME -- a directory containing bin/nvcc.
2. CUDA_HOME / an nvcc on PATH (a system CUDA toolkit).
3. The AccelGPT dev toolchain (TRITON_HISTGB_TOOLCHAIN or the
   cuda/toolchain folder next to a source checkout), whose
   pre-assembled cuda_home/ is used as-is.
4. NVIDIA's pip wheels in site-packages (pip install
   triton-histgb[cuda]): IF a wheel ever ships an nvcc driver
   binary, a cuda_home shim is assembled from it plus the
   nvidia/cuda_runtime / nvidia/cuda_cccl headers/libs under
   ~/.cache/triton_histgb/. Verified 2026-12-05: the current
   nvidia-cuda-nvcc-cu12 wheel (12.9.86) ships ptxas, nvvm and
   headers but NO nvcc driver -- which is why the dev build took
   nvcc from NVIDIA's redist archive. On a bare machine, routes
   1-3 (a real toolkit) are the working ones.

ninja is required by torch's builder: taken from PATH, the ninja
pip package, or the dev toolchain, in that order.
"""
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CU_SOURCE = HERE / '_hgb_cuda.cu'
CACHE = Path.home() / '.cache' / 'triton_histgb'


def _has_nvcc(d):
    return d is not None and (Path(d) / 'bin' / 'nvcc').exists()


def _site_nvidia():
    import site
    roots = []
    for base in site.getsitepackages() + [site.getusersitepackages()]:
        n = Path(base) / 'nvidia'
        if n.is_dir():
            roots.append(n)
    return roots


def _link_all(src, dst):
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        link = dst / p.name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(p)


def _assemble_from_wheels():
    home = CACHE / 'cuda_home'
    if _has_nvcc(home):
        return home
    for nroot in _site_nvidia():
        nvcc_dir = None
        for cand in (nroot / 'cuda_nvcc', nroot / 'cuda-nvcc'):
            if (cand / 'bin' / 'nvcc').exists():
                nvcc_dir = cand
                break
        if nvcc_dir is None:
            continue
        bin_link = home / 'bin'
        home.mkdir(parents=True, exist_ok=True)
        if not bin_link.exists():
            bin_link.symlink_to(nvcc_dir / 'bin')
        _link_all(nvcc_dir / 'include', home / 'include')
        _link_all(nroot / 'cuda_runtime' / 'include', home / 'include')
        _link_all(nroot / 'cuda_cccl' / 'include', home / 'include')
        _link_all(nroot / 'cuda_runtime' / 'lib', home / 'lib64')
        _link_all(nvcc_dir / 'lib', home / 'lib64')
        lib = home / 'lib64'
        so = lib / 'libcudart.so'
        if lib.is_dir() and not so.exists() and not so.is_symlink():
            versioned = sorted(lib.glob('libcudart.so.*'))
            if versioned:
                so.symlink_to(versioned[0].name)
        if _has_nvcc(home):
            return home
    return None


def _dev_toolchain():
    cands = []
    env = os.environ.get('TRITON_HISTGB_TOOLCHAIN')
    if env:
        cands.append(Path(env))
    # source-checkout layout: <root>/triton-histgb/repo/triton_histgb/
    # with the toolchain at <root>/triton-histgb/cuda/toolchain/
    cands.append(HERE.parent.parent / 'cuda' / 'toolchain')
    for tc in cands:
        if _has_nvcc(tc / 'cuda_home'):
            return tc
    return None


def _find_ninja_dirs():
    dirs = []
    try:
        import ninja
        dirs.append(str(Path(ninja.__file__).parent / 'data' / 'bin'))
    except Exception:
        pass
    tc = _dev_toolchain()
    if tc is not None and (tc / 'ninja_pkg' / 'bin' / 'ninja').exists():
        dirs.append(str(tc / 'ninja_pkg' / 'bin'))
    return dirs


def load_ext(source=None, name='hgb_cuda_ext', verbose=False):
    cuda_home = None
    env_home = os.environ.get('TRITON_HISTGB_CUDA_HOME')
    if _has_nvcc(env_home):
        cuda_home = Path(env_home)
    elif _has_nvcc(os.environ.get('CUDA_HOME')):
        cuda_home = Path(os.environ['CUDA_HOME'])
    elif shutil.which('nvcc'):
        cuda_home = Path(shutil.which('nvcc')).resolve().parent.parent
    else:
        tc = _dev_toolchain()
        if tc is not None:
            cuda_home = tc / 'cuda_home'
        else:
            cuda_home = _assemble_from_wheels()
    if cuda_home is None:
        raise RuntimeError(
            'triton_histgb: no CUDA toolchain found. Install a CUDA '
            'toolkit, or run: pip install triton-histgb[cuda]')
    os.environ['CUDA_HOME'] = str(cuda_home)
    path_bits = [str(cuda_home / 'bin')] + _find_ninja_dirs()
    os.environ['PATH'] = os.pathsep.join(path_bits + [os.environ.get('PATH', '')])
    if not os.environ.get('TORCH_CUDA_ARCH_LIST'):
        try:
            import torch
            if torch.cuda.is_available():
                major, minor = torch.cuda.get_device_capability(0)
                os.environ['TORCH_CUDA_ARCH_LIST'] = f'{major}.{minor}'
        except Exception:
            pass
    from torch.utils.cpp_extension import load
    build_dir = CACHE / 'build'
    build_dir.mkdir(parents=True, exist_ok=True)
    # rpath to the toolchain's lib dir: the extension links libcudart,
    # which is not necessarily on the loader path (e.g. when the
    # toolchain came from pip wheels in site-packages).
    ldflags = [f'-Wl,-rpath,{cuda_home / "lib64"}']
    return load(name=name, sources=[str(source or CU_SOURCE)],
                build_directory=str(build_dir),
                extra_cuda_cflags=['-O3'], extra_ldflags=ldflags,
                verbose=verbose)
