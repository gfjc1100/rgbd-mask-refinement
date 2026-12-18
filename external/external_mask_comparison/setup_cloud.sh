#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ASSETS="${EXTERNAL_REFINER_ASSETS:-$HERE/assets}"
METHOD="${1:-all}"
BASE="${PYTHON_BIN:-python}"
CONDA="${CONDA_EXE:-conda}"
case "$METHOD" in all|cascadepsp|segrefiner_lr|samrefiner) ;; *) echo 'Unknown method' >&2; exit 2;; esac
mkdir -p "$ASSETS/repos" "$ASSETS/weights/cascade" "$ASSETS/tmp"
ASSETS="$(cd -- "$ASSETS" && pwd)"
export TMPDIR="$ASSETS/tmp" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

fetch_repo() {
    local name="$1" source="$2" revision="$3" dir="$ASSETS/repos/$1"
    if [[ ! -d "$dir/.git" ]]; then
        git init -q "$dir"
    fi
    if [[ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
        git -C "$dir" fetch --depth 1 "$source" "$revision"
        git -C "$dir" checkout --detach FETCH_HEAD
    fi
    [[ "$(git -C "$dir" rev-parse HEAD)" == "$revision" ]]
    if [[ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
        echo "Tracked source files differ from the pinned author version: $name" >&2
        exit 1
    fi
}

download() {
    local url="$1" target="$2" bytes="$3"
    if [[ -f "$target" && "$(wc -c < "$target")" -eq "$bytes" ]]; then
        return
    fi
    if [[ ! -f "$target.download" || "$(wc -c < "$target.download")" -ne "$bytes" ]]; then
        if ! curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 \
            --continue-at - --output "$target.download" "$url"; then
            curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 \
                --output "$target.download" "$url"
        fi
    fi
    if [[ "$(wc -c < "$target.download")" -ne "$bytes" ]]; then
        echo "Wrong download size: $target.download. Check upstream access before using this file." >&2
        exit 1
    fi
    mv -- "$target.download" "$target"
}

install_shared() {
    "$1" -m pip install 'numpy==1.26.4' 'scipy==1.11.4' 'opencv-python-headless==4.10.0.84' \
        'pycocotools==2.0.10' 'Pillow>=9,<12' 'requests>=2,<3' 'tqdm>=4,<5'
}

if [[ "$METHOD" != segrefiner_lr ]]; then
    if [[ ! -x "$ASSETS/main/bin/python" ]]; then
        "$BASE" -m venv --system-site-packages "$ASSETS/main"
    fi
    MAIN="$ASSETS/main/bin/python"
    "$MAIN" -c 'import torch, torchvision; print("base torch", torch.__version__, "CUDA", torch.version.cuda)'
    install_shared "$MAIN"
fi

if [[ "$METHOD" == all || "$METHOD" == cascadepsp ]]; then
    fetch_repo CascadePSP https://github.com/hkchengrex/CascadePSP.git 481847c8f20d11e036c2b29d0be290aa8fa26071
    cascade="$ASSETS/weights/cascade/model"
    if ! printf '%s  %s\n' 7478d4a9c42ab52beb6d7e9683402fe0 "$cascade" | md5sum --check --status; then
        curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 \
            --output "$cascade.download" 'https://github.com/hkchengrex/CascadePSP/releases/download/v1.0/model'
        printf '%s  %s\n' 7478d4a9c42ab52beb6d7e9683402fe0 "$cascade.download" | md5sum --check
        mv -- "$cascade.download" "$cascade"
    fi
fi

if [[ "$METHOD" == all || "$METHOD" == segrefiner_lr ]]; then
    fetch_repo SegRefiner https://github.com/MengyuWang826/SegRefiner.git 53419a2d38ea3da0b6e2be77e5b45e139195a0b3
    if [[ -n "${SEG_PYTHON_BIN:-}" ]]; then
        SEG="$SEG_PYTHON_BIN"
    else
        SEG="$ASSETS/seg/bin/python"
        if [[ ! -x "$SEG" ]]; then
            "$CONDA" create -y -p "$ASSETS/seg" python=3.10 pip
        fi
        "$SEG" -m pip install 'torch==1.12.1+cu113' 'torchvision==0.13.1+cu113' \
            --extra-index-url https://download.pytorch.org/whl/cu113
        install_shared "$SEG"
        "$SEG" -m pip install --only-binary=mmcv-full 'mmcv-full==1.7.1' \
            -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.12.0/index.html
        "$SEG" -m pip install matplotlib six terminaltables
    fi
    PYTHONPATH="$ASSETS/repos/SegRefiner${PYTHONPATH:+:$PYTHONPATH}" "$SEG" -c \
        'import mmcv, torch, cv2, pycocotools; from mmdet.models import build_detector; print(torch.__version__, mmcv.__version__)'
    download 'https://drive.usercontent.google.com/download?id=1FrhbdwNyTlQYNbF9IgFF2tY3iQXHFcau&export=download&confirm=t' \
        "$ASSETS/weights/segrefiner_lr_latest.pth" 474603251
fi

if [[ "$METHOD" == all || "$METHOD" == samrefiner ]]; then
    fetch_repo SAMRefiner https://github.com/linyq2117/SAMRefiner.git 4bb7f95738c7a2e805f189210fb09e02a2197557
    GEODIS_CHECK='import FastGeodis, torch; x=torch.ones((1,1,8,8),device="cuda" if torch.cuda.is_available() else "cpu"); FastGeodis.generalised_geodesic2d(x, x, 1e10, 0., 2).sum().item()'
    if ! "$MAIN" -c "$GEODIS_CHECK" >/dev/null 2>&1; then
        "$MAIN" -m pip install 'setuptools<81' wheel ninja
        MAX_JOBS="${MAX_JOBS:-2}" "$MAIN" -m pip install --ignore-installed --no-deps --no-build-isolation 'FastGeodis==1.0.5'
    fi
    "$MAIN" -c "$GEODIS_CHECK"
    download 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth' \
        "$ASSETS/weights/sam_vit_h_4b8939.pth" 2564550879
fi

printf 'External refiner setup complete: %s\n' "$ASSETS"
