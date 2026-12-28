#!/usr/bin/env bash
# Server-side control script. The local CLI (autodl/hela3-autodl) runs it over ssh; it can also be
# used directly on the server: bash /root/autodl-tmp/hela3/current/autodl/remote/ctl.sh status
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=env.sh
. "$HERE/env.sh"

RUN="${HELA3_BASE:?}/run"
LOGS="$HELA3_BASE/logs"
DRAIN="${TELA_WEBUI_STATE:?}/drain"
KEEP_RELEASES=4
EX_BUSY=75

say() { printf '%s\n' "$*"; }
die() { printf '错误：%s\n' "$*" >&2; exit 1; }

mkdir -p "$RUN" "$LOGS" "$TMPDIR" "$TELA_WEBUI_STATE" "$TELA_OUTPUT_DIR" "$TELA_CACHE" "$TELA_MODELS" \
  "$HELA3_BASE/config" "$HELA3_BASE/bin"

lock() { # one deploy / setup / download at a time; idle_shutdown.py treats it as busy
  exec 9>"$RUN/ops.lock"
  flock -n 9 || die "另一个部署 / 安装 / 下载正在进行"
}

release_name() { basename "$(readlink -e "$HELA3_BASE/current" || echo none)"; }

# ---------------------------------------------------------------- processes
pid_alive() { [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

spawn() { # name command... : restart-on-failure loop in its own process group
  local name="$1"; shift
  if pid_alive "$name"; then return 0; fi
  # shellcheck disable=SC2016
  setsid nohup bash -c 'while :; do "$@"; rc=$?; echo "[$(date "+%F %T")] exited rc=$rc"; [ $rc -eq 0 ] && break; sleep 3; done' \
    "hela3-$name" "$@" >>"$LOGS/$name.log" 2>&1 </dev/null 9>&- &
  echo $! > "$RUN/$name.pid"
}

kill_group() {
  local name="$1" pid
  if pid_alive "$name"; then
    pid="$(cat "$RUN/$name.pid")"
    kill -TERM -- "-$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do pid_alive "$name" || break; sleep 0.5; done
    if pid_alive "$name"; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
  fi
  rm -f "${RUN:?}/${name:?}.pid"
}

webui_ok() { # [port]
  curl -sf -m 3 "http://127.0.0.1:${1:-$TELA_WEBUI_PORT}/api/status" >/dev/null
}

undrain() { rm -f "${DRAIN:?}"; }

start_all() {
  undrain
  if ! pid_alive webui && webui_ok; then say "端口 $TELA_WEBUI_PORT 已被别的进程占用" >&2; return 1; fi
  start_llm
  spawn webui "$HELA3_PYTHON" "$HELA3_RELEASE/scripts/webui.py"
  local ok=0
  for _ in $(seq 1 40); do if webui_ok; then ok=1; break; fi; sleep 0.5; done
  if [ "$ok" -ne 1 ]; then tail -20 "$LOGS/webui.log" >&2; return 1; fi
  start_idle
  say "WebUI 已启动（服务器本机 127.0.0.1:$TELA_WEBUI_PORT，版本 $(basename "$HELA3_RELEASE")）"
}

# The language model that expands prompts. Loaded for the few seconds it writes, then unloaded (prompt_expand.py).
LLM_DIR="$HELA3_BASE/llm"
start_llm() {
  [ -x "$LLM_DIR/env/bin/ollama" ] && [ "${HELA3_LLM:-}" != off ] && [ -z "${HELA3_LLM_URL:-}" ] || return 0
  spawn llm env HOME="$LLM_DIR" OLLAMA_MODELS="$LLM_DIR/models" OLLAMA_HOST=127.0.0.1:11434 "$LLM_DIR/env/bin/ollama" serve
}

start_idle() {
  kill_group idle
  if [ "${HELA3_IDLE_SHUTDOWN_MINUTES:-0}" != 0 ]; then
    spawn idle "$HELA3_PYTHON" "$HERE/idle_shutdown.py"
    say "空闲自动关机：${HELA3_IDLE_SHUTDOWN_MINUTES} 分钟"
  fi
}

require_idle() { # drain first, then look, so nothing can slip in between
  echo "$1" > "$DRAIN"
  if webui_ok; then sleep 2; fi
  local why
  if ! why="$("$HELA3_PYTHON" "$HERE/busy.py" --own-lock)"; then
    undrain
    say "有任务在进行，没有执行操作："; say "$why"
    exit "$EX_BUSY"
  fi
}

stop_all() { kill_group idle; kill_group webui; kill_group llm; "$HERE/comfyui-ctl.sh" stop >/dev/null 2>&1 || true; }

# ---------------------------------------------------------------- releases
write_wrappers() { # stable entry points; the release is resolved on every call
  local name script tmp
  for name in tela-motion:scripts/tela_motion.py tela-image:scripts/tela_image.py \
              tela-video:scripts/tela_video.py tela-module:scripts/tela_modules.py; do
    script="${name#*:}"; name="${name%%:*}"
    tmp="$HELA3_BASE/bin/.$name.$$"
    cat > "$tmp" <<EOF
#!/usr/bin/env bash
. "$HELA3_BASE/current/autodl/remote/env.sh"
exec "\$HELA3_PYTHON" "\$HELA3_RELEASE/$script" "\$@"
EOF
    chmod 755 "$tmp"; mv -f "$tmp" "$HELA3_BASE/bin/$name"
  done
}

point_current() { # atomic symlink switch
  ln -s "releases/$1" "$HELA3_BASE/.current.$$"
  mv -T "$HELA3_BASE/.current.$$" "$HELA3_BASE/current"
}

preflight() { # start this release's WebUI on a spare port with throwaway state
  "$HELA3_PYTHON" - "$HELA3_RELEASE" <<'PY' || return 1
import pathlib, sys
for p in sorted(pathlib.Path(sys.argv[1]).rglob("*.py")):
    compile(p.read_bytes(), str(p), "exec")
PY
  local tmp port pid ok=1
  tmp="$(mktemp -d)" || return 1
  port="$("$HELA3_PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
  TELA_WEBUI_PORT="$port" TELA_WEBUI_STATE="$tmp/state" TELA_OUTPUT_DIR="$tmp/out" \
    "$HELA3_PYTHON" "$HELA3_RELEASE/scripts/webui.py" >"$tmp/log" 2>&1 9>&- &
  pid=$!
  for _ in $(seq 1 30); do if webui_ok "$port"; then ok=0; break; fi; sleep 0.5; done
  kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true
  if [ "$ok" -ne 0 ]; then tail -20 "$tmp/log" >&2; fi
  rm -rf "${tmp:?}"
  return "$ok"
}

activate() { # runs from the release being activated
  lock
  local new old
  new="$(basename "$HELA3_RELEASE")"
  old="$(release_name)"
  preflight || die "新版本 $new 自检没过，线上版本没有变"
  require_idle "deploy $new"
  stop_all
  write_wrappers
  point_current "$new"
  if start_all; then
    if [ "$old" != none ] && [ "$old" != "$new" ]; then echo "$old" > "$HELA3_BASE/config/previous"; fi
    prune_releases
    say "部署完成：$new（之前是 $old）"
    return 0
  fi
  say "新版本启动失败，正在回滚到 $old" >&2
  stop_all
  if [ "$old" = none ] || [ "$old" = "$new" ]; then die "没有可回滚的旧版本，请看 $LOGS/webui.log"; fi
  point_current "$old"
  exec 9>&-
  bash "$HELA3_BASE/current/autodl/remote/ctl.sh" start || die "回滚后也没能启动，请看 $LOGS/webui.log"
  die "已回滚到 $old，新版本 $new 没有上线"
}

prune_releases() {
  local keep_prev name
  keep_prev="$(cat "$HELA3_BASE/config/previous" 2>/dev/null || true)"
  # shellcheck disable=SC2012  # names are git commit ids
  ls -1t "$HELA3_BASE/releases" | tail -n +$((KEEP_RELEASES + 1)) | while read -r name; do
    if [ "$name" = "$(release_name)" ] || [ "$name" = "$keep_prev" ]; then continue; fi
    rm -rf "${HELA3_BASE:?}/releases/${name:?}"
  done
}

rollback() {
  local target="${1:-$(cat "$HELA3_BASE/config/previous" 2>/dev/null || true)}" match
  [ -n "$target" ] || die "没有上一个版本可回滚"
  [[ "$target" =~ ^[0-9a-f]{6,40}$ ]] || die "版本号应是 git commit：$target"
  match="$(find "$HELA3_BASE/releases" -maxdepth 1 -type d -name "$target*" -printf '%f\n')"
  [ "$(printf '%s\n' "$match" | grep -c .)" -eq 1 ] || die "服务器上找不到唯一的版本 $target；已有：$(ls "$HELA3_BASE/releases")"
  exec bash "$HELA3_BASE/releases/$match/autodl/remote/ctl.sh" activate
}

# ---------------------------------------------------------------- one-time setup
# GitHub is unusable from AutoDL (and its network_turbo proxy was discontinued), so the local CLI
# downloads what setup needs from there, checks it and uploads it to this directory first.
ARTIFACTS="$HELA3_BASE/cache/artifacts"

driver_cuda() { # nvidia-smi cannot run in no-GPU mode; the kernel driver's version is still readable
  local v major
  v="$({ nvidia-smi 2>/dev/null || true; } | sed -nE 's/.*CUDA (UMD )?Version:[[:space:]]*([0-9]+\.[0-9]+).*/\2/p' | head -n1)"
  if [ -z "$v" ]; then
    major="$(sed -nE '1s/.*[^0-9.]([0-9]{3})\.[0-9.]+ .*/\1/p' "${HELA3_NVRM:-/proc/driver/nvidia/version}" 2>/dev/null || true)"
    if [ "${major:-0}" -ge 580 ]; then v=13.0; elif [ "${major:-0}" -ge 570 ]; then v=12.8; fi
  fi
  printf '%s' "$v"
}

engine_variant() { local cuda; cuda="$(driver_cuda)"; if [ -n "$cuda" ] && [ "${cuda%%.*}" -ge 13 ]; then echo cu134; else echo cu128; fi; }

engine_ready() { # variant
  [ -x "$TELA_BIN" ] && [ "$(cat "$HELA3_BASE/engine/variant" 2>/dev/null)" = "$1" ] \
    && [[ "$("$TELA_BIN" --version 2>/dev/null)" == *"$(engine_version)"* ]]
}

VHS_DIR="$COMFYUI_DIR/custom_nodes/ComfyUI-VideoHelperSuite"
at_commit() { [ "$(git -C "$1" rev-parse HEAD 2>/dev/null || true)" = "$2" ]; }

needs() { # [--with-motion]: what the local CLI has to fetch from GitHub, one per line
  local variant; variant="$(engine_variant)"
  engine_ready "$variant" || echo "tela $variant v$(engine_version)"
  if [ "${1:-}" = --with-motion ]; then
    at_commit "$COMFYUI_DIR" "$COMFYUI_COMMIT" || echo "git comfyui https://github.com/comfyanonymous/ComfyUI.git $COMFYUI_COMMIT"
    at_commit "$VHS_DIR" "$VHS_COMMIT" || echo "git vhs https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git $VHS_COMMIT"
  fi
}

checkout_artifact() { # name commit dir
  local src="$ARTIFACTS/$1.git"
  if at_commit "$3" "$2"; then return 0; fi
  [ -d "$src" ] || die "缺少 $1 源码；请在自己电脑上执行 hela3-autodl setup --with-motion，由它下载后传上来"
  mkdir -p "$3"
  git -C "$3" init -q
  git -C "$3" fetch -q --depth 1 "file://$src" "$2"
  git -C "$3" checkout -q --detach FETCH_HEAD
}

setup() {
  lock
  local with_motion=0 a cuda pip_index conda_channel
  for a in "$@"; do case "$a" in --with-motion) with_motion=1 ;; *) die "未知参数 $a" ;; esac; done
  pip_index="${HELA3_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  conda_channel="${HELA3_CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
  export PIP_NO_CACHE_DIR=1

  # ffmpeg: tela_motion.py needs -fps_mode (5.1+, Ubuntu 22.04 has 4.4). libegl / libgles: mediapipe.
  # From conda-forge because the data disk survives an image change and apt packages do not.
  say "[1/5] ffmpeg 和图形库"
  if [ -x "$HELA3_BASE/tools/bin/ffmpeg" ] && [ -e "$HELA3_BASE/lib/libGLdispatch.so.0" ]; then say "  已安装"
  else
    local conda lib; conda="$(dirname "$HELA3_PYTHON")/conda"
    [ -x "$conda" ] || die "找不到 conda（$conda）；请用带 Miniconda 的 AutoDL 官方镜像"
    export CONDA_PKGS_DIRS="$HELA3_BASE/cache/conda-pkgs"
    "$conda" create -y -q -p "$HELA3_BASE/tools" --override-channels -c "$conda_channel" \
      'ffmpeg=7.*' libegl libgles >"$LOGS/setup-tools.log" 2>&1 \
      || { tail -20 "$LOGS/setup-tools.log" >&2; die "ffmpeg 安装失败"; }
    "$conda" clean -ayq >/dev/null 2>&1 || true # ~1.8 GB
    # Expose only these libraries, not conda's whole lib directory, to the other programs.
    mkdir -p "$HELA3_BASE/lib"
    for lib in libEGL.so.1 libGLESv2.so.2 libGLdispatch.so.0; do
      ln -sfn "../tools/lib/$lib" "$HELA3_BASE/lib/$lib"
    done
  fi

  say "[2/5] Tela 引擎"
  local variant asset; variant="$(engine_variant)"; cuda="$(driver_cuda)"
  say "  驱动 CUDA ${cuda:-未知，用兼容性更好的 cu128} -> $variant"
  if engine_ready "$variant"; then say "  已安装"
  else
    asset="$ARTIFACTS/tela-linux-x86_64-$variant.tar.gz"
    [ -f "$asset" ] || die "缺少引擎安装包；请在自己电脑上执行 hela3-autodl setup，由它下载后传上来"
    bash "$HELA3_RELEASE/scripts/install_tela.sh" --cuda "$variant" --version "v$(engine_version)" \
      --install-dir "$HELA3_BASE/engine" --archive "$asset" --force
    echo "$variant" > "$HELA3_BASE/engine/variant"
  fi

  say "[3/5] 遮罩用的 Python 环境"
  local mask_check='import cv2, scipy, PIL, numpy as np, mediapipe as mp
cv2.CascadeClassifier
mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((8, 8, 3), np.uint8))'
  if "$TELA_MASK_PYTHON" -c "$mask_check" >/dev/null 2>&1; then say "  已安装"
  else
    "$HELA3_PYTHON" -m venv "$HELA3_BASE/venv-mask"
    "$TELA_MASK_PYTHON" -m pip install -q --disable-pip-version-check -i "$pip_index" \
      -r "$HELA3_RELEASE/requirements-mask.txt"
    # mediapipe pulls in the desktop OpenCV, which needs libGL; server images do not have it. The
    # variants share one cv2 directory, so remove all of them and install the headless contrib build
    # (face_mask.py needs CascadeClassifier, which OpenCV 5 moved to contrib).
    "$TELA_MASK_PYTHON" -m pip uninstall -q -y opencv-contrib-python opencv-python opencv-python-headless 2>/dev/null
    "$TELA_MASK_PYTHON" -m pip install -q --disable-pip-version-check -i "$pip_index" \
      'opencv-contrib-python-headless>=4.8'
    "$TELA_MASK_PYTHON" -c "$mask_check" || die "mediapipe / opencv 装好后导入失败"
  fi

  say "[4/5] 动作迁移用的 ComfyUI"
  if [ "$with_motion" -eq 1 ]; then setup_comfyui "$pip_index"
  else say "  跳过（旧的骨架方案才需要，要装请加 --with-motion）"; fi

  say "[5/5] 自动扩写提示词用的语言模型"
  setup_llm "$conda_channel"
  rm -rf "${ARTIFACTS:?}"
  say "安装完成"
}

setup_llm() { # conda_channel. Ollama from conda-forge (GitHub is unusable here), the model from Ollama's registry
  local model="${HELA3_LLM_MODEL:-ornith-1.5:9b}" i
  # The cuda_129 build: the cuda_134 one needs a newer driver than AutoDL has ("unsupported toolchain").
  if [ ! -x "$LLM_DIR/env/bin/ollama" ]; then
    export CONDA_PKGS_DIRS="$HELA3_BASE/cache/conda-pkgs"
    "$(dirname "$HELA3_PYTHON")/conda" create -y -q -p "$LLM_DIR/env" --override-channels -c "$1" 'ollama>=0.40.26=cuda_129*' \
      >"$LOGS/setup-llm.log" 2>&1 || { tail -20 "$LOGS/setup-llm.log" >&2; say "  Ollama 没装上；不影响使用，提示词会改用内置模板"; return; }
    "$(dirname "$HELA3_PYTHON")/conda" clean -ayq >/dev/null 2>&1 || true
  fi
  start_llm
  for i in $(seq 1 20); do curl -sf -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 0.5; done
  if OLLAMA_HOST=127.0.0.1:11434 "$LLM_DIR/env/bin/ollama" list | grep -qF "$model"; then say "  已安装"; return; fi
  say "  下载 $model（约 6.6 GB，断了会接着下）"
  if fetch_ollama_model "$model" >>"$LOGS/setup-llm.log" 2>&1; then say "  已安装 $model"
  else say "  $model 没下载下来；不影响使用，提示词会改用内置模板。可以重新执行 setup"; fi
}

fetch_ollama_model() { # name:tag. curl instead of `ollama pull`, which gives up on this line's dropped connections
  local name="${1%%:*}" tag="${1#*:}" dir="$LLM_DIR/models" url manifest digest file i
  url="https://registry.ollama.ai/v2/library/$name"; manifest="$dir/manifests/registry.ollama.ai/library/$name/$tag"
  mkdir -p "$dir/blobs" "$(dirname "$manifest")"
  for i in $(seq 1 60); do curl -sf -m 10 -o "$manifest.part" "$url/manifests/$tag" && break; sleep 2; done
  for digest in $("$HELA3_PYTHON" -c 'import json, sys; m = json.load(open(sys.argv[1])); print(*[x["digest"] for x in [m["config"], *m["layers"]]])' "$manifest.part"); do
    file="$dir/blobs/${digest/:/-}"
    if [ -f "$file" ]; then continue; fi
    for i in $(seq 1 200); do
      curl -sSL --fail -C - --connect-timeout 8 --speed-time 20 --speed-limit 50000 -o "$file.part" "$url/blobs/$digest" && break; sleep 2
    done
    echo "${digest#*:}  $file.part" | sha256sum -c --quiet || { rm -f "$file.part"; return 1; }
    mv "$file.part" "$file"
  done
  mv "$manifest.part" "$manifest" # last, so that a listed model is always complete
}

engine_version() { # manifest.json pin, or HELA3_TELA_VERSION from config/local.env; no leading v
  if [ -n "${HELA3_TELA_VERSION:-}" ]; then echo "${HELA3_TELA_VERSION#v}"; return; fi
  "$HELA3_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["tela"]["version"].lstrip("v"))' \
    "$HELA3_RELEASE/manifest.json"
}

COMFYUI_COMMIT=426f5eea52a7ece1dd599fff4cb6cd1f352ddd24 # v0.43.0, the version Hela3 is tested with
VHS_COMMIT=4d907bee61e92c2e65af3bd6383a4e4d356126d1

setup_comfyui() {
  local py="$COMFYUI_DIR/.venv/bin/python"
  command -v git >/dev/null || die "需要 git"
  checkout_artifact comfyui "$COMFYUI_COMMIT" "$COMFYUI_DIR"
  checkout_artifact vhs "$VHS_COMMIT" "$VHS_DIR"
  mkdir -p "$COMFYUI_DIR/custom_nodes/h3_tools"
  cp -a "$HELA3_RELEASE/comfyui/h3_tools/." "$COMFYUI_DIR/custom_nodes/h3_tools/"
  # Reuse the image's CUDA 12.8 PyTorch instead of downloading another 3 GB copy.
  [ -x "$py" ] || "$HELA3_PYTHON" -m venv --system-site-packages "$COMFYUI_DIR/.venv"
  "$py" -c 'import torch, torchvision; assert tuple(map(int, torch.version.cuda.split("."))) >= (12, 8)' \
    || die "镜像里没有 CUDA 12.8 以上的 PyTorch；请换成 PyTorch 2.7 / 2.8 + CUDA 12.8 的镜像"
  # The example workflows are 536 MB, only shown in ComfyUI's own page (it starts without them), and
  # the Tsinghua mirror does not carry all of their packages.
  "$py" -m pip install -q --disable-pip-version-check -i "$1" \
    -r <(grep -v '^comfyui-workflow-templates' "$COMFYUI_DIR/requirements.txt") -r "$VHS_DIR/requirements.txt"
}

# ---------------------------------------------------------------- models
# hf-mirror is slow (1-3 MB/s) and more connections do not help, so files that ModelScope also has
# come from there at the same time. Both are checked against the SHA-256 in manifest.json.
fetch_models() { # ids: runs in the background, resumes partial files
  local ids="$1" ms rest pass
  local dl=("$HELA3_PYTHON" "$HELA3_RELEASE/download_models.py" --no-engine)
  ms="$("$HELA3_PYTHON" - "$HELA3_RELEASE/manifest.json" "$ids" <<'PY'
import json, sys
want = sys.argv[2].split(",")
print(",".join(e["id"] for e in json.load(open(sys.argv[1]))["models"] if e["id"] in want and e.get("modelscope")))
PY
)"
  rest="$(comm -23 <(tr , '\n' <<<"$ids" | sort) <(tr , '\n' <<<"$ms" | sort) | paste -sd,)"
  export HF_ENDPOINT="${HELA3_HF_ENDPOINT:-https://hf-mirror.com}"
  for pass in $(seq 1 30); do
    if [ -n "$ms" ]; then "${dl[@]}" --id "$ms" --yes --hf-endpoint modelscope & fi
    if [ -n "$rest" ]; then "${dl[@]}" --id "$rest" --yes >"$LOGS/models-mirror.log" 2>&1 & fi
    wait
    if "${dl[@]}" --id "$ids" --check; then echo "全部下载完成"; return 0; fi
    # Anything ModelScope could not deliver is retried from hf-mirror.
    if [ "$pass" -ge 3 ]; then rest="$ids"; ms=""; fi
    sleep 20
  done
  echo "还有文件没下完，请重新执行 models"; return 1
}

model_ids() { # sets... -> comma separated manifest ids
  local set ids=""
  for set in "$@"; do
    case "$set" in
      video) ids+=" $HELA3_MODELS_VIDEO" ;;
      image) ids+=" $HELA3_MODELS_IMAGE" ;;
      motion) ids+=" $HELA3_MODELS_MOTION" ;;
      twopass) ids+=" $HELA3_MODELS_TWOPASS" ;;
      upscale) ids+=" $HELA3_MODELS_UPSCALE" ;;
      lab) ids+=" $HELA3_MODELS_LAB" ;;
      *) die "未知模型组 $set（可选 video image motion twopass upscale lab）" ;;
    esac
  done
  # shellcheck disable=SC2086
  printf '%s\n' $ids | sort -u | paste -sd,
}

models() { # [--check|--dry-run] sets...
  local mode="" sets=() a ids
  for a in "$@"; do case "$a" in --check | --dry-run) mode="$a" ;; *) sets+=("$a") ;; esac; done
  [ "${#sets[@]}" -gt 0 ] || sets=(video upscale image)
  ids="$(model_ids "${sets[@]}")"
  local dl=("$HELA3_PYTHON" "$HELA3_RELEASE/download_models.py" --id "$ids" --no-engine)
  if [ -n "$mode" ]; then "${dl[@]}" "$mode"; return; fi

  lock
  local need free
  need="$("$HELA3_PYTHON" - "$HELA3_RELEASE" "$ids" <<'PY'
import os, pathlib, sys
sys.path.insert(0, sys.argv[1])
import download_models as d
roots = {"tela": pathlib.Path(os.environ["TELA_MODELS"]), "comfyui": pathlib.Path(os.environ["COMFYUI_MODELS"])}
total = 0
for e in d.load_manifest()["models"]:
    if e["id"] in sys.argv[2].split(","):
        state, have, _ = d.status_of(e, d.entry_dest(e, roots))
        total += 0 if state == "present" else e["size"] - (have if state == "partial" else 0)
print(total)
PY
)"
  free="$(df -B1 --output=avail "$HELA3_BASE" | tail -1 | tr -d ' ')"
  say "还要下载 $((need / 1000000000)) GB，数据盘剩余 $((free / 1000000000)) GB"
  [ "$need" -gt 0 ] || { say "模型已齐"; return; }
  # 5 GB headroom for outputs and temp files
  [ "$free" -ge $((need + 5000000000)) ] || die "数据盘放不下，请先在 AutoDL 控制台扩容数据盘（会单独计费），或只下载部分模型组"
  say "在后台从 ModelScope 和 hf-mirror 同时下载，断线不影响；看进度：hela3-autodl models --check"
  # fd 9 stays open in the child, so the lock is held until the download ends
  setsid nohup bash "$HERE/ctl.sh" models-run "$ids" >"$LOGS/models.log" 2>&1 </dev/null &
}

# ---------------------------------------------------------------- info
report() {
  local cuda mem
  say "GPU:       $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo '无（无卡模式）')"
  cuda="$(driver_cuda)"
  say "驱动 CUDA: ${cuda:-无}（Tela 需要 12.8 以上）"
  say "系统:      $(. /etc/os-release; echo "$PRETTY_NAME")，$(getconf GNU_LIBC_VERSION)（Tela 需要 glibc 2.35 以上）"
  say "Python:    $("$HELA3_PYTHON" --version 2>&1)，PyTorch $("$HELA3_PYTHON" -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 无)"
  say "CPU 配额:  $(awk '{ if ($1 == "max") print "不限"; else printf "%.1f 核", $1 / $2 }' /sys/fs/cgroup/cpu.max 2>/dev/null || nproc)"
  mem="$(cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo max)"
  say "内存上限:  $([[ "$mem" =~ ^[0-9]+$ ]] && echo "$((mem / 1073741824)) GiB" || awk '/MemTotal/ {printf "%d GiB（整机）", $2 / 1048576}' /proc/meminfo)"
  { df -h / "$HELA3_BASE" /root/autodl-fs 2>/dev/null || true; } | awk '!seen[$6]++'
  say "ffmpeg:    $({ ffmpeg -version 2>/dev/null || echo 无; } | head -1 | cut -c1-60)"
}

status() {
  local why
  say "版本:     $(release_name)   上一个: $(cat "$HELA3_BASE/config/previous" 2>/dev/null || echo 无)   配置档: $HELA3_PROFILE"
  if webui_ok; then say "WebUI:    运行中"; else say "WebUI:    没在运行"; fi
  say "引擎:     $("$TELA_BIN" --version 2>/dev/null || echo 未安装) $(cat "$HELA3_BASE/engine/variant" 2>/dev/null || true)"
  say "GPU:      $(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || echo '无（无卡模式）')"
  say "自动配置: $("$HELA3_PYTHON" "$HELA3_RELEASE/scripts/hw_profile.py")"
  if pid_alive idle; then say "空闲关机: ${HELA3_IDLE_SHUTDOWN_MINUTES} 分钟"; else say "空闲关机: 关闭"; fi
  why="$("$HELA3_PYTHON" "$HERE/busy.py" || true)"
  say "任务:     ${why:-空闲}"
  df -h "$HELA3_BASE" | tail -1 | awk '{print "数据盘:   已用 "$3" / "$2"，剩 "$4}'
}

set_local() { # KEY VALUE in config/local.env
  local f="$HELA3_BASE/config/local.env" tmp
  tmp="$(mktemp)"
  { grep -v "^export $1=" "$f" 2>/dev/null || true; echo "export $1=$2"; } > "$tmp"
  mv "$tmp" "$f"
}

idle() {
  local n="${1:-}"
  case "$n" in
    off) n=0 ;;
    '' | *[!0-9]*) die "用法：idle <分钟>|off" ;;
  esac
  if [ "$n" -ne 0 ]; then
    [ "$n" -ge 5 ] || die "至少 5 分钟"
    [ -x "${HELA3_SHUTDOWN_CMD:-/usr/bin/shutdown}" ] || die "找不到 /usr/bin/shutdown，这个环境不能自动关机"
  fi
  set_local HELA3_IDLE_SHUTDOWN_MINUTES "$n"
  export HELA3_IDLE_SHUTDOWN_MINUTES="$n"
  start_idle
  if [ "$n" -eq 0 ]; then say "空闲自动关机已关闭"; fi
}

keep() {
  [[ "${1:-}" =~ ^([0-9]+)([mh])$ ]] || die "用法：keep 90m | keep 3h"
  local secs=$((BASH_REMATCH[1] * 60))
  if [ "${BASH_REMATCH[2]}" = h ]; then secs=$((secs * 60)); fi
  echo $(($(date +%s) + secs)) > "$RUN/keep-until"
  say "$1 内不会自动关机"
}

poweroff_now() {
  lock
  require_idle poweroff
  sync
  "${HELA3_SHUTDOWN_CMD:-/usr/bin/shutdown}" || { undrain; die "关机命令执行失败，请到 AutoDL 控制台关机"; }
  # Still up two minutes later: accept jobs again instead of refusing them forever.
  setsid nohup bash -c 'sleep 120; rm -f "${1:?}"' _ "$DRAIN" >/dev/null 2>&1 </dev/null 9>&- &
  say "已执行关机。请在 AutoDL 控制台确认实例显示「已关机」。"
}

cmd="${1:-status}"; [ $# -eq 0 ] || shift
case "$cmd" in
  activate) activate ;;
  rollback) rollback "$@" ;;
  start) lock; start_all ;;
  stop) lock; require_idle stop; stop_all; undrain; say "已停止" ;;
  restart) lock; require_idle restart; stop_all; start_all ;;
  setup) setup "$@" ;;
  needs) needs "$@" ;;
  models) models "$@" ;;
  models-run) fetch_models "$1" ;; # internal, started by models
  report) report ;;
  status) status ;;
  idle) idle "$@" ;;
  keep) keep "$@" ;;
  poweroff) poweroff_now ;;
  logs)
    case "${1:-webui}" in webui | comfyui | models | idle | llm) ;; *) die "日志：webui comfyui models idle llm" ;; esac
    if [ "${1:-}" = models ]; then tail -c 300 "$LOGS/models-mirror.log" 2>/dev/null | tr '\r' '\n' | tail -n 3; fi
    tail -c 6000 "$LOGS/${1:-webui}.log" | tr '\r' '\n' | tail -n 60 ;;
  exec) exec "$@" ;; # run a command inside the Hela3 environment
  *) die "未知命令 $cmd" ;;
esac
