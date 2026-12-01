# 服务器训练三条件 Utonia Tiny

从服务器的空 `datasets/` 开始生成数据，使用官方 Utonia Tiny 权重初始化编码器，随机初始化 Adapter、FiLM 和 CostHead，联合微调 50 轮。训练的首要目标是减少 Entry 在线推理每份快照的编码调用。

| 项目 | 本次设置 |
| --- | --- |
| 编码窗口 | `[8, 8, 7] m`，每个有效窗口整窗编码一次 |
| 监督和在线输出 | 中央 `[6, 6, 5] m`，向六个方向各留 `1 m` 上下文 |
| 条件顺序 | `clearance_min`、`slope_max`、`step_max`，FiLM 输入三维 |
| 条件范围 | `[0.20, 1.00] m`、`[0.18, 0.70] rad`、`[0.08, 0.55] m` |
| 编码器 | `utonia_tiny`，486 通道，BF16 编码，参数全量参与优化 |
| 几何输入 | 建筑 Mesh 按最大 3 cm 间距采样得到的 PCD，训练取 5 cm 体素代表点 |
| 标签 | 原生 Tomogram 支撑点代价。仅中央查询点参与监督，Tomogram 查询只用于读取点云特征 |
| 训练批次 | 单 GPU，每次前向一个窗口，累计两窗梯度再更新 |

在线的「一次」指 Entry 提交给 worker 的一份非空快照。整栋建筑的离线评估按窗口逐个处理。

## 1. 准备服务器环境

在服务器的 Pure3D_ws 根目录执行。同步当前源码时要包含 Tiny 训练入口 `utils/Traversability/training/local_tiny.py`、滚动窗口实现 `utils/Traversability/data/rolling_window.py`、仓库内的 PointTransformerV3 和 VST 教师源码。Git 拉取后用 `git submodule update --init -- utils/PointTransformerV3` 获取仓库锁定的编码器版本。服务器自行生成数据。

先用 `nvidia-smi` 检查驱动和空闲显存，用 `df -h . /tmp` 检查磁盘。已有环境通过下面的预检即可复用。新建环境时可用这组 CUDA 12.8 PyTorch 和 CUDA 12.x CuPy 参考配置。

```bash
export WORKSPACE="$(pwd -P)"
conda create -n pure3d-ptv3-server python=3.11 pip -y
conda run -n pure3d-ptv3-server python -m pip install \
  torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
conda run -n pure3d-ptv3-server python -m pip install \
  'numpy==1.26.4' scipy trimesh manifold3d networkx pyyaml \
  'opencv-python-headless==4.11.0.86' matplotlib pillow \
  alive-progress perlin-numpy rtree open3d
conda run -n pure3d-ptv3-server python -m pip install -e ./utils/PointTransformerV3

python3 -m venv "$WORKSPACE/.venvs/trav-geometry"
"$WORKSPACE/.venvs/trav-geometry/bin/python" -m pip install \
  'numpy==1.26.4' scipy trimesh manifold3d matplotlib pillow pyyaml \
  'opencv-python-headless==4.11.0.86' 'cupy-cuda12x==13.6.0'
```

每个新终端可重新加载以下环境，或在创建运行后直接加载对应的 `session.env`。服务器 GPU 编号按实际分配修改。

```bash
set -euo pipefail
export WORKSPACE="$(pwd -P)"
export PTV3_PY="$(conda run -n pure3d-ptv3-server python -c 'import sys; print(sys.executable)')"
export GEOMETRY_PY="$WORKSPACE/.venvs/trav-geometry/bin/python"
export PYTHONPATH="$WORKSPACE:$WORKSPACE/third_party_lib/vst_global_planner/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0 TZ=Asia/Shanghai MPLBACKEND=Agg
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export MPLCONFIGDIR="$WORKSPACE/datasets/cache/matplotlib"
export CUPY_CACHE_DIR="$WORKSPACE/datasets/cache/cupy"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$MPLCONFIGDIR" "$CUPY_CACHE_DIR"

test -x "$PTV3_PY"
test -x "$GEOMETRY_PY"
"$PTV3_PY" - <<'PY'
import torch
import point_transformer_v3 as ptv3
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.ones(32, device='cuda', dtype=torch.bfloat16).sum().item() == 32
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY
"$PTV3_PY" Simulator/geneator/generate_wfc_multifloor.py --help
"$GEOMETRY_PY" - <<'PY'
import cupy as cp
import trimesh
from vst_global_planner.conditioned_teacher import ConditionedTeacher
kernel = cp.ElementwiseKernel('float32 x', 'float32 y', 'y = x + 1', 'trav_env_probe')
assert float(kernel(cp.arange(16, dtype=cp.float32)).sum()) == 136
print('CuPy / NVRTC OK')
PY
"$PTV3_PY" -m pip check
"$GEOMETRY_PY" -m pip check
```

PyTorch 环境运行 WFC 和训练，几何环境运行 Mesh 采样及 CuPy 教师。通过 `CUDA_VISIBLE_DEVICES` 选择服务器上的物理 GPU，训练配置通过 `cuda:0` 访问该卡。GPU 探针验证基础环境，第一轮的大窗口反传验证实际显存和梯度。

## 2. 下载 Tiny 并生成服务器配置

`local_tiny init` 从 `HF_HOME` 下的 Hugging Face blob 路径读取预训练权重。离线服务器可提前把 Tiny 权重复制到下面的 blob 路径。联网服务器可直接运行同一段代码下载并检查 SHA256。

```bash
"$PTV3_PY" - <<'PY'
import hashlib
import os
from pathlib import Path
import shutil
import urllib.request

from utils.Traversability.training.local_tiny import TINY_SHA256

blob = Path(os.environ['HF_HOME']) / 'hub/models--Pointcept--Utonia/blobs' / TINY_SHA256
revision = '9457f025e36c7001ee962a542f0d27a5b600e1e7'
url = f'https://huggingface.co/Pointcept/Utonia/resolve/{revision}/utonia_tiny.pth'

def verified(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == TINY_SHA256

if not blob.is_file():
    blob.parent.mkdir(parents=True, exist_ok=True)
    partial = blob.with_suffix('.partial')
    with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as stream:
        shutil.copyfileobj(response, stream)
    assert verified(partial), f'Incorrect Tiny SHA256: {partial}'
    partial.replace(blob)
assert verified(blob), f'Incorrect Tiny SHA256: {blob}'
print(blob, TINY_SHA256)
PY
export HF_HUB_OFFLINE=1

export RUN_NAME="cost_tiny_rolling_3cond_e50_$(date +%Y%m%d-%H%M%S)_server"
export RUN_DIR="$WORKSPACE/runs/cost/$RUN_NAME"
export RUN_CONFIG="$RUN_DIR/requested_config.json"
export DATA_ROOT="$WORKSPACE/datasets/$RUN_NAME"
export DATA_ARCHIVE="$WORKSPACE/datasets/cost/$RUN_NAME"
export WEIGHT_DIR="$WORKSPACE/weights/cost/$RUN_NAME"
mkdir -p "$RUN_DIR"
test ! -e "$RUN_CONFIG"
"$PTV3_PY" -m utils.Traversability.training.local_tiny init --config "$RUN_CONFIG"
"$PTV3_PY" - <<'PY'
import json
import os
from pathlib import Path

path = Path(os.environ['RUN_CONFIG'])
config = json.loads(path.read_text())
config.update(
    generator_python=os.environ['PTV3_PY'],
    neural_python=os.environ['PTV3_PY'],
    geometry_python=os.environ['GEOMETRY_PY'],
)
assert config['architecture'] == 'full3d_tiny_rolling_3cond_v1'
assert config['window'] == {'mode': 'rolling_window', 'core_size_m': [6, 6, 5], 'context_m': 1}
assert config['condition_names'] == ['clearance_min', 'slope_max', 'step_max']
assert config['encoder']['name'] == 'utonia_tiny' and not config['encoder']['frozen']
assert (config['epochs'], config['stop_epoch']) == (100, 50)
assert all(Path(config[key]).is_file() for key in ('generator_config', 'teacher_config'))
temporary = path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
temporary.replace(path)
PY
for key in WORKSPACE PTV3_PY GEOMETRY_PY PYTHONPATH CUDA_VISIBLE_DEVICES TZ MPLBACKEND \
           OMP_NUM_THREADS OPENBLAS_NUM_THREADS MPLCONFIGDIR CUPY_CACHE_DIR HF_HOME \
           HF_HUB_OFFLINE RUN_NAME RUN_DIR RUN_CONFIG DATA_ROOT DATA_ARCHIVE WEIGHT_DIR; do
  printf 'export %s=%q\n' "$key" "${!key}"
done > "$RUN_DIR/session.env"
nvidia-smi > "$RUN_DIR/environment_gpu.txt"
"$PTV3_PY" -m pip freeze > "$RUN_DIR/environment_neural.txt"
"$GEOMETRY_PY" -m pip freeze > "$RUN_DIR/environment_geometry.txt"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git rev-parse HEAD > "$RUN_DIR/source_commit.txt"
  git status --short > "$RUN_DIR/source_status.txt"
fi
```

## 3. 从空目录生成数据并完成训练

建议在服务器持久终端里运行。固定验证场景使用 seed `2026120101`，固定测试场景使用 `2026120102`。训练使用 seed `2026120110` 至 `2026120129`，每 10 轮轮换四栋，共五批。每栋生成 58 组条件标签。教师关闭站立检查，三维 FiLM 中已经删除 `stand_ratio`。训练窗口允许重叠，验证或测试中每个查询点只归属一个窗口。

### 3.1 生成固定集

```bash
set -euo pipefail
"$GEOMETRY_PY" -u -m utils.Traversability.training.local_tiny prepare --config "$RUN_CONFIG" \
  2>&1 | tee -a "$RUN_DIR/fixed_data.log"
test -s "$DATA_ROOT/fixed_source/prepared/manifest.json"
```

该入口自动生成建筑 Mesh、采样 `terrain.pcd`、计算教师标签并划分滚动窗口。训练入口随后建立 5 cm 代表点与 Tomogram 查询的对应关系。训练场景和对应关系在各轮换批次开始时自动生成。磁盘缓存保存几何、标签和索引，编码特征在每次前向实时计算。

### 3.2 跑完第一轮并检查训练状态

```bash
"$PTV3_PY" -u -m utils.Traversability.training.full3d_finetune \
  --config "$RUN_CONFIG" --stop-after-epoch 1 2>&1 | tee -a "$RUN_DIR/train.log"
test -s "$WEIGHT_DIR/last.pt"
"$PTV3_PY" -m json.tool "$RUN_DIR/first_update.json"
```

第一轮开始前先跑初始化验证，然后生成第 0 批训练场景。第一个训练样本取该批次中点数最多的窗口。`first_update.json` 记录各模块梯度、最大参数变化、最大窗口点数和 CUDA 峰值显存。日志出现 `CONTROLLED CHECKPOINT STOP 1` 且 `last.pt` 非空，表示已到可恢复的轮末。

### 3.3 从第 2 轮跑到第 50 轮

```bash
# 新终端先 source 本次运行的 session.env，再 cd 到 "$WORKSPACE"。
set -euo pipefail
test -s "$WEIGHT_DIR/last.pt"
"$PTV3_PY" -u -m utils.Traversability.training.full3d_finetune \
  --config "$RUN_CONFIG" --resume 2>&1 | tee -a "$RUN_DIR/train.log"
```

恢复读取 `last.pt` 的模型、优化器和随机状态，从下一轮继续。编码器峰值学习率 `1e-5`，任务头 `1e-4`，使用 100 轮的 warmup + cosine 调度，实际在第 50 轮结束。每轮以固定验证集的综合分选取 `best.pt`。训练结束后分别用 `best.pt` 和初始 Tiny 加随机任务头评估固定测试集。

| 文件 | 查看内容 |
| --- | --- |
| `$RUN_DIR/progress.json` | 当前场景、GPU 对应构建或训练轮次、最近验证分数 |
| `$RUN_DIR/generation_00.log` 至 `generation_04.log` | 各批次的训练数据生成和映射 |
| `$RUN_DIR/history.json` | 每轮训练损失、耗时、显存和验证指标 |
| `$RUN_DIR/resume_verification.json` | 恢复轮次、优化器步数、已学习编码器和随机状态 |
| `$RUN_DIR/summary.json` | 最佳轮次、测试结果、初始模型测试结果 |
| `$RUN_DIR/training_verification.json` | 轮次和步数是否完整、编码器权重是否更新 |
| `$DATA_ARCHIVE/scene_archive/` | 已生成场景的归档及重建轮换池所需文件 |
| `$WEIGHT_DIR/{best,last}.pt` | 实际 checkpoint，运行目录下的同名文件是链接 |

`progress.json` 可能保留退出前的 `running` 状态，结合服务器任务状态和日志判断。如果进程在首轮写出完整 `last.pt` 前退出，先查 `train.log` 和对应批次日志，解决错误后重新执行 3.2。固定集和已经完成的数据生成阶段可复用。继续已保存的运行需要保留同一服务器上的 `$DATA_ROOT`、`$DATA_ARCHIVE`、`$RUN_DIR`、`$WEIGHT_DIR` 和官方预训练权重。

## 4. 验收服务器权重

以下检查以未参与选优的固定测试建筑为准。严格重载检查在 CPU 完成，测试指标来自训练结束时的 GPU 评估。

```bash
set -euo pipefail
"$PTV3_PY" - <<'PY' | tee "$RUN_DIR/checkpoint_verification.log"
import json
import os
from pathlib import Path

import torch
import point_transformer_v3 as ptv3
from utils.Traversability.models.sliced import SlicedCostHead

run = Path(os.environ['RUN_DIR'])
weights = Path(os.environ['WEIGHT_DIR'])
summary = json.loads((run / 'summary.json').read_text())
verification = json.loads((run / 'training_verification.json').read_text())
resume = json.loads((run / 'resume_verification.json').read_text())
assert summary['completed_epochs'] == verification['completed_epoch'] == 50
assert verification['expected_epochs_complete'] and verification['best_encoder_is_trained']
assert any(row['from_epoch'] == 1 and row['learned_encoder_restored']
           for row in resume['continuations'])
state = torch.load(weights / 'best.pt', map_location='cpu', weights_only=False)
cfg = state['config']
assert state['epoch'] == summary['selected_epoch'] and state['epoch'] > 0
assert state['architecture'] == 'full3d_tiny_rolling_3cond_v1'
assert state['conditions'] == ['clearance_min', 'slope_max', 'step_max']
assert state['encoder_trainable'] and not state['frozen_features_used']
assert cfg['window'] == {'mode': 'rolling_window', 'core_size_m': [6, 6, 5], 'context_m': 1}
assert cfg['encoder']['name'] == 'utonia_tiny' and cfg['encoder']['feature_channels'] == 486
encoder = ptv3.PointTransformerV3.from_preset(cfg['encoder']['name'])
encoder.load_state_dict(state['encoder'], strict=True)
head = SlicedCostHead(cfg)
head.load_state_dict(state['model'], strict=True)
assert head.conditioning == 'film' and head.condition_head[0].in_features == 3
for name in ('initial_test', 'test'):
    result = summary[name]
    keys = ('score', 'cost_mae_raw', 'parameter_response', 'false_pass_pct',
            'false_block_pct', 'false_pass_denominator', 'false_block_denominator')
    print(name, json.dumps({key: result[key] for key in keys}, ensure_ascii=False))
assert summary['test']['score'] < summary['initial_test']['score']
PY
(cd "$WEIGHT_DIR" && sha256sum best.pt last.pt) | tee "$RUN_DIR/checkpoint_sha256.txt"
```

将 `best.pt`、`requested_config.json`、`summary.json`、`training_verification.json` 和 `checkpoint_sha256.txt` 取回本机。`predictions/` 中的测试集点云使用 `[0.5, 0.6, 0.4]` 条件，可用于检查不同区域的代价分布。报告 15/50 阈值对应的误放行、误阻挡和各自分母。测试综合分低于初始化是模型质量验收，在线使用还需要通过下面的性能验收。

## 5. 回到 Entry 目标机器验证在线耗时

为回放另存一份 Entry YAML，按下面字段修改独立副本。`expected_epoch` 取 `summary.json` 的 `selected_epoch`，`network_python` 填目标机的网络环境解释器。这里的两个 `[6, 6, 5]` 都表示中心输出区，含上下文的编码范围是 `[8, 8, 7] m`。

```yaml
model: tiny
context_mode: rolling_window
box_size_m: [6.0, 6.0, 5.0]
core_size_m: [6.0, 6.0, 5.0]
context_m: 1.0
condition: [0.5, 0.4, 0.2]
models:
  tiny:
    checkpoint: /absolute/path/to/new/best.pt
    expected_epoch: 1  # 示例，替换为本次 selected_epoch
    expected_encoder: utonia_tiny
```

- 在目标机使用四份固定快照、同一新权重、同样的 KNN 和查询点，比较整窗和 `[6, 6, 3] m` 固定核心全量重算。每份、每种方式预热后测量 20 次。记录有效查询点数、编码点数、编码调用次数、每份的编码中位数和合并后的 worker 延迟 P95。验收要求整窗单次编码，四份快照的编码中位数以及合并后的 worker P95 均降低。
- 在独立 ROS 域使用 `python3 -m common.cost.local --config "$ENTRY_YAML" --output "$REPLAY_OUTPUT"` 启动 Entry，回放同一条点云和位姿输入。`ENTRY_YAML` 指向独立配置，`REPLAY_OUTPUT` 使用尚未创建的输出目录。固定两组回放的调度参数。记录至少 20 次有效 `/trav_cost` 发布，并用 `prediction_history.jsonl` 核对有效任务 `encoder_calls=1` 以及扫描到发布的 P50/P95。空快照单独统计。
- 核对固定测试集同一条件下的独立推理与训练导出，要求查询顺序一致、最大预测差异低于 `1e-5`。验收需要走相同的滚动坐标离散化及 BF16 编码。当前 `inference.full3d` 使用旧的 FP32 编码路径，不能直接承担这项等价性检查。

服务器训练入口会生成离线指标和 checkpoint。上面三项是在线上线前的独立验收，当前仓库的 `local_tiny verify` 子命令还缺少实现。
