# Halpe200 / RTMPose NCNN validation

本目录用于构建确定性的 Halpe Val 200 人体实例子集，在本机/WSL 验证
RTMPose Halpe26 ONNX 与 NCNN FP32 的输出一致性，并在飞腾 E2000Q 的
CPU2、CPU3 上执行 ONNX Runtime / PhyGCC NCNN 端到端速度对比。

## 固定模型接口

- 输入：`input`, NCHW FP32 `1×3×256×192`
- 输出：`simcc_x` `1×26×384`
- 输出：`simcc_y` `1×26×512`
- SimCC split ratio：`2.0`

## 目录

```text
pose_test/
├── cache/                    # 官方原始标注缓存（不提交）
├── data/halpe200/            # 200实例精简集与命中图片
├── inputs/                   # 共享NCHW FP32张量
├── models/                   # ONNX/NCNN模型与转换日志
├── reports/                  # 完整性及一致性报告
├── download_sources.py
├── build_halpe200.py
├── prepare_inputs.py
├── compare_ort_ncnn.py
├── benchmark_pose_e2e_board.py
├── rtmpose_ncnn_bridge.cpp
├── build_rtmpose_ncnn_bridge_board.sh
├── summarize_pose_e2e_results.py
└── convert_rtmpose_wsl.sh
```

## 执行顺序

在 WSL 的 PNNX 虚拟环境中运行：

```bash
POSE_TEST=/mnt/d/竞赛/jichuangsai/python_version/tools/pose_test
PY=/home/phytium/ncnn_work/.venv-pnnx/bin/python

$PY "$POSE_TEST/download_sources.py"
$PY "$POSE_TEST/build_halpe200.py"
$PY "$POSE_TEST/prepare_inputs.py"
bash "$POSE_TEST/convert_rtmpose_wsl.sh"
$PY "$POSE_TEST/compare_ort_ncnn.py"
```

所有来源、选择清单、模型和报告均保存 SHA-256。Halpe 验证标注来自官方
Google Drive 文件，图片逐张来自 COCO 官方 `val2017` 端点。

## 飞腾板端端到端结果

测速范围为 JPEG 解码、Halpe 标注框仿射裁剪与归一化、模型推理、SimCC
解码和原图坐标映射。两个后端共用同一个 Python 预后处理实现，固定 CPU2、
CPU3 和 2 个推理线程。每个后端执行 3 轮，每轮 10 次预热和 600 次计时。

正式报告位于 `reports/board_e2e/pose_e2e_comparison.md`；原始轮次 JSON 与
汇总 JSON 保存在同一目录。
