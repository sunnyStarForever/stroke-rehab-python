# Python 模型部署

Python 应用层现在负责检测与姿态模型的加载、Execution Provider 选择、预处理和后处理。原生 `_core` 不再决定模型配置；它只作为相机、深度投影或可选 native 推理适配器。

## 模型资产

生产默认模型资产包括：

```text
models/ncnn/distill_v8n_fp32.ncnn.param
models/ncnn/distill_v8n_fp32.ncnn.bin
models/ncnn/rtmpose_halpe26_fp32.ncnn.param
models/ncnn/rtmpose_halpe26_fp32.ncnn.bin
stroke-rehab/including/rtmpose-t/end2end.onnx
stroke-rehab/including/rtmpose-t/pipeline.json
stroke-rehab/including/rtmpose-t/detail.json
stroke-rehab/including/rtmpose-t/deploy.json
```

RTMPose ONNX 文件用于显式 ORT 回退。可以通过 `PipelineConfig.pose` 的以下字段覆盖路径：

- `detector_model_path`
- `model_path`
- `pipeline_json_path`
- `detail_json_path`
- `deploy_json_path`
- `pose_ncnn_param_path`
- `pose_ncnn_bin_path`
- `pose_ncnn_library_path`

相对路径会依次相对 `python_version` 和仓库根目录解析。

## 后端配置

`configs/device.yaml` 中的 `pose` 段控制部署：

```yaml
pose:
  inference_backend: "python"       # python / native / auto
  detector_backend: "ncnn"
  pose_backend: "ncnn"              # ncnn / ort，生产默认ncnn
  pose_ncnn_param_path: "models/ncnn/rtmpose_halpe26_fp32.ncnn.param"
  pose_ncnn_bin_path: "models/ncnn/rtmpose_halpe26_fp32.ncnn.bin"
  pose_ncnn_library_path: "rehab_engine/libstroke_rtmpose_ncnn.so"
  pose_ncnn_threads: 2
  onnx_execution_provider: "auto"   # 或 CPUExecutionProvider 等准确名称
  onnx_intra_op_threads: 1
  onnx_inter_op_threads: 1
```

- `python`：由Python管理检测和姿态模型生命周期，是当前主框架的正式配置。
- `native`：使用 `_core` 中原有 C++ ONNX Runtime 实现。
- `auto`：保留兼容名称；显式姿态后端初始化失败时不会静默转入其他后端。

`pose_backend=ncnn` 使用 PhyGCC NCNN；`pose_backend=ort` 显式使用
`end2end.onnx`。NCNN初始化失败时不会自动创建ORT会话。

环境变量 `STROKE_POSE_BACKEND`、`STROKE_POSE_NCNN_PARAM`、
`STROKE_POSE_NCNN_BIN`、`STROKE_POSE_NCNN_LIBRARY`、
`STROKE_INFERENCE_BACKEND` 和 `STROKE_ONNX_PROVIDER` 可覆盖 YAML。

## 安装和验证

Windows/Linux 开发环境：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux: source .venv/bin/activate
pip install -r requirements.txt
./build_ncnn_bridge.sh               # 飞腾板：构建检测和姿态桥接
python verify_models.py
python test_inference.py
```

`verify_models.py` 会实际加载配置指定的人员检测和RTMPose后端，打印结构化运行状态，
并执行一帧YOLO与RTMPose推理。

## 目标 Linux 板

生产启动固定使用CPU2、CPU3和两个推理线程。候选版本必须分别执行：

```bash
STROKE_POSE_BACKEND=ncnn ./.venv/bin/python verify_runtime.py --models --json
STROKE_POSE_BACKEND=ort  ./.venv/bin/python verify_runtime.py --models --json
```

正式启动器采用线程角色隔离：Qt/UI、相机采集与同步、评分和录像继承
CPU0；`pipeline-worker` 在首次推理前仅将自身绑定到CPU2、CPU3。
CPU1保留给小核肌电处理，Linux应用不得将任何线程绑定到CPU1。
两个NCNN桥接还会把OpenMP主推理线程固定到CPU2、第二线程固定到CPU3，
避免libgomp继承CPU0后把模型线程错误放回控制核。
因此禁止再用 `taskset -c 2,3` 包住整个Python进程；必须通过
`./run_board.sh` 启动。

为避免CPU0上的视频编码拖慢相机和推理，训练页默认关闭MP4录像，仅保存骨架、
评分和报告所需数据。操作人员可在开始训练前勾选“录制MP4（会降低性能）”；
本次训练开始后选项锁定，未勾选时不会创建编码线程、视频队列或 `rgb.mp4`。

第一条必须报告 `ncnn-phygcc-fp32`、输入 `(1,3,256,192)`、输出
`(1,26,384)` 与 `(1,26,512)`、线程数2和亲和集合 `[2,3]`。第二条是显式
ORT回退验证，不得通过删除NCNN资产来触发。

模型更新时必须重新运行 `verify_models.py`，因为脚本同时验证固定的 YOLO IO、RTMPose `input/simcc_x/simcc_y` 合同和 Halpe26 输出规模。

板端切换前必须完整备份当前 `python_version`，在独立候选目录构建桥接并运行
测试。候选失败时不得覆盖正式目录；切换后可通过 `STROKE_POSE_BACKEND=ort`
恢复ONNX姿态后端。
