# Stroke Rehab Python

基于 PyQt5、QFluentWidgets 和 C++ 扩展的卒中康复训练桌面应用。系统提供实时骨骼预览、课程状态管理、动作评分、肌电状态、训练记录和 HTML 会话报告。

RGB/Depth ndarray callback、归一化时间戳与目标板验收方法见
[`docs/rgb_depth_array_transport.md`](docs/rgb_depth_array_transport.md)。

## 飞腾 E2000Q 推理配置

生产配置的人员检测和 RTMPose 均使用 FP32 NCNN 模型，NCNN 静态库由
PhyGCC 编译。模型必须位于：

- `models/ncnn/distill_v8n_fp32.ncnn.param`
- `models/ncnn/distill_v8n_fp32.ncnn.bin`
- `models/ncnn/rtmpose_halpe26_fp32.ncnn.param`
- `models/ncnn/rtmpose_halpe26_fp32.ncnn.bin`

在板端项目目录构建桥接库：

```bash
./build_ncnn_bridge.sh
```

脚本默认链接已验证的
`/home/user/ncnn-20250503/build-e2000-phygcc-fp32/src/libncnn.a`，输出
`rehab_engine/libstroke_ncnn_detector.so` 和
`rehab_engine/libstroke_rtmpose_ncnn.so`。`run_board.sh` 让控制面继承CPU0，
原生桥接再把两个NCNN线程分别固定到CPU2、CPU3；CPU1保留给小核肌电，
Linux应用不使用。启动前可执行：

```bash
./.venv/bin/python verify_runtime.py --models --json
```

验证结果必须同时显示检测与姿态后端为 `ncnn-phygcc-fp32`、固定输入输出、
线程数 `2` 和实际亲和集合 `[2,3]`；任一条件不满足时禁止静默回退。

需要显式恢复 ONNX Runtime 姿态后端时执行：

```bash
STROKE_POSE_BACKEND=ort ./run_board.sh
```

该设置只切换 RTMPose；人员检测继续使用 PhyGCC NCNN。NCNN 初始化失败不会
自动触发 ORT，必须修复资产或显式设置 `pose_backend: ort`。

训练默认只保存骨架、评分和报告数据，不启动视频编码。需要保留现场视频时，
在开始训练前勾选“录制MP4（会降低性能）”；未勾选时不会创建 `rgb.mp4`，
也不会启动视频编码线程或向视频队列复制帧。

## 当前能力

- 上肢、下肢康复课程选择与持久化
- 训练前设备和保存目录检查
- 训练开始、暂停、继续、停止和自动完成状态机
- 非阻塞的 `STARTING / STOPPING` 生命周期，界面不会等待相机或评分进程
- 22 关节骨骼 CSV 强制录制，暂停期间不写入训练数据
- 实时骨骼帧送入 `ScoreBridge`，显示次数和五维动作质量
- STUB 模式仅合成骨骼演示数据；EMG 默认使用 CH579/BlueZ 单通道真实采集，未连接时不会生成模拟肌电，也不会阻断骨骼训练主流程
- 会话元数据、训练历史和始终可用的 HTML 摘要报告
- 相机、引擎、EMG 和保存环境诊断
- 真实模式强制 RGB/Depth 同步 30 FPS，并监测采集与显示帧率
- 普通训练视图和性能调试视图

> 会话摘要中的“有效关节比例”和“数据质量”描述采集完整度，不是临床诊断结果。

## 环境安装

推荐 Python 3.10 或更高版本：

```bash
python -m venv .venv
source .venv/bin/activate        # Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

Windows Miniforge 示例：

```powershell
conda create -n stroke-rehab python=3.10
conda activate stroke-rehab
pip install -r requirements.txt
```

## 启动

```bash
python main.py
```

应用启动时会先运行环境诊断。没有加载 C++ 扩展时会自动进入 STUB 模式，可用于界面、课程、录制和报告流程验证。

## 配置

- 内置课程：`configs/courses.json`
- 用户设置：首次点击“应用设置”后写入 `config.user.json`
- 用户设置文件已被 Git 忽略，不会意外上传设备路径或患者名称
- 可用 `STROKE_USER_CONFIG` 指定其他用户配置路径
- 可用 `STROKE_REHAB_ROOT` 指定完整工程根目录

设置页提供课程、训练对象、相机、深度、EMG、调试显示和高级 RPMsg 参数，并支持“测试设备”。

真实引擎模式固定使用 RGB 30 FPS + Depth 30 FPS。系统会同时显示 RGB、Depth
和同步预览的实测帧率；低于目标时会告警，不会自动切换为模拟数据。

## 训练记录

默认保存目录：

```text
recordings/sessions/YYYYMMDD/YYYYMMDD_HHMMSS_mmm/
├── skeleton_3d.csv
├── session_ui_meta.json
└── session_report.html
```

`recordings/` 默认不进入 Git。

## 实时评分工具

`ScoreBridge` 会查找：

```text
tools/scoring_engine/score_server.py
```

完整工程中需保证 `tools/scoring_engine` 位于仓库父级工程，或通过 `STROKE_REHAB_ROOT` 指向包含该目录的工程根目录。评分器不可用时，训练和骨骼录制仍会继续，会话摘要报告仍可生成。

## C++ 扩展

Windows：

```powershell
build_win.bat
```

Linux / 开发板：

```bash
chmod +x build_linux.sh setup_board.sh
./setup_board.sh
./build_linux.sh
```

## 测试

```bash
python test_stage2.py
python test_ui.py
python test_workflows.py
```

无显示器的 Linux 环境可使用：

```bash
QT_QPA_PLATFORM=offscreen python test_ui.py
```

## 重要提示

- 正式训练前应确认患者站位、遮挡、相机距离和关节有效率。
- 停止或完成训练会统一关闭课程计时器、评分进程、录制器和传感器流水线。
- 本项目用于康复训练辅助和技术研究，不替代治疗师判断或医疗诊断。

## Python ONNX 模型部署

检测和姿态模型现在可由 Python ONNX Runtime 直接运行，原生 `_core` 作为相机、深度和可选 native 推理适配器。模型路径、Execution Provider、线程数及 `python/native/auto` 后端选择见 [`docs/model_deployment.md`](docs/model_deployment.md)。

安装依赖后可执行真实模型自检：

```bash
python verify_models.py
python test_inference.py
```

## MP4 推理测速帧集

`tools/build_mp4_benchmark_dataset.py` 只会读取录制根目录下的
`20260723`、`20260726`、`20260727` 三个日期目录中的 `rgb.mp4`，将约 1000 张
固定 JPEG 帧缓存到独立目录。它不包含 MP4 解码时间，适合对同一批图片比较模型、
量化格式或输入尺寸的推理速度。

```powershell
python tools/build_mp4_benchmark_dataset.py `
  --source-root 'D:\竞赛\recordings\sessions\output' `
  --output 'D:\竞赛\benchmark_frames_v1'
```

输出目录包含 `images/`、`dataset_manifest.json` 与 `summary.json`。清单记录每张图片
对应的源视频和实际帧位置；使用相同输入、目标数与种子可重建相同的帧集。默认目标为
1000 张，可用 `--target-count 500 --seed 123` 创建较小或独立的对照集。

已有缓存不会默认覆盖。确定要重建时显式加入 `--overwrite`：

```powershell
python tools/build_mp4_benchmark_dataset.py `
  --source-root 'D:\竞赛\recordings\sessions\output' `
  --output 'D:\竞赛\benchmark_frames_v1' --overwrite
```

不要将输出目录设在录制根目录内；脚本会拒绝这种路径，避免影响原始 MP4。

## Python 主框架迁移

当前 Python 层已经拥有配置、采集生命周期、RGB/Depth 时间戳同步、处理队列、深度软件配准、ONNX 推理以及 EMG 协议和 RPMsg 调度。`_core` 保留为 V4L2/OpenNI 等底层驱动及可选 native 推理适配器，不再作为主程序控制层。

- 采集、同步与深度对齐：[`docs/capture_pipeline.md`](docs/capture_pipeline.md)
- BLE/串口 EMG 与 CPU1 RPMsg：[`docs/emg_pipeline.md`](docs/emg_pipeline.md)
- Python ONNX 模型部署：[`docs/model_deployment.md`](docs/model_deployment.md)
- 非阻塞训练语音：[`docs/voice_assistant.md`](docs/voice_assistant.md)

核心逻辑回归：

```bash
python test_capture.py
python test_alignment.py
python test_emg.py
python test_inference.py
python test_pose3d.py
python test_scoring.py
python test_voice.py
python test_stage2.py
python test_workflows.py
QT_QPA_PLATFORM=offscreen python test_ui.py
```

真实相机、OpenNI 硬件 D2C、蓝牙射频、RFCOMM、remoteproc/RPMsg 与 CPU1 特征结果必须在目标 Linux 板上另行验收；桌面测试通过不能替代上板验证。
