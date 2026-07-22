# 安全改动测试记录

## 新增安全测试

- 命令：`.venv/Scripts/python.exe -m pytest tests/test_safety.py -q`
- 结果：`6 passed`
- 覆盖：去抖、安全暂停、幂等原因追加、迟到 epoch 隔离、受控恢复、sysfs 不可用、模拟高温/低频、WDT 两级决策、JSONL 持久化。

## 相关回归测试

- 命令：`.venv/Scripts/python.exe -m pytest tests/test_safety.py tests/test_training_states.py tests/test_pipeline_performance.py tests/test_scoring.py -q`
- 结果：`27 passed, 3 failed`
- 已知失败：
  1. `test_unexpected_capture_stop_restores_idle_without_session`：现有 `_refresh_preview` 仅告警、不自动回到 IDLE，与旧测试期望不一致。
  2. `test_runner_limits_count_jump_and_averages_only_completed_cycles`：现有 CourseRunner 对计数跳变的处理与旧测试期望不一致。
  3. `test_offline_runner_generates_real_report_from_shipped_m1_data`：仓库缺少测试要求的 `data/processed/M1/skeleton3d.csv`。

后两项与本次安全改动无关；第一项由新的正式训练 `SAFE_PAUSED` 路径覆盖安全处置，但采集预览阶段仍保留既有告警行为。

## 一键演示

- 本地 FI-01～FI-08：`8/8 PASS`
- 飞腾板独立目录 FI-01～FI-08：`8/8 PASS`
- 风险表重复风险：无
- 追溯断链：无 GAP
- 错误评分写入：0（故障执行器断言）
