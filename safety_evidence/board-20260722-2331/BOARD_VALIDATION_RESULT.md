# 飞腾板独立目录验证结果

- 板卡：`phytiumpi`，AArch64，Linux `6.6.63-phytium-embedded-v3.3`
- 独立目录：`/home/user/stroke-rehab-safety-validation-20260722-2331`
- 保护措施：创建前检查目录不存在；未复制、覆盖或修改板上现有项目
- 故障注入：FI-01～FI-08，8/8 PASS
- 追溯检查：无 GAP

## SCMI/Linux 标准接口只读结果

- 温度：`29.0 °C`
- 来源：`/sys/class/thermal/thermal_zone0/temp`
- CPU 当前频率：`375000 kHz`
- 来源：`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq`
- 数据来源标记：`sysfs`

以上操作只读取 sysfs，没有修改温度、频率、电压或 MHU 设置。

## WDT dry-run 联调

- 应用发送 `health_state=UNSAFE` 且心跳仍到达：服务输出 `WDT_FEED_UNSAFE_APP_ALIVE`
- 应用心跳完全丢失：服务输出 `WDT_FEED_STOPPED`
- 板上存在 `/dev/watchdog`，但本次验证未打开该设备，没有触发真实复位

对应日志：`wdt-unsafe-alive-verified.jsonl`、`wdt-timeout.jsonl`。
