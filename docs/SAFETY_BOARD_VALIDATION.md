# 飞腾板安全验证说明

## 不覆盖现有项目

验证必须使用 `deploy/deploy_safety_validation.sh` 创建带时间戳的新目录，例如：

```bash
bash deploy/deploy_safety_validation.sh /path/to/uploaded/python_version /home/user
```

脚本使用 `mkdir` 创建全新目录，目标已存在时立即退出，不执行覆盖更新，也不修改板上已有项目。后续所有命令都在输出的新目录中执行。

## SCMI/sysfs 只读发现

```bash
find /sys/class/thermal -maxdepth 2 -type f -name temp -print
find /sys/devices/system/cpu -path '*/cpufreq/scaling_cur_freq' -print
python3 tools/safety_demo.py --output safety_evidence
```

平台监控只读取 thermal/cpufreq，不写频率、电压或 MHU。接口缺失时输出 `UNAVAILABLE`，比赛材料中不得写成实测正常。

## WDT 安全联调

默认服务不打开 `/dev/watchdog`：

```bash
python3 deploy/safety_wdt_service.py --timeout 3
```

看到 `WDT_FEED_UNSAFE_APP_ALIVE` 表示应用报告业务不安全但仍存活，系统让 Python 完成安全暂停；看到 `WDT_FEED_STOPPED` 表示心跳完全丢失后的停止喂狗决策。两者均为 dry-run，不导致复位。

真实 WDT 必须同时提供 `--enable-real-watchdog` 和环境确认串，本次比赛前验证禁止启用。

## 证据位置

一键演示结果位于新验证目录的 `safety_evidence/demo-*/evidence-bundle/`，其中包含风险表、追溯表、JSONL 日志、测试汇总和 16:9 截图素材。
