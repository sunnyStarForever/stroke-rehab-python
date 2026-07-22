# 故障注入测试汇总

- 通过：8/8
- 追溯断链：0
- 闭环结论：完成

- FI-01 RGB/深度帧停滞：PASS（RISK-01）
- FI-02 采集工作线程停滞：PASS（RISK-02）
- FI-03 姿态无效/连续复用：PASS（RISK-03）
- FI-04 评分进程无响应：PASS（RISK-04）
- FI-05 记录写入失败/磁盘不足：PASS（RISK-05）
- FI-06 SCMI 临界高温：PASS（RISK-06）
- FI-07 SCMI 持续低频并伴随姿态过期：PASS（RISK-07）
- FI-08 应用心跳丢失（WDT dry-run）：PASS（WDT_FEED_STOPPED）
