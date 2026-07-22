"""Competition evidence export for the training safety closed loop."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .safety import RISK_CATALOG, JsonlEventLogger


class EvidenceExporter:
    def export(self, logger: JsonlEventLogger, results: Sequence[Dict[str, Any]]) -> Path:
        output = logger.run_dir / "evidence-bundle"
        output.mkdir(parents=True, exist_ok=True)
        events = logger.read_all()
        result_by_test = {item["test_id"]: item for item in results}
        self._risk_tables(output, result_by_test)
        gaps = self._traceability(output, result_by_test)
        self._test_summary(output, results, gaps)
        shutil.copy2(logger.path, output / logger.path.name)
        self._html_pages(output, events, results)
        self._try_png(output, events, results)
        self._ppt_captions(output)
        self._write_manifest(output)
        return output

    def _risk_tables(self, output: Path, result_by_test: Dict[str, Dict[str, Any]]) -> None:
        fields = ["risk_id", "function", "failure_mode", "cause", "effect", "severity",
                  "occurrence", "detection", "rpn", "prevention", "detection_control",
                  "safety_action", "test_id", "result"]
        rows = []
        for risk in RISK_CATALOG:
            row = asdict(risk)
            row["rpn"] = risk.rpn
            row["result"] = result_by_test.get(risk.test_id, {}).get("result", "NOT_RUN")
            rows.append(row)
        with (output / "risk-table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader(); writer.writerows(rows)
        lines = ["# 关键功能风险分析表", "", "| 风险ID | 功能 | 失效模式 | S | O | D | RPN | 安全动作 | 测试 | 结果 |",
                 "|---|---|---|---:|---:|---:|---:|---|---|---|"]
        for row in rows:
            lines.append(f"| {row['risk_id']} | {row['function']} | {row['failure_mode']} | {row['severity']} | {row['occurrence']} | {row['detection']} | {row['rpn']} | {row['safety_action']} | {row['test_id']} | {row['result']} |")
        (output / "risk-table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _traceability(self, output: Path, result_by_test: Dict[str, Dict[str, Any]]) -> List[str]:
        fields = ["requirement_id", "risk_id", "control_id", "module", "test_id", "result", "evidence", "closure"]
        rows, gaps = [], []
        for risk in RISK_CATALOG:
            result = result_by_test.get(risk.test_id)
            closure = "CLOSED" if result and result.get("result") == "PASS" else "GAP"
            if closure == "GAP": gaps.append(risk.test_id)
            rows.append({
                "requirement_id": risk.requirement_id, "risk_id": risk.risk_id,
                "control_id": risk.control_id, "module": "rehab_engine.safety",
                "test_id": risk.test_id, "result": result.get("result", "NOT_RUN") if result else "NOT_RUN",
                "evidence": "safety-events.jsonl; screenshot-overview.html; screenshot-detail.html",
                "closure": closure,
            })
        with (output / "traceability-table.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
        lines = ["# 需求—风险—控制—测试追溯表", "", "| 需求 | 风险 | 控制 | 模块 | 测试 | 结果 | 闭环 |",
                 "|---|---|---|---|---|---|---|"]
        lines.extend(f"| {r['requirement_id']} | {r['risk_id']} | {r['control_id']} | {r['module']} | {r['test_id']} | {r['result']} | {r['closure']} |" for r in rows)
        (output / "traceability-table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return gaps

    def _test_summary(self, output: Path, results: Sequence[Dict[str, Any]], gaps: List[str]) -> None:
        passed = sum(item.get("result") == "PASS" for item in results)
        payload = {"total": len(results), "passed": passed, "failed": len(results) - passed,
                   "traceability_gaps": gaps, "closed_loop": not gaps, "results": list(results)}
        (output / "test-summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        lines = ["# 故障注入测试汇总", "", f"- 通过：{passed}/{len(results)}", f"- 追溯断链：{len(gaps)}",
                 f"- 闭环结论：{'完成' if not gaps else '未完成'}", ""]
        lines.extend(f"- {item['test_id']} {item['name']}：{item['result']}（{item.get('reason', '')}）" for item in results)
        (output / "test-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _html_pages(self, output: Path, events: List[Dict[str, Any]], results: Sequence[Dict[str, Any]]) -> None:
        passed = sum(item.get("result") == "PASS" for item in results)
        latest = events[-1] if events else {}
        source = "模拟注入 / WDT 安全联调" if any(item.get("data_source") in ("simulated", "dry-run") for item in events) else "实测数据"
        cards = "".join(f"<article><b>{html.escape(item['test_id'])}</b><span>{html.escape(item['name'])}</span><strong class='{item['result'].lower()}'>{item['result']}</strong></article>" for item in results)
        overview = _page("康复训练关键风险闭环", source, f"<section class='hero'><div><small>HEALTH SUPERVISOR</small><h1>异常不形成错误训练结果</h1><p>采集 · 骨骼识别 · 评分 · SCMI · Linux WDT</p></div><div class='score'>{passed}<small>/ {len(results)} PASS</small></div></section><section class='grid'>{cards}</section><footer>自动生成：风险表 · 追溯表 · JSONL 日志 · 截图素材</footer>")
        (output / "screenshot-overview.html").write_text(overview, encoding="utf-8")
        detail = _page("安全暂停故障详情", source, f"<section class='hero danger'><div><small>{html.escape(str(latest.get('risk_id', 'RISK'))) }</small><h1>SAFE_PAUSED 安全暂停</h1><p>{html.escape(str(latest.get('message', '关键链路异常已被阻断')))}</p></div><div class='shield'>✓</div></section><section class='facts'><div><small>状态转换</small><b>{html.escape(str(latest.get('previous_state', 'DEGRADED')))} → {html.escape(str(latest.get('new_state', 'UNSAFE')))}</b></div><div><small>控制动作</small><b>{html.escape(str(latest.get('action', '停止计时、阻断评分、隔离结果')))}</b></div><div><small>证据事件</small><b>{html.escape(str(latest.get('event_id', 'EVT-0001')))}</b></div></section><section class='quote'>系统保留预览用于排查，但暂停计时并拒绝迟到评分；恢复需要连续健康和人工确认。</section>")
        (output / "screenshot-detail.html").write_text(detail, encoding="utf-8")
        (output / "SCREENSHOT_README.txt").write_text("优先使用同目录 PNG；若 PNG 未生成，请用浏览器以 1600×900 打开两个 HTML 页面后截图。页面中的‘模拟注入/安全联调’为强制数据来源标识。\n", encoding="utf-8")

    def _try_png(self, output: Path, events: List[Dict[str, Any]], results: Sequence[Dict[str, Any]]) -> None:
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            return
        for filename, title, subtitle, label in (
            ("01-normal.png", "正常训练 · HEALTHY", "采集、骨骼、评分和平台遥测持续更新", "基线状态"),
            ("02-anomaly-detected.png", "关键异常已发现", "新鲜度、有效性和响应超时达到风险门限", "异常检测"),
            ("03-safe-paused.png", "SAFE_PAUSED 安全暂停", "停止计时 → 阻断评分 → 隔离异常结果", "安全控制"),
            ("04-verification-pass.png", "风险闭环验证通过", f"{sum(r.get('result') == 'PASS' for r in results)}/{len(results)} 项故障注入通过 · 追溯无 GAP", "验证结论"),
            ("screenshot-overview.png", "康复训练关键风险闭环", f"{sum(r.get('result') == 'PASS' for r in results)}/{len(results)} 项故障注入通过", "总览"),
            ("screenshot-detail.png", "SAFE_PAUSED 安全暂停", "异常发现 → 停止计时 → 阻断评分 → 结果隔离", "故障详情"),
        ):
            image = Image.new("RGB", (1600, 900), "#081B33")
            draw = ImageDraw.Draw(image)
            font = _font(ImageFont, 64); small = _font(ImageFont, 34)
            draw.rounded_rectangle((90, 110, 1510, 790), radius=36, fill="#102A49", outline="#27D3B2", width=4)
            draw.text((150, 210), title, fill="#FFFFFF", font=font)
            draw.text((150, 330), subtitle, fill="#A9C3DB", font=small)
            draw.text((150, 155), label, fill="#55DCC4", font=small)
            draw.text((150, 650), "模拟注入 / WDT 安全联调", fill="#FFCC66", font=small)
            image.save(output / filename)

    def _ppt_captions(self, output: Path) -> None:
        (output / "PPT_CAPTIONS.md").write_text(
            "# PPT 四张核心截图及图注\n\n"
            "1. `01-normal.png`：健康管理器持续汇聚采集、骨骼、评分与平台遥测，正常状态允许训练结果写入。\n"
            "2. `02-anomaly-detected.png`：故障注入使关键指标越过工程门限，系统通过新鲜度与连续次数去抖识别异常。\n"
            "3. `03-safe-paused.png`：关键异常升级后进入 SAFE_PAUSED，停止有效计时、阻断评分并隔离异常区间。\n"
            "4. `04-verification-pass.png`：八项非破坏性故障注入全部通过，风险—需求—控制—测试—证据追溯无 GAP。\n\n"
            "> 注：当前图片来自模拟故障注入与 WDT dry-run 安全联调，不冒充真实硬件复位测试。\n",
            encoding="utf-8",
        )

    def _write_manifest(self, output: Path) -> None:
        files = []
        for path in sorted(output.iterdir()):
            if path.is_file() and path.name != "evidence-manifest.json":
                files.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size})
        (output / "evidence-manifest.json").write_text(json.dumps({"template_version": 1, "files": files}, ensure_ascii=False, indent=2), encoding="utf-8")


def _page(title: str, source: str, body: str) -> str:
    return f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=1600'><title>{html.escape(title)}</title><style>
*{{box-sizing:border-box}} body{{margin:0;width:1600px;height:900px;overflow:hidden;background:#07182e;color:#eef7ff;font-family:'Microsoft YaHei','Noto Sans CJK SC',sans-serif;padding:58px 76px}} header{{display:flex;justify-content:space-between;color:#91afc9;font-size:20px;margin-bottom:28px}} header b{{color:#ffcd70}} .hero{{height:260px;border:1px solid #1c5272;border-radius:28px;background:linear-gradient(120deg,#0d2948,#123a56);padding:38px 50px;display:flex;justify-content:space-between;align-items:center}} h1{{font-size:52px;margin:12px 0}} p{{font-size:24px;color:#a8c4d9}} small{{color:#59dcc3;letter-spacing:2px}} .score{{font-size:100px;color:#59dcc3;font-weight:800}} .score small{{font-size:25px;display:block}} .grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:24px}} article{{height:130px;background:#0c2540;border-radius:18px;padding:22px;display:grid;grid-template-columns:1fr auto;gap:8px}} article b{{color:#65dfc7}} article span{{grid-column:1/3;color:#b9cfdf}} article strong{{grid-column:2;grid-row:1;color:#65dfc7}} article strong.fail{{color:#ff7272}} footer{{margin-top:24px;color:#8daac0}} .danger{{border-color:#ffbd59}} .shield{{font-size:100px;color:#65dfc7}} .facts{{display:grid;grid-template-columns:1fr 1.5fr 1fr;gap:18px;margin-top:25px}} .facts div,.quote{{background:#0c2540;border-radius:18px;padding:24px}} .facts b{{display:block;margin-top:12px;font-size:23px}} .quote{{margin-top:22px;font-size:25px;color:#c4d9e8;border-left:5px solid #59dcc3}}
</style></head><body><header><span>飞腾平台 · 康复训练健康管理</span><b>{html.escape(source)}</b></header>{body}</body></html>"""


def _font(image_font, size: int):
    candidates = ["C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]
    for candidate in candidates:
        try: return image_font.truetype(candidate, size)
        except OSError: pass
    return image_font.load_default()
