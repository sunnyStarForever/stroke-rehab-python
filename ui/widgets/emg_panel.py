"""
EMG status panel — displays EMG connection status and per-channel metrics.
Replaces the EMG section in TrainingPage.cpp.
"""

import math
import time
from collections import deque
from typing import Optional

from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QDialog, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout,
    QWidget,
)

from qfluentwidgets import BodyLabel, CaptionLabel, PushButton, SimpleCardWidget

from rehab_engine.preview import PreviewFrame
from ..theme import COLORS, pill_style


class EmgWaveform(QWidget):
    """Zero-centred painter for recent real EMG samples."""

    def __init__(self, parent=None, detailed: bool = False):
        super().__init__(parent)
        self._detailed = bool(detailed)
        self._samples = []
        self._labels = []
        self._connected = []
        self._rates = []
        self._durations = []
        self._window_seconds = 20.0
        self._sample_rate_hz = 0
        # Retained after painting so UI tests can prove that text and graph
        # occupy disjoint rectangles.
        self._label_rects = []
        self._plot_rects = []
        self.setMinimumHeight(320 if self._detailed else 105)
        self.setMaximumHeight(720 if self._detailed else 260)

    def set_samples(self, channels, sample_rate_hz: int = 0, labels=None,
                    connected=None, rates=None, durations=None,
                    window_seconds: float = 20.0):
        labels = list(labels or [])
        count = max(len(channels or []), len(labels))
        samples = []
        for index in range(count):
            source = channels[index] if channels and index < len(channels) else []
            values = []
            for value in list(source)[-4000:]:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    values.append(number)
            samples.append(values)
        self._samples = samples
        self._labels = [
            str(labels[index]) if index < len(labels) and str(labels[index]).strip()
            else f"EMG{index + 1}"
            for index in range(count)
        ]
        self._connected = [
            bool(connected[index]) if connected and index < len(connected) else True
            for index in range(count)
        ]
        self._rates = [
            max(0, int(rates[index] or 0))
            if rates and index < len(rates) else max(0, int(sample_rate_hz or 0))
            for index in range(count)
        ]
        self._durations = [
            max(0.0, float(durations[index] or 0.0))
            if durations and index < len(durations) else 0.0
            for index in range(count)
        ]
        self._window_seconds = max(1.0, min(120.0, float(window_seconds or 20.0)))
        self._sample_rate_hz = max(0, int(sample_rate_hz or 0))
        if self._detailed:
            height = max(320, min(700, 150 * max(1, count) + 46))
        else:
            height = max(100, min(240, 44 * max(1, count) + 12))
        self.setMinimumHeight(height)
        self.update()

    def reset(self):
        self._samples = []
        self._labels = []
        self._connected = []
        self._rates = []
        self._durations = []
        self._sample_rate_hz = 0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(COLORS["border"]), 1))
        painter.setBrush(QColor("#F8FAFD"))
        painter.drawRoundedRect(rect, 8, 8)

        content = QRectF(rect).adjusted(10, 8, -10, -8)
        axis_height = 22.0 if self._detailed else 0.0
        plot = content.adjusted(0, 0, 0, -axis_height)
        self._label_rects = []
        self._plot_rects = []
        painter.setPen(QPen(QColor("#E5EAF2"), 1))
        if not self._samples:
            painter.setPen(QColor(COLORS["muted"]))
            painter.drawText(plot, Qt.AlignCenter, "等待原始 EMG 数据")
            return

        colors = [
            QColor(COLORS["primary"]), QColor(COLORS["success"]),
            QColor(COLORS["warning"]), QColor(COLORS["cyan"]),
            QColor(COLORS["danger"]), QColor("#8B5CF6"),
        ]
        band_height = plot.height() / max(1, len(self._samples))
        for band, points in enumerate(self._samples):
            top = plot.top() + band * band_height
            bottom = top + band_height
            if band > 0:
                painter.setPen(QPen(QColor("#E5EAF2"), 1))
                painter.drawLine(
                    int(content.left()), int(top), int(content.right()), int(top)
                )

            gutter = min(
                132.0 if self._detailed else 72.0,
                max(58.0, plot.width() * (0.18 if self._detailed else 0.22)),
            )
            label_rect = QRectF(
                plot.left(), top + 3.0, gutter - 7.0, max(1.0, band_height - 6.0)
            )
            graph_rect = QRectF(
                plot.left() + gutter,
                top + (10.0 if self._detailed else 5.0),
                max(1.0, plot.width() - gutter),
                max(1.0, band_height - (20.0 if self._detailed else 10.0)),
            )
            self._label_rects.append(label_rect)
            self._plot_rects.append(graph_rect)

            color = colors[band % len(colors)]
            dot_y = label_rect.center().y()
            painter.setPen(Qt.NoPen)
            painter.setBrush(color if self._connected[band] else QColor("#AAB4C0"))
            painter.drawEllipse(
                int(label_rect.left()), int(dot_y - 4), 8, 8
            )
            text_rect = label_rect.adjusted(13, 0, 0, 0)
            painter.setPen(QColor(COLORS["ink"]))
            painter.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
            if self._detailed:
                painter.drawText(
                    text_rect.adjusted(0, 4, 0, -text_rect.height() / 2),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    self._labels[band],
                )
            else:
                painter.drawText(
                    text_rect, Qt.AlignLeft | Qt.AlignVCenter,
                    self._labels[band],
                )

            magnitudes = sorted(abs(value) for value in points)
            robust_index = min(
                len(magnitudes) - 1,
                max(0, int((len(magnitudes) - 1) * 0.98)),
            ) if magnitudes else 0
            scale = max(1.0, magnitudes[robust_index]) if magnitudes else 1.0
            if self._detailed:
                rate = self._rates[band] if band < len(self._rates) else 0
                duration = self._durations[band] if band < len(self._durations) else 0.0
                detail = (
                    f"±{scale:.0f}\n{duration:.1f} 秒 · {rate} Hz"
                    if len(points) >= 2 else "等待数据"
                )
                painter.setPen(QColor(COLORS["muted"]))
                painter.setFont(QFont("Microsoft YaHei", 8))
                painter.drawText(
                    text_rect.adjusted(0, text_rect.height() / 2 - 5, 0, 0),
                    Qt.AlignLeft | Qt.AlignTop,
                    detail,
                )

            baseline = graph_rect.center().y()
            painter.setPen(QPen(QColor("#D7DEE9"), 1))
            painter.drawLine(
                int(graph_rect.left()), int(baseline),
                int(graph_rect.right()), int(baseline))
            if len(points) < 2:
                painter.setPen(QColor(COLORS["muted"]))
                painter.setFont(QFont("Microsoft YaHei", 9))
                painter.drawText(graph_rect, Qt.AlignCenter, "等待数据")
                continue

            amplitude = max(2.0, graph_rect.height() * 0.44)
            painter.setPen(QPen(color, 1.5 if not self._detailed else 1.8))
            step = graph_rect.width() / max(1, len(points) - 1)
            last_x = graph_rect.left()
            last_y = baseline - max(-1.0, min(1.0, points[0] / scale)) * amplitude
            for i, value in enumerate(points[1:], start=1):
                x = graph_rect.left() + i * step
                y = baseline - max(-1.0, min(1.0, value / scale)) * amplitude
                painter.drawLine(int(last_x), int(last_y), int(x), int(y))
                last_x, last_y = x, y

        if self._detailed and self._plot_rects:
            painter.setPen(QColor(COLORS["muted"]))
            painter.setFont(QFont("Microsoft YaHei", 8))
            axis = QRectF(
                self._plot_rects[0].left(), plot.bottom() + 3,
                self._plot_rects[0].width(), axis_height - 3,
            )
            painter.drawText(
                axis, Qt.AlignLeft | Qt.AlignVCenter,
                f"-{self._window_seconds:g} 秒",
            )
            painter.drawText(axis, Qt.AlignRight | Qt.AlignVCenter, "现在")


class EmgWaveformDialog(QDialog):
    """Large, readable view of all device-native EMG waveforms."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("肌电实时波形")
        self.resize(1040, 680)
        self.setMinimumSize(760, 480)
        self._last_seq = -1

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        self._title = QLabel("肌电实时波形")
        self._title.setObjectName("sectionTitle")
        self._hint = CaptionLabel("等待肌电数据")
        self._hint.setStyleSheet(f"color:{COLORS['muted']};")
        title_box.addWidget(self._title)
        title_box.addWidget(self._hint)
        header.addLayout(title_box, 1)
        self._connection = QLabel("未连接")
        self._connection.setStyleSheet(pill_style("neutral"))
        header.addWidget(self._connection)
        root.addLayout(header)

        self._status = CaptionLabel("肌电状态：等待数据")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{COLORS['muted']};")
        root.addWidget(self._status)

        self._waveform = EmgWaveform(self, detailed=True)
        root.addWidget(self._waveform, 1)

        footer = CaptionLabel(
            "每个部位独立自适应幅值；左侧显示当前幅值范围、已接收时长和实际采样率。"
        )
        footer.setStyleSheet(f"color:{COLORS['muted']};")
        root.addWidget(footer)

    def update_frame(self, frame: PreviewFrame):
        if frame.seq == self._last_seq:
            return
        self._last_seq = frame.seq
        waveform = list(getattr(frame, "emg_waveform", []) or [])
        labels = list(getattr(frame, "emg_channel_labels", []) or [])
        count = max(len(waveform), len(labels), 1)
        labels.extend(f"EMG{index + 1}" for index in range(len(labels), count))
        connected = list(getattr(frame, "emg_channel_connected", []) or [])
        rates = list(getattr(frame, "emg_sample_rates_hz", []) or [])
        fallback_rate = int(getattr(frame, "emg_sample_rate_hz", 0) or 0)
        rates.extend(fallback_rate for _ in range(len(rates), count))
        durations = list(
            getattr(frame, "emg_waveform_durations_seconds", []) or []
        )
        fallback_duration = float(
            getattr(frame, "emg_waveform_duration_seconds", 0.0) or 0.0
        )
        durations.extend(fallback_duration for _ in range(len(durations), count))
        window_seconds = max(
            1.0, float(getattr(frame, "emg_plot_window_seconds", 20.0) or 20.0)
        )
        filtered = bool(getattr(frame, "emg_waveform_filtered", False))
        mode_text = "滤波后" if filtered else "原始"
        self.setWindowTitle(f"{mode_text}肌电实时波形")
        self._title.setText(f"{mode_text}肌电实时波形")
        self._hint.setText(
            f"{count} 个佩戴部位 · {mode_text}信号 · 仅显示最近 {window_seconds:g} 秒"
        )
        status = str(getattr(frame, "emg_status", "") or "")
        self._status.setText(f"肌电状态：{status or '等待数据'}")
        lowered = status.lower()
        if "ble=connected" in lowered:
            self._connection.setText("全部连接")
            self._connection.setStyleSheet(pill_style("success"))
        elif "ble=partial" in lowered:
            self._connection.setText("部分连接")
            self._connection.setStyleSheet(pill_style("warning"))
        else:
            self._connection.setText("未连接")
            self._connection.setStyleSheet(pill_style("neutral"))
        self._waveform.set_samples(
            waveform,
            fallback_rate,
            labels=labels,
            connected=connected,
            rates=rates,
            durations=durations,
            window_seconds=window_seconds,
        )


class EmgFeatureWaveform(QWidget):
    """Stacked feature waveform painter for one EMG channel."""

    FEATURES = [
        ("rms", "均方根强度", COLORS["primary"]),
        ("zcr", "过零率", COLORS["warning"]),
        ("cv", "波动系数", COLORS["cyan"]),
        ("fatigue", "疲劳指数", COLORS["danger"]),
        ("envelope", "包络均值", COLORS["success"]),
    ]

    def __init__(self, channel_name: str, parent=None):
        super().__init__(parent)
        self._channel_name = channel_name
        # Timestamped values are pruned by plot_window_seconds. maxlen is only
        # a safety ceiling for unusually high UI refresh rates.
        self._history = {key: deque(maxlen=7200) for key, _, _ in self.FEATURES}
        self._window_seconds = 20.0
        self._state = "—"
        self.setMinimumHeight(330)

    def add_values(
            self, values: dict, state: str = "", timestamp_ns: int = 0,
            window_seconds: float = 20.0):
        timestamp_ns = int(timestamp_ns or time.monotonic_ns())
        self._window_seconds = max(1.0, min(120.0, float(window_seconds or 20.0)))
        cutoff_ns = timestamp_ns - int(self._window_seconds * 1_000_000_000)
        for key, _, _ in self.FEATURES:
            value = values.get(key)
            if value is None:
                number = 0.0
            else:
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    number = 0.0
            self._history[key].append((timestamp_ns, number))
            while self._history[key] and self._history[key][0][0] < cutoff_ns:
                self._history[key].popleft()
        if state:
            self._state = state
        self.update()

    def reset(self):
        for values in self._history.values():
            values.clear()
        self._state = "—"
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.setPen(QPen(QColor(COLORS["border"]), 1))
        painter.setBrush(QColor("#F8FAFD"))
        painter.drawRoundedRect(rect, 12, 12)

        painter.setFont(QFont("Microsoft YaHei", 11, QFont.Bold))
        painter.setPen(QColor(COLORS["ink"]))
        painter.drawText(rect.adjusted(12, 8, -12, 0), Qt.AlignTop | Qt.AlignLeft,
                         f"{self._channel_name}  ·  状态 {self._state}")

        plot = QRectF(rect).adjusted(12, 36, -12, -10)
        band_h = plot.height() / max(1, len(self.FEATURES))
        painter.setFont(QFont("Microsoft YaHei", 9))

        for index, (key, label, color) in enumerate(self.FEATURES):
            top = plot.top() + index * band_h
            bottom = top + band_h - 6
            mid = (top + bottom) / 2.0
            painter.setPen(QPen(QColor("#E5EAF2"), 1))
            painter.drawLine(int(plot.left()), int(bottom), int(plot.right()), int(bottom))
            painter.drawLine(int(plot.left()), int(mid), int(plot.right()), int(mid))

            points = [value for _timestamp_ns, value in self._history[key]]
            last_value = points[-1] if points else 0.0
            painter.setPen(QColor(COLORS["muted"]))
            painter.drawText(
                int(plot.left()), int(top + 14),
                f"{label}: {last_value:.3g}")
            if len(points) < 2:
                continue

            min_v = min(points)
            max_v = max(points)
            span = max(max_v - min_v, 1e-9)
            usable_h = max(1.0, bottom - top - 18)
            step = plot.width() / max(1, len(points) - 1)
            painter.setPen(QPen(QColor(color), 1.8))
            last_x = plot.left()
            last_y = bottom - 4 - ((points[0] - min_v) / span) * usable_h
            for i, value in enumerate(points[1:], start=1):
                x = plot.left() + i * step
                y = bottom - 4 - ((value - min_v) / span) * usable_h
                painter.drawLine(int(last_x), int(last_y), int(x), int(y))
                last_x, last_y = x, y


class EmgFeatureDialog(QDialog):
    """Popup dialog for one or more wearable EMG feature trends."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("肌电特征实时波形")
        self.resize(980, 620)
        self._last_seq = -1

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("肌电特征实时波形")
        title.setObjectName("sectionTitle")
        self._hint = CaptionLabel(
            "左右分别显示通道一 / 通道二；每个通道展示均方根强度、过零率、波动系数、疲劳指数与包络均值趋势")
        self._hint.setStyleSheet(f"color:{COLORS['muted']};")
        title_box.addWidget(title)
        title_box.addWidget(self._hint)
        header.addLayout(title_box, 1)
        self._sample_rate = QLabel("采样率：—")
        self._sample_rate.setStyleSheet(pill_style("primary"))
        header.addWidget(self._sample_rate)
        root.addLayout(header)

        self._status = CaptionLabel("肌电状态：等待数据")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color:{COLORS['muted']};")
        root.addWidget(self._status)

        self._channel_grid = QGridLayout()
        self._channel_grid.setHorizontalSpacing(14)
        self._channel_grid.setVerticalSpacing(14)
        self._channel_grid.setColumnStretch(0, 1)
        self._channel_grid.setColumnStretch(1, 1)
        self._channels = []
        self._channel_labels = []
        root.addLayout(self._channel_grid, 1)

        footer = CaptionLabel("注：当前展示的是上位机接收到的肌电特征帧，不生成模拟肌电数据。")
        footer.setStyleSheet(f"color:{COLORS['muted']};")
        root.addWidget(footer)

    def update_frame(self, frame: PreviewFrame):
        if frame.seq == self._last_seq:
            return
        self._last_seq = frame.seq
        rate = int(getattr(frame, "emg_sample_rate_hz", 0) or 0)
        self._sample_rate.setText(f"采样率：{rate} Hz" if rate > 0 else "采样率：—")
        self._status.setText(f"肌电状态：{frame.emg_status or '未接入'}")
        window_seconds = max(
            1.0, float(getattr(frame, "emg_plot_window_seconds", 20.0) or 20.0)
        )

        states = list(getattr(frame, "emg_state", []) or [])
        labels = list(getattr(frame, "emg_channel_labels", []) or [])
        count = max(
            len(labels), len(getattr(frame, "emg_rms", []) or []),
            len(getattr(frame, "emg_waveform", []) or []), 1,
        )
        labels.extend(f"EMG{index + 1}" for index in range(len(labels), count))
        self._ensure_channels(labels)
        self._hint.setText(
            f"按佩戴部位显示 {len(labels)} 路肌电最近 {window_seconds:g} 秒的特征趋势"
        )
        for index, widget in enumerate(self._channels):
            values = {
                "rms": _value_at(frame.emg_rms, index),
                "zcr": _value_at(getattr(frame, "emg_zcr", []), index),
                "cv": _value_at(getattr(frame, "emg_cv", []), index),
                "fatigue": _value_at(frame.emg_fatigue_index, index),
                "envelope": _value_at(getattr(frame, "emg_envelope_mean", []), index),
            }
            widget.add_values(
                values,
                states[index] if index < len(states) else "",
                timestamp_ns=int(getattr(frame, "host_ts_ns", 0) or 0),
                window_seconds=window_seconds,
            )

    def _ensure_channels(self, labels):
        normalized = [str(label) for label in labels]
        if normalized == self._channel_labels:
            return
        for widget in self._channels:
            self._channel_grid.removeWidget(widget)
            widget.setParent(None)
            widget.deleteLater()
        self._channels = []
        self._channel_labels = normalized
        columns = 1 if len(normalized) == 1 else 2
        for index, label in enumerate(normalized):
            widget = EmgFeatureWaveform(label, self)
            self._channel_grid.addWidget(widget, index // columns, index % columns)
            self._channels.append(widget)


def _value_at(values, index: int):
    return values[index] if values and index < len(values) else None


class EmgPanel(SimpleCardWidget):
    """Compact EMG status display."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._last_frame: Optional[PreviewFrame] = None
        self._waveform_dialog: Optional[EmgWaveformDialog] = None
        self._feature_dialog: Optional[EmgFeatureDialog] = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(7)

        header = QHBoxLayout()
        title = QLabel("肌电监测")
        title.setObjectName("sectionTitle")
        header.addWidget(title)
        header.addStretch()
        self._status_dot = QLabel("未连接")
        self._status_dot.setStyleSheet(pill_style("neutral"))
        header.addWidget(self._status_dot)
        layout.addLayout(header)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self._btn_waveform = PushButton("放大肌电波形")
        self._btn_waveform.setFixedHeight(28)
        self._btn_waveform.setToolTip("弹出大窗口查看所有佩戴部位的肌电波形")
        self._btn_waveform.clicked.connect(self._open_waveform_dialog)
        actions.addWidget(self._btn_waveform, 1)
        self._btn_features = PushButton("查看特征曲线")
        self._btn_features.setFixedHeight(28)
        self._btn_features.setToolTip("弹出大窗口查看肌电通道的实时特征曲线")
        self._btn_features.clicked.connect(self._open_feature_dialog)
        actions.addWidget(self._btn_features, 1)
        layout.addLayout(actions)

        self._status_label = CaptionLabel("未接入肌电数据")
        self._status_label.setStyleSheet(f"color:{COLORS['muted']};")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        self._waveform = EmgWaveform(self)
        self._waveform.setToolTip(
            "按设置显示原始或滤波后肌电；每个佩戴部位独立自适应幅值。")
        layout.addWidget(self._waveform)
        self._waveform_hint = CaptionLabel("实时肌电波形：等待数据")
        self._waveform_hint.setStyleSheet(f"color:{COLORS['muted']};")
        self._waveform_hint.setWordWrap(True)
        layout.addWidget(self._waveform_hint)

        # Keep the compact panel focused on connection and per-placement
        # metrics.  Waveforms remain live and are available through the large
        # popup, but no longer consume the lower-right area of the main page.
        self._waveform.setVisible(False)
        self._waveform_hint.setVisible(False)

        self._channel_rows_layout = QVBoxLayout()
        self._channel_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._channel_rows_layout.setSpacing(5)
        layout.addLayout(self._channel_rows_layout)
        self._ch_bars = []
        self._ensure_metric_rows(["EMG1", "EMG2"])

        self._fatigue_label = CaptionLabel("疲劳指数：—")
        self._fatigue_label.setStyleSheet(f"color:{COLORS['muted']};")
        layout.addWidget(self._fatigue_label)

    def _ensure_metric_rows(self, labels):
        while len(self._ch_bars) < len(labels):
            index = len(self._ch_bars)
            row_widget = QWidget(self)
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            row_label = BodyLabel(f"EMG{index + 1}")
            row.addWidget(row_label)
            bar = QProgressBar()
            bar.setRange(0, 3000)
            bar.setValue(0)
            bar.setTextVisible(False)
            row.addWidget(bar, 1)
            val = CaptionLabel("—")
            val.setFixedWidth(50)
            val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(val)
            self._channel_rows_layout.addWidget(row_widget)
            self._ch_bars.append((row_label, bar, val, row_widget))
        for index, (row_label, _bar, _value, row_widget) in enumerate(self._ch_bars):
            visible = index < len(labels)
            row_widget.setVisible(visible)
            if visible:
                row_label.setText(str(labels[index]))

    def set_frame(self, frame: PreviewFrame):
        """Update EMG display from a PreviewFrame."""
        self._last_frame = frame
        status = frame.emg_status or "肌电未接入"
        lowered = status.lower()

        if any(token in lowered for token in ("error", "failed", "mock")):
            self._status_label.setText("肌电：等待真实设备数据")
            self._status_label.setStyleSheet("color: #B45309;")
            self._status_dot.setText("等待中")
            self._status_dot.setStyleSheet(pill_style("warning"))
        elif "ble=connected" in lowered:
            self._status_label.setText("肌电：所有已配置部位连接正常")
            self._status_label.setStyleSheet("color: #27AE60;")
            self._status_dot.setText("已连接")
            self._status_dot.setStyleSheet(pill_style("success"))
        elif "ble=partial" in lowered:
            self._status_label.setText("肌电：部分部位已连接，其他部位仍在等待")
            self._status_label.setStyleSheet("color: #B45309;")
            self._status_dot.setText("部分连接")
            self._status_dot.setStyleSheet(pill_style("warning"))
        elif "mode=disabled" in lowered or not status.strip():
            self._status_label.setText("肌电：未启用")
            self._status_label.setStyleSheet("color: #9AA8B4;")
            self._status_dot.setText("未启用")
            self._status_dot.setStyleSheet(pill_style("neutral"))
        elif "ble=off" in lowered or "waiting" in lowered or "connecting" in lowered:
            self._status_label.setText(
                "肌电调试已停止" if "stopped" in lowered else "肌电：正在等待 BLE 数据")
            self._status_label.setStyleSheet("color: #B45309;")
            self._status_dot.setText("未连接" if "stopped" in lowered else "等待中")
            self._status_dot.setStyleSheet(pill_style("warning"))
        else:
            self._status_label.setText(status[:80])
            self._status_label.setStyleSheet("color: #1F2933;")

        rms_values = frame.emg_rms or []
        waveform = list(getattr(frame, "emg_waveform", []) or [])
        labels = list(getattr(frame, "emg_channel_labels", []) or [])
        channel_count = max(len(labels), len(waveform), len(rms_values), 1)
        labels.extend(f"EMG{index + 1}" for index in range(len(labels), channel_count))
        channel_connected = list(
            getattr(frame, "emg_channel_connected", []) or []
        )
        channel_rates = list(getattr(frame, "emg_sample_rates_hz", []) or [])
        channel_durations = list(
            getattr(frame, "emg_waveform_durations_seconds", []) or []
        )
        self._ensure_metric_rows(labels)
        sample_rate_hz = int(getattr(frame, "emg_sample_rate_hz", 0) or 0)
        sample_count = max((len(values) for values in waveform), default=0)
        duration = float(
            getattr(frame, "emg_waveform_duration_seconds", 0.0) or 0.0
        )
        window_seconds = max(
            1.0, float(getattr(frame, "emg_plot_window_seconds", 20.0) or 20.0)
        )
        mode_text = (
            "滤波后" if bool(getattr(frame, "emg_waveform_filtered", False))
            else "原始"
        )
        self._waveform_hint.setText(
            f"实时{mode_text}肌电波形：{len(labels)} 个部位 · 最近 {duration:.1f}/{window_seconds:g} 秒 · {sample_rate_hz} Hz"
            if sample_count
            else f"实时{mode_text}肌电波形：等待数据（窗口 {window_seconds:g} 秒）"
        )
        self._waveform.set_samples(
            waveform,
            sample_rate_hz,
            labels=labels,
            connected=channel_connected,
            rates=channel_rates,
            durations=channel_durations,
            window_seconds=window_seconds,
        )
        fatigue_values = frame.emg_fatigue_index or []
        if fatigue_values:
            fatigue_text = " / ".join(
                f"{labels[index]} {float(value):.2f}"
                for index, value in enumerate(fatigue_values)
                if index < len(labels)
            )
            self._fatigue_label.setText(f"疲劳指数：{fatigue_text}")
        else:
            self._fatigue_label.setText("疲劳指数：—")
        for i, (row_label, bar, val_label, row_widget) in enumerate(self._ch_bars):
            visible = i < len(labels)
            row_widget.setVisible(visible)
            if i < len(rms_values):
                v = int(rms_values[i])
                bar.setValue(min(v, 3000))
                val_label.setText(f"{v:.1f}")
            else:
                bar.setValue(0)
                val_label.setText("—")
        if self._feature_dialog is not None:
            self._feature_dialog.update_frame(frame)
        if self._waveform_dialog is not None:
            self._waveform_dialog.update_frame(frame)

    def _open_waveform_dialog(self):
        if self._waveform_dialog is None:
            self._waveform_dialog = EmgWaveformDialog(self.window())
        if self._last_frame is not None:
            self._waveform_dialog.update_frame(self._last_frame)
        self._waveform_dialog.show()
        self._waveform_dialog.raise_()
        self._waveform_dialog.activateWindow()

    def _open_feature_dialog(self):
        if self._feature_dialog is None:
            self._feature_dialog = EmgFeatureDialog(self.window())
        if self._last_frame is not None:
            self._feature_dialog.update_frame(self._last_frame)
        self._feature_dialog.show()
        self._feature_dialog.raise_()
        self._feature_dialog.activateWindow()
