"""ویجت ترسیم مسیر اجرای workflow."""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .workflow import STAGES, STAGE_LABELS


class WorkflowMap(QWidget):
    """نمایش گره‌ها و مسیر اجراشده با انیمیشن سبک."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.active_stage: Optional[str] = None
        self.completed: set[str] = set()
        self.phase = 0.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        self.timer.start(70)

    def set_workflow(self, completed: set[str], active_stage: Optional[str]) -> None:
        self.completed = set(completed)
        self.active_stage = active_stage
        self.update()

    def _animate(self) -> None:
        self.phase = (self.phase + 0.08) % 1.0
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = self.width()
        count = len(STAGES)
        margin = 44
        spacing = (width - 2 * margin) / max(1, count - 1)
        y = 74
        radius = 19

        for index in range(count - 1):
            x1 = margin + index * spacing + radius
            x2 = margin + (index + 1) * spacing - radius
            stage = STAGES[index]
            color = QColor("#0f766e") if stage in self.completed else QColor("#cbd5e1")
            painter.setPen(QPen(color, 3))
            painter.drawLine(QPointF(x1, y), QPointF(x2, y))

        for index, stage in enumerate(STAGES):
            x = margin + index * spacing
            if stage == self.active_stage:
                color = QColor("#2563eb")
                painter.setPen(QPen(QColor("#93c5fd"), 3))
                painter.setBrush(QColor(37, 99, 235, 28))
                painter.drawEllipse(
                    QPointF(x, y),
                    radius + 5 + self.phase * 3,
                    radius + 5 + self.phase * 3,
                )
            elif stage in self.completed:
                color = QColor("#0f766e")
            else:
                color = QColor("#e2e8f0")

            border = QColor("#0f766e") if stage in self.completed else QColor("#94a3b8")
            if stage == self.active_stage:
                border = QColor("#2563eb")
            painter.setPen(QPen(border, 2))
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, y), radius, radius)

            painter.setPen(QColor("#ffffff") if stage in self.completed or stage == self.active_stage else QColor("#475569"))
            painter.setFont(QFont("Sans Serif", 8, QFont.Weight.Bold))
            painter.drawText(
                QRectF(x - 15, y - 10, 30, 20),
                Qt.AlignmentFlag.AlignCenter,
                str(index + 1),
            )
            painter.setFont(QFont("Sans Serif", 8))
            painter.setPen(QColor("#475569"))
            painter.drawText(
                QRectF(x - spacing / 2 + 5, y + 30, spacing - 10, 40),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                STAGE_LABELS.get(stage, stage),
            )
