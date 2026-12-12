from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "PFDWidget",
]


class PFDWidget(QWidget):
    """Widget for displaying the Process Flow Diagram."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Title
        title = QLabel("Process Flow Diagram")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Image label
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # The employer PFD is internal material kept in Tools_Private
        # (Tools#6321); the public package ships no such image.
        self.image_label.setText(
            "Process flow diagram is available in the internal documentation package."
        )

        layout.addWidget(self.image_label)

        # Stream legend
        legend_group = QGroupBox("Stream Legend")
        legend_layout = QGridLayout()

        streams = [
            ("1", "Fresh Feed (from gasifier)"),
            ("2", "Exhaust (PSA 1 tail)"),
            ("3G", "Gross Product (PSA 2 output)"),
            ("3N", "Net Product (final product)"),
            ("3R", "Product Recycle"),
            ("4", "Stage 2 Tail Recycle"),
            ("5A/5B", "Mixed Feed"),
            ("6", "Interstage (PSA 1 to PSA 2)"),
        ]

        for i, (num, desc) in enumerate(streams):
            row = i // 2
            col = (i % 2) * 2
            legend_layout.addWidget(QLabel(f"<b>{num}:</b>"), row, col)
            legend_layout.addWidget(QLabel(desc), row, col + 1)

        legend_group.setLayout(legend_layout)
        layout.addWidget(legend_group)
