# SPDX-License-Identifier: GPL-3.0-only
"""Read the project's license and each provider's notice directly from this installation."""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QLabel, QPlainTextEdit, QPushButton, QTabWidget,
    QVBoxLayout, QWidget,
)
from rgb.theme import set_appearance_style, ui_px


def _document():
    view = QPlainTextEdit()
    view.setReadOnly(True)
    set_appearance_style(view, 'font-size:14px; padding:8px')
    return view


def _display(view, path):
    try:
        view.setPlainText(path.read_text(encoding='utf-8-sig'))
    except (OSError, UnicodeError):
        # Never substitute a component's license for the project license.
        view.setPlainText(f'未能读取 {path.name}，请检查安装文件或源码是否完整。')


def _label(layout, text, style='font-size:14px'):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    set_appearance_style(label, style)
    layout.addWidget(label)


def show_licenses(parent, version, project, overview, scope, extra=()):
    studio = Path(__file__).resolve().parent
    dialog = QDialog(parent)
    dialog.setWindowTitle('许可协议与第三方声明')
    area = parent.screen().availableGeometry()
    dialog.resize(min(ui_px(800), area.width()-48), min(ui_px(600), area.height()-64))
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 24, 24, 16)
    layout.setSpacing(16)
    _label(layout, f'动捕工作台 · Skeleton 3D Studio {version}', 'font-size:18px; font-weight:600')
    _label(layout, '<b>Huoxixi/skeleton-3d</b> 的工作台和录像引擎自有代码采用 '
           '<b>GPL-3.0-only</b>。<br>' + scope)

    tabs = QTabWidget()
    set_appearance_style(tabs, 'QTabBar::tab{padding:8px 16px} '
                         'QTabBar::tab:selected{background:#477bb7; color:#ffffff}')
    layout.addWidget(tabs, 1)

    def page(title):
        tab = QWidget()
        tabs.addTab(tab, title)
        panel = QVBoxLayout(tab)
        panel.setContentsMargins(16, 16, 16, 16)
        panel.setSpacing(8)
        return panel

    primary = page('项目许可全文')
    _label(primary, '下方是 GNU 通用公共许可证第 3 版原文。文首的 Free Software Foundation 署名指许可证文本。')
    gpl = _document()
    primary.addWidget(gpl, 1)
    _display(gpl, project / 'LICENSE')

    panel = page('组件与第三方声明')
    _label(panel, '视频视图、相机、网格、时间轴等组件沿用 RGB MoCap 的 MIT 许可和原作者署名。'
           '上游声明还列出了本项目未使用的组件，实际范围见组件来源。')
    licenses = project / 'licenses'
    docs = [
        ('工作台 · 组件来源与使用范围', overview),
        ('录像引擎 · 第三方声明', project / 'THIRD_PARTY_NOTICES.md'),
        ('RGB MoCap · MIT 许可原文', studio / 'licenses' / 'RGB-MoCap-LICENSE.txt'),
        ('RGB MoCap · 上游项目第三方声明', studio / 'licenses' / 'RGB-MoCap-THIRD_PARTY_NOTICES.md'),
        ('中性人形 · 素材来源', studio / 'rig_assets' / 'SOURCE.md'),
        ('Apache 2.0 · 许可原文', licenses / 'Apache-2.0.txt'),
        ('rtmlib · 许可原文', licenses / 'rtmlib-LICENSE'),
        ('rtmlib · 来源与改动', licenses / 'rtmlib-NOTICE.md'),
        ('InstantHMR · 许可原文', licenses / 'InstantHMR-LICENSE'),
        *extra,
    ]
    choices = QComboBox()
    choices.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    choices.setMinimumContentsLength(12)
    choices.addItems([label for label, _ in docs])
    panel.addWidget(choices)
    notices = _document()
    panel.addWidget(notices, 1)
    choices.currentIndexChanged.connect(lambda i: _display(notices, docs[i][1]))
    _display(notices, docs[0][1])

    close = QPushButton('关闭')
    close.setDefault(True)
    close.clicked.connect(dialog.accept)
    layout.addWidget(close, 0, Qt.AlignRight)
    dialog.exec()
    dialog.deleteLater()
