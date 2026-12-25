"""生成 SelfCAP 结构图（概念版，不涉及代码/类名/技术库名，用于 PPT 展示）。

在项目根目录运行 python docs/architecture_diagram.py，需安装 Noto Sans CJK 字体。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

matplotlib.rcParams["axes.unicode_minus"] = False

font = FontProperties(family="Noto Sans CJK JP")
font_bold = FontProperties(family="Noto Sans CJK JP", weight="bold")

BLUE = "#2F6FED"     # 生成
RED = "#C0392B"      # 失败 / 修正
TEAL = "#1E8E5A"     # 成功 / 总结
GRAY = "#8A8F98"     # 环境执行
DARK = "#4A4F58"     # 结果判定
GREEN = "#2FA36B"    # 知识库
WHITE = "#FFFFFF"
INK = "#1A1A1A"
SUBINK = "#5A5A5A"

fig, ax = plt.subplots(figsize=(15, 8.6), dpi=200)
ax.set_xlim(0, 150)
ax.set_ylim(0, 86)
ax.axis("off")
fig.patch.set_facecolor(WHITE)


def box(x, y, w, h, title, sub, color, fontsize=15, subsize=10, text_color="white", round_size=3.0):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.4,rounding_size={round_size}",
        linewidth=0, facecolor=color, zorder=4,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                 fontsize=fontsize, color=text_color, fontproperties=font_bold, zorder=5)
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                 fontsize=subsize, color=text_color, fontproperties=font, linespacing=1.5, zorder=5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                 fontsize=fontsize, color=text_color, fontproperties=font_bold, zorder=5)
    return (x, y, w, h, x + w / 2, y + h / 2)


def arrow(p1, p2, color=INK, lw=2.2, connectionstyle="arc3,rad=0.0", mutation_scale=18):
    a = FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=mutation_scale,
        color=color, linewidth=lw, connectionstyle=connectionstyle,
        shrinkA=2, shrinkB=2, zorder=6,
    )
    ax.add_patch(a)


def elbow(points, color, lw=2.2, marker="^", ms=13):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle="round", zorder=6)
    ax.plot(xs[-1], ys[-1], marker=marker, color=color, ms=ms, zorder=7,
             markeredgecolor=color, linestyle="none")


def label(x, y, text, fontsize=10.5, color=INK, ha="center", bold=False, style=None):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fontsize, color=color,
             fontproperties=font_bold if bold else font, style=style)


# ---------------------------------------------------------------- 标题
label(75, 82.5, "SelfCAP：自提升机器人智能体系统", fontsize=23, color=INK, bold=True)
label(75, 78.3, "让机器人在不断尝试中自我总结、自我进化，越用越聪明",
      fontsize=12, color=SUBINK)

# ---------------------------------------------------------------- 外层大循环虚线框
outer = FancyBboxPatch((10, 8), 130, 62, boxstyle="round,pad=0.6,rounding_size=4",
                        linewidth=1.8, linestyle=(0, (6, 4)), edgecolor="#B9BDC6", facecolor="none", zorder=1)
ax.add_patch(outer)
label(75, 68.3, "自 提 升 主 循 环", fontsize=13, color="#8A8F98", bold=True)

# ---------------------------------------------------------------- 第一行：主流程
task = box(14, 46, 20, 14, "任务目标", "机器人要完成的任务", GRAY)
plan = box(41, 46, 24, 14, "生成方案", "针对任务生成行动方案", BLUE)
env = box(72, 46, 26, 14, "环境中执行", "机器人在仿真环境中实际执行", GRAY)
result = box(105, 46, 22, 14, "执行结果", "成功 / 失败", DARK)

arrow((task[0] + task[2], 53), (plan[0], 53))
arrow((plan[0] + plan[2], 53), (env[0], 53))
arrow((env[0] + env[2], 53), (result[0], 53))

# ---------------------------------------------------------------- 第二行：分支处理（与上方同列对齐）
fix = box(72, 24, 26, 13, "诊断与修正", "分析失败原因，修正后重试", RED, fontsize=13.5, subsize=9.5)
sum_ = box(105, 24, 22, 13, "经验总结", "提炼可复用的经验与技能", TEAL, fontsize=13, subsize=9)
knowledge = box(14, 24, 20, 13, "知识库", "沉淀的技能与经验", GREEN, fontsize=14, subsize=10)

# 失败 -> 诊断与修正 -> 重跑环境
arrow((105, 47), (95, 37), connectionstyle="arc3,rad=-0.12", color=RED)
label(107, 42, "失败", fontsize=10.5, color=RED, bold=True)
arrow((85, 37), (85, 46), color=RED)
label(89.5, 41.5, "重跑", fontsize=9.5, color=RED)

# 成功 -> 经验总结
arrow((116, 46), (116, 37), color=TEAL)
label(120.5, 41.5, "成功", fontsize=10.5, color=TEAL, bold=True)

# 经验总结 -> 知识库（绕开“诊断与修正”，走下方通道）
elbow([(105, 27), (66, 27), (66, 24.6), (34, 24.6), (34, 30)], color=TEAL, marker=">", lw=2.0)
label(66, 20.2, "沉淀为可复用的知识", fontsize=9.5, color="#1E8E5A")

# 知识库 -> 生成方案（下一轮迭代复用积累的经验）
elbow([(24, 37), (24, 42), (49, 42), (49, 46)], color=GREEN, marker="^", lw=2.0)
label(30, 44.4, "下一轮复用积累的经验", fontsize=9.5, color="#1E8E5A", ha="left")

# ---------------------------------------------------------------- 底部说明
label(75, 13, "每一次尝试都被沉淀为知识，让机器人下一次面对同类任务时，一次成功的概率越来越高",
      fontsize=10.5, color=SUBINK, style="italic")

plt.tight_layout()
out_path = Path(__file__).with_name("selfcap_architecture.png")
plt.savefig(out_path, facecolor=WHITE, bbox_inches="tight")
print(f"saved: {out_path}")
