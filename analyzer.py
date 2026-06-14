import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import os
import base64
import json
import shutil
import re
import subprocess
import warnings
from datetime import datetime
warnings.filterwarnings("ignore")

# ── 경로 설정 ───────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
CSV_PATH    = os.path.join(BASE_DIR, "meta_insight_data.csv.csv")
REPORT_TXT  = os.path.join(BASE_DIR, "report.txt")
REPORT_HTML = os.path.join(BASE_DIR, "report.html")
CHART_ALL   = os.path.join(BASE_DIR, "performance_chart.png")
CHART_TYPE  = os.path.join(BASE_DIR, "chart_type.png")
CHART_WEEK  = os.path.join(BASE_DIR, "chart_weekly.png")
CHART_HOUR  = os.path.join(BASE_DIR, "chart_hourly.png")

# ── 한글 폰트 설정 ──────────────────────────────────────────────────────────────
def set_korean_font():
    for path in [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/Library/Fonts/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]:
        if os.path.exists(path):
            prop = fm.FontProperties(fname=path)
            plt.rcParams["font.family"] = prop.get_name()
            return
    plt.rcParams["font.family"] = "DejaVu Sans"

set_korean_font()
plt.rcParams["axes.unicode_minus"] = False

# ── 1. 데이터 로드 & 전처리 ─────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
df["게시 시간"] = pd.to_datetime(df["게시 시간"], format="%m/%d/%Y %H:%M")

DAY_KR = {0:"월", 1:"화", 2:"수", 3:"목", 4:"금", 5:"토", 6:"일"}
df["업로드 요일"]  = df["게시 시간"].dt.dayofweek.map(DAY_KR)
df["업로드 시간대"] = df["게시 시간"].dt.hour

df["참여율"] = (
    (df["좋아요"] + df["댓글"] + df["공유"] + df["저장"])
    / df["도달"].replace(0, pd.NA) * 100
)

TYPE_MAP = {"Instagram 릴스":"릴스", "Instagram 슬라이드":"슬라이드", "Instagram 이미지":"이미지"}
df["게시물 유형"] = df["게시물 유형"].map(TYPE_MAP).fillna(df["게시물 유형"])

print(f"[로드 완료] 총 {len(df)}개 게시물 | {df['게시 시간'].min().date()} ~ {df['게시 시간'].max().date()}")

# ── 2. 집계 ─────────────────────────────────────────────────────────────────────
type_agg = (
    df.groupby("게시물 유형")
    .agg(게시수=("게시물 ID","count"), 평균도달=("도달","mean"),
         평균저장=("저장","mean"), 평균공유=("공유","mean"),
         평균댓글=("댓글","mean"), 평균참여율=("참여율","mean"))
    .round(2)
)

DAY_ORDER = ["월","화","수","목","금","토","일"]
day_agg = (
    df.groupby("업로드 요일")
    .agg(게시수=("게시물 ID","count"), 평균도달=("도달","mean"),
         평균참여율=("참여율","mean"), 평균저장=("저장","mean"))
    .reindex([d for d in DAY_ORDER if d in df["업로드 요일"].unique()])
    .round(2)
)

hour_agg = (
    df.groupby("업로드 시간대")
    .agg(게시수=("게시물 ID","count"), 평균도달=("도달","mean"),
         평균참여율=("참여율","mean"), 평균저장=("저장","mean"))
    .round(2)
)

# ── 3. 인사이트 키값 ────────────────────────────────────────────────────────────
best_type_reach  = type_agg["평균도달"].idxmax()
best_type_engage = type_agg["평균참여율"].idxmax()
best_type_save   = type_agg["평균저장"].idxmax()
best_day_reach   = day_agg["평균도달"].idxmax()
best_day_engage  = day_agg["평균참여율"].idxmax()
worst_day_reach  = day_agg["평균도달"].idxmin()
top_hours        = hour_agg.nlargest(3,"평균참여율").index.tolist()
top_hours_reach  = hour_agg.nlargest(3,"평균도달").index.tolist()
worst_hour       = hour_agg["평균참여율"].idxmin()
avg_engage       = df["참여율"].mean()
avg_reach        = df["도달"].mean()
total_posts      = len(df)
date_start       = df["게시 시간"].min().strftime("%Y.%m.%d")
date_end         = df["게시 시간"].max().strftime("%Y.%m.%d")

# 인스타그램 임베드용: 최신 3개 / 도달 상위 3개 / 도달 하위 3개
embed_new3   = df.nlargest(3, "게시 시간")[["고유 링크","게시물 유형","도달","참여율"]].reset_index(drop=True)
embed_best3  = df.nlargest(3, "도달")[["고유 링크","게시물 유형","도달","참여율"]].reset_index(drop=True)
embed_worst3 = df[df["도달"] > 0].nsmallest(3, "도달")[["고유 링크","게시물 유형","도달","참여율"]].reset_index(drop=True)

# ── 4. 차트 팔레트 (다크모드 / Blue-Orange) ──────────────────────────────────────
FIG_BG  = "#0b0f19"
PLOT_BG = "#161c2d"
GRID_C  = "#1e2d45"
TEXT_C  = "#e2e8f0"
SUB_C   = "#64748b"
BLUE    = "#3b82f6"   # 기본 바 색상
ORANGE  = "#f59e0b"   # 최고값 하이라이트

def bar_hl(values, base=BLUE, top=ORANGE):
    """모든 바 파란색, 최고값 하나만 오렌지."""
    arr = list(values)
    mx  = max(arr)
    return [top if abs(v - mx) < 1e-9 else base for v in arr]

def style_ax(ax):
    ax.set_facecolor(PLOT_BG)
    for spine in ax.spines.values():
        spine.set_color(GRID_C)
    ax.tick_params(colors=TEXT_C, labelsize=9)
    ax.yaxis.label.set_color(SUB_C)
    ax.xaxis.label.set_color(SUB_C)
    if ax.get_title():
        ax.title.set_color(TEXT_C)
    ax.grid(axis="y", color=GRID_C, linewidth=0.8)
    ax.set_axisbelow(True)

def dk_legend(ax, **kw):
    ax.legend(facecolor=PLOT_BG, edgecolor=GRID_C, labelcolor=TEXT_C, fontsize=9, **kw)

# ── 4-1. 유형별 차트 ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.patch.set_facecolor(FIG_BG)

# 참여율
ax = axes[0]
vals = type_agg["평균참여율"].tolist()
bars = ax.bar(type_agg.index, vals, color=bar_hl(vals), width=0.45, edgecolor=FIG_BG)
style_ax(ax)
ax.set_title("유형별 평균 참여율", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("참여율 (%)", fontsize=10)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f"{bar.get_height():.2f}%", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=TEXT_C)

# 저장·공유·댓글 (블루 계열 3톤)
ax = axes[1]
x = range(len(type_agg)); w = 0.25
ax.bar([i-w for i in x], type_agg["평균저장"], width=w, color="#60a5fa", label="저장", edgecolor=FIG_BG)
ax.bar([i   for i in x], type_agg["평균공유"], width=w, color=BLUE,     label="공유", edgecolor=FIG_BG)
ax.bar([i+w for i in x], type_agg["평균댓글"], width=w, color="#1d4ed8", label="댓글", edgecolor=FIG_BG)
ax.set_xticks(list(x)); ax.set_xticklabels(type_agg.index)
style_ax(ax)
ax.set_title("유형별 평균 저장·공유·댓글", fontsize=13, fontweight="bold", pad=12)
dk_legend(ax, loc="upper right")

# 도달
ax = axes[2]
vals = type_agg["평균도달"].tolist()
bars = ax.bar(type_agg.index, vals, color=bar_hl(vals), width=0.45, edgecolor=FIG_BG)
style_ax(ax)
ax.set_title("유형별 평균 도달 수", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("평균 도달 (명)", fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{int(v):,}"))
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
            f"{int(bar.get_height()):,}", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color=TEXT_C)

plt.tight_layout(pad=2)
plt.savefig(CHART_TYPE, dpi=150, bbox_inches="tight", facecolor=FIG_BG)
plt.close()

# ── 4-2. 요일별 차트 ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(FIG_BG)

# 도달
ax = axes[0]
vals = day_agg["평균도달"].tolist()
bars = ax.bar(day_agg.index+"요일", vals, color=bar_hl(vals), width=0.5, edgecolor=FIG_BG)
style_ax(ax)
ax.set_title("요일별 평균 도달 수", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("평균 도달 (명)", fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{int(v):,}"))
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+30,
            f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=9, color=TEXT_C)
dk_legend(ax, handles=[mpatches.Patch(color=ORANGE, label=f"최고: {best_day_reach}요일")])

# 참여율
ax = axes[1]
vals = day_agg["평균참여율"].tolist()
bars = ax.bar(day_agg.index+"요일", vals, color=bar_hl(vals), width=0.5, edgecolor=FIG_BG)
style_ax(ax)
ax.set_title("요일별 평균 참여율", fontsize=13, fontweight="bold", pad=12)
ax.set_ylabel("참여율 (%)", fontsize=10)
for bar in bars:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.03,
            f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9, color=TEXT_C)
dk_legend(ax, handles=[mpatches.Patch(color=ORANGE, label=f"최고: {best_day_engage}요일")])

plt.tight_layout(pad=2)
plt.savefig(CHART_WEEK, dpi=150, bbox_inches="tight", facecolor=FIG_BG)
plt.close()

# ── 4-3. 시간대별 차트 ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor(FIG_BG)

hours_sorted = sorted(hour_agg.index)
engage_vals  = [hour_agg.loc[h,"평균참여율"] for h in hours_sorted]
reach_vals   = [hour_agg.loc[h,"평균도달"]   for h in hours_sorted]

# 참여율 라인
ax = axes[0]
ax.fill_between(hours_sorted, engage_vals, alpha=0.2, color=BLUE)
ax.plot(hours_sorted, engage_vals,
        marker="o", linewidth=2.5, color=BLUE, markersize=7,
        markerfacecolor=FIG_BG, markeredgewidth=2.2, markeredgecolor=BLUE)
for h in top_hours:
    ax.axvline(x=h, color=ORANGE, linestyle="--", alpha=0.85, linewidth=1.8)
    ax.text(h, max(engage_vals)*0.97, f"★{h}시",
            ha="center", va="top", fontsize=8, color=ORANGE, fontweight="bold")
style_ax(ax)
ax.set_title("시간대별 평균 참여율 (골든타임 ★)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("업로드 시간 (시)", fontsize=10)
ax.set_ylabel("참여율 (%)", fontsize=10)
ax.set_xticks(hours_sorted)
ax.set_xticklabels([f"{h}시" for h in hours_sorted], rotation=45, fontsize=8)

# 도달 바
ax = axes[1]
bars = ax.bar([f"{h}시" for h in hours_sorted], reach_vals,
              color=bar_hl(reach_vals), width=0.6, edgecolor=FIG_BG)
style_ax(ax)
ax.set_title("시간대별 평균 도달 수 (최고값 ★)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("업로드 시간 (시)", fontsize=10)
ax.set_ylabel("평균 도달 (명)", fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_: f"{int(v):,}"))
plt.setp(ax.get_xticklabels(), rotation=45, fontsize=8)

plt.tight_layout(pad=2)
plt.savefig(CHART_HOUR, dpi=150, bbox_inches="tight", facecolor=FIG_BG)
plt.close()

# ── 4-4. 통합 차트 ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.patch.set_facecolor(FIG_BG)
fig.suptitle("Instagram 채널 성과 분석 (ballop_official)", fontsize=15, fontweight="bold", color=TEXT_C)

v0 = type_agg["평균참여율"].tolist()
v1 = type_agg["평균도달"].tolist()
v2 = day_agg["평균도달"].tolist()
v3 = day_agg["평균참여율"].tolist()

ax = axes[0,0]; ax.bar(type_agg.index, v0, color=bar_hl(v0), edgecolor=FIG_BG, width=0.5); ax.set_title("유형별 참여율"); style_ax(ax)
ax = axes[0,1]; type_agg[["평균저장","평균공유","평균댓글"]].plot(kind="bar",ax=ax,width=0.6,color=["#60a5fa",BLUE,"#1d4ed8"],edgecolor=FIG_BG); ax.set_title("유형별 저장·공유·댓글"); dk_legend(ax, labels=["저장","공유","댓글"]); style_ax(ax)
ax = axes[0,2]; ax.bar(type_agg.index, v1, color=bar_hl(v1), edgecolor=FIG_BG, width=0.5); ax.set_title("유형별 도달"); style_ax(ax)
ax = axes[1,0]; ax.bar(day_agg.index, v2, color=bar_hl(v2), edgecolor=FIG_BG, width=0.6); ax.set_title("요일별 도달"); ax.tick_params(axis="x",rotation=0); style_ax(ax)
ax = axes[1,1]; ax.bar(day_agg.index, v3, color=bar_hl(v3), edgecolor=FIG_BG, width=0.6); ax.set_title("요일별 참여율"); ax.tick_params(axis="x",rotation=0); style_ax(ax)
ax = axes[1,2]; ax.plot(hour_agg.index,hour_agg["평균참여율"],marker="o",linewidth=2,color=BLUE); [ax.axvline(x=h,color=ORANGE,linestyle="--",alpha=0.7) for h in top_hours]; ax.set_title("시간대별 참여율"); ax.set_xticks(sorted(hour_agg.index)); style_ax(ax)

plt.tight_layout()
plt.savefig(CHART_ALL, dpi=150, bbox_inches="tight", facecolor=FIG_BG)
plt.close()
print(f"[차트 저장] {CHART_TYPE}, {CHART_WEEK}, {CHART_HOUR}")

# ── 5. report.txt (기존 유지) ────────────────────────────────────────────────────
lines = []
def h(t): lines.extend([f"\n{'='*60}", f"  {t}", "="*60])
def sub(t): lines.extend([f"\n▶ {t}", "-"*40])

lines += ["="*60, "  BALLOP 인스타그램 채널 성과 분석 리포트",
          f"  분석 기간: {date_start} ~ {date_end}", f"  총 게시물: {total_posts}개", "="*60]
h("1. 게시물 유형별 성과 분석")
sub("유형별 게시 건수 및 평균 지표")
for t,r in type_agg.iterrows():
    lines.append(f"  [{t}] {int(r['게시수'])}건 | 도달 {int(r['평균도달']):,} | 저장 {r['평균저장']:.1f} | 공유 {r['평균공유']:.1f} | 댓글 {r['평균댓글']:.1f} | 참여율 {r['평균참여율']:.2f}%")
sub("KEY FINDINGS")
lines += [f"  ✅ 도달력 최강 → [{best_type_reach}] (평균 {int(type_agg.loc[best_type_reach,'평균도달']):,}명)",
          f"  ✅ 참여율 최강 → [{best_type_engage}] (평균 {type_agg.loc[best_type_engage,'평균참여율']:.2f}%)",
          f"  ✅ 저장력 최강 → [{best_type_save}] (평균 {type_agg.loc[best_type_save,'평균저장']:.1f}회)"]
h("2. 요일별 성과")
for d,r in day_agg.iterrows():
    lines.append(f"  {d}요일{'★' if d==best_day_reach else ' '} | {int(r['게시수'])}건 | 도달 {int(r['평균도달']):,} | 참여율 {r['평균참여율']:.2f}%")
sub("KEY FINDINGS")
lines += [f"  ✅ 최고 도달 요일 → [{best_day_reach}요일]", f"  ✅ 최고 참여율 요일 → [{best_day_engage}요일]", f"  ⚠️  최저 도달 요일 → [{worst_day_reach}요일]"]
h("3. 골든타임")
for hr,r in hour_agg.sort_index().iterrows():
    lines.append(f"  {hr:02d}시{'⭐' if hr in top_hours else ' '} | {int(r['게시수'])}건 | 도달 {int(r['평균도달']):,} | 참여율 {r['평균참여율']:.2f}%")
sub("KEY FINDINGS")
lines += [f"  ✅ 참여율 골든타임 → {', '.join([f'{h:02d}시' for h in top_hours])}",
          f"  ✅ 도달 골든타임   → {', '.join([f'{h:02d}시' for h in top_hours_reach])}",
          f"  ⚠️  최저 시간대    → [{worst_hour:02d}시]"]
lines += ["\n"+"="*60, "  ※ 메타 비즈니스 스위트 인사이트 자동 분석 리포트", "="*60+"\n"]

with open(REPORT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print(f"[리포트 저장] {REPORT_TXT}")

# ── 6. HTML 리포트 ──────────────────────────────────────────────────────────────

def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

b64_type = img_b64(CHART_TYPE)
b64_week = img_b64(CHART_WEEK)
b64_hour = img_b64(CHART_HOUR)

# ── CSS (일반 문자열 — 중괄호 이스케이프 불필요) ──────────────────────────────────
CSS = """
*,*::before,*::after { box-sizing: border-box; margin: 0; padding: 0; }
html { font-size: 16px; }
body {
  font-family: 'Noto Sans KR', -apple-system, BlinkMacSystemFont, sans-serif;
  background: #0b0f19;
  color: #ffffff;
  line-height: 1.6;
  letter-spacing: -.02em;
  min-height: 100vh;
}
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0b0f19; }
::-webkit-scrollbar-thumb { background: #1e2d45; border-radius: 3px; }

/* KPI 카드 */
.kpi-card {
  background: #161c2d;
  border: 1px solid #1e2d45;
  border-radius: 14px;
  padding: 22px 20px 18px;
  transition: border-color .2s, transform .2s;
}
.kpi-card:hover { border-color: #2d4a6e; transform: translateY(-3px); }

/* 테이블 */
table { width: 100%; border-collapse: collapse; }
tr:last-child td { border-bottom: none !important; }

.trow { transition: background .15s; cursor: default; }
.trow:hover { background: #1a2744 !important; }

/* 숫자 값 hover 확대 */
.num-val {
  display: inline-block;
  transition: transform .18s ease, color .18s ease;
}
.trow:hover .num-val {
  transform: scale(1.12);
  color: #93c5fd !important;
}

/* 차트 이미지 */
.chart-wrap {
  transition: transform .2s ease, box-shadow .2s ease;
  border-radius: 10px;
  overflow: hidden;
  cursor: zoom-in;
}
.chart-wrap:hover {
  transform: scale(1.012);
  box-shadow: 0 8px 36px rgba(59,130,246,.22);
}
.chart-img {
  width: 100%;
  display: block;
  border-radius: 10px;
}

/* 라이트박스 */
#lightbox {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(0,0,0,.92);
  backdrop-filter: blur(6px);
  z-index: 9999;
  align-items: center;
  justify-content: center;
  cursor: zoom-out;
}
#lb-img {
  max-width: 90vw;
  max-height: 88vh;
  border-radius: 12px;
  cursor: default;
  box-shadow: 0 28px 80px rgba(0,0,0,.7);
  transition: opacity .2s;
}
#lb-close {
  position: absolute;
  top: 20px;
  right: 24px;
  background: rgba(22,28,45,.95);
  color: #94a3b8;
  border: 1px solid #1e2d45;
  width: 40px; height: 40px;
  border-radius: 50%;
  font-size: 1.2rem;
  line-height: 1;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background .15s, color .15s;
}
#lb-close:hover { background: #1e3a5f; color: #ffffff; }

/* 인스타그램 임베드 래퍼 */
.ig-embed-wrap {
  background: #0f1929;
  border: 1px solid #1e2d45;
  border-radius: 12px;
  padding: 12px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  align-items: center;
}

@media print {
  body { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  #lightbox { display: none !important; }
}
"""

# ── JS (일반 문자열) ─────────────────────────────────────────────────────────────
JS = """
function openLightbox(img) {
  var lbImg = document.getElementById('lb-img');
  lbImg.src = img.src;
  var lb = document.getElementById('lightbox');
  lb.style.display = 'flex';
  document.body.style.overflow = 'hidden';
}
function closeLightbox() {
  document.getElementById('lightbox').style.display = 'none';
  document.body.style.overflow = '';
}
document.addEventListener('keydown', function(e) {
  if (e.key === 'Escape') closeLightbox();
});
function downloadCSV() {
  var bom = '﻿';
  var blob = new Blob([bom + window._csvData], {type: 'text/csv;charset=utf-8;'});
  var url = URL.createObjectURL(blob);
  var a = document.createElement('a');
  a.href = url;
  a.download = 'ballop_instagram_raw_data.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
"""

# ── 인사이트 카드 빌더 ────────────────────────────────────────────────────────────
def pos_card(title, desc):
    return (
        '<div style="border-left:2px solid #3b82f6;padding:0 0 0 14px;margin-bottom:20px">'
        f'<p style="font-weight:700;color:#3b82f6;font-size:.85rem;letter-spacing:-.025em;margin:0 0 5px">{title}</p>'
        f'<p style="color:#94a3b8;font-size:.8rem;line-height:1.85;letter-spacing:-.015em;margin:0">{desc}</p>'
        '</div>'
    )

def neg_card(title, desc):
    return (
        '<div style="border-left:2px solid #ef4444;padding:0 0 0 14px;margin-bottom:20px">'
        f'<p style="font-weight:700;color:#ef4444;font-size:.85rem;letter-spacing:-.025em;margin:0 0 5px">{title}</p>'
        f'<p style="color:#94a3b8;font-size:.8rem;line-height:1.85;letter-spacing:-.015em;margin:0">{desc}</p>'
        '</div>'
    )

slide_save  = type_agg.loc["슬라이드","평균저장"]  if "슬라이드" in type_agg.index else 0
slide_share = type_agg.loc["슬라이드","평균공유"]  if "슬라이드" in type_agg.index else 0
slide_cmt   = type_agg.loc["슬라이드","평균댓글"]  if "슬라이드" in type_agg.index else 0
reels_cnt   = int(type_agg.loc["릴스","게시수"])   if "릴스"    in type_agg.index else 0

positives_html = (
    pos_card(f'📌 [{best_type_engage}] 포맷이 참여율 {type_agg.loc[best_type_engage,"평균참여율"]:.2f}%로 최강',
             "저장·공유 유도력이 높아 인스타그램 알고리즘 노출에 유리합니다.") +
    pos_card(f'📌 [{best_day_reach}요일]이 평균 도달 {int(day_agg.loc[best_day_reach,"평균도달"]):,}명으로 1위',
             "핵심 콘텐츠 발행 요일로 우선 배치하면 노출을 극대화할 수 있습니다.") +
    pos_card(f'📌 참여율 골든타임 {", ".join([f"{h:02d}시" for h in top_hours])} 확인',
             "이 시간대 업로드 시 팔로워 반응이 집중되며, 초기 인게이지먼트가 노출에 직결됩니다.") +
    pos_card(f'📌 [슬라이드]가 저장 {slide_save:.1f}회·공유 {slide_share:.1f}회·댓글 {slide_cmt:.1f}회 모두 압도적 1위',
             "정보성·교육형 콘텐츠를 슬라이드로 제작하면 저장율 기반 알고리즘 점수 축적에 효과적입니다.")
)

negatives_html = (
    neg_card(f'⚠️ 릴스 발행 빈도 부족 — 전체 {total_posts}건 중 {reels_cnt}건({reels_cnt/total_posts*100:.0f}%)',
             "인스타그램 알고리즘은 릴스를 우선 노출합니다. 주 1회 이상 정기 발행 목표를 설정하세요.") +
    neg_card(f'⚠️ [{worst_day_reach}요일] 평균 도달 {int(day_agg.loc[worst_day_reach,"평균도달"]):,}명으로 최저',
             "중요도 낮은 콘텐츠나 A/B 테스트용 포스팅으로 활용하고, 핵심 콘텐츠는 배제하는 것을 권장합니다.") +
    neg_card(f'⚠️ [{worst_hour:02d}시] 참여율 {hour_agg.loc[worst_hour,"평균참여율"]:.2f}%로 최저',
             "업로드 스케줄에서 해당 시간대를 제거하세요. 팔로워 활동 시간대와 불일치합니다.") +
    neg_card('⚠️ 전반적인 댓글 수 저조',
             "게시물 본문에 질문형 카피를 포함하거나 댓글 이벤트를 통해 커뮤니티 참여를 유도하세요.")
)

# ── 테이블 행 스타일 상수 ─────────────────────────────────────────────────────────
_TD_BASE = "padding:13px 18px;border-bottom:1px solid #1e2d45;font-size:.83rem;letter-spacing:-.01em"
TH  = f'style="padding:11px 18px;text-align:left;font-size:.7rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#4b5d78;background:#1a2236;position:sticky;top:0"'
THC = f'style="padding:11px 18px;text-align:center;font-size:.7rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:#4b5d78;background:#1a2236;position:sticky;top:0"'
TD  = f'style="{_TD_BASE};color:#94a3b8"'
TDC = f'style="{_TD_BASE};color:#94a3b8;text-align:center"'
TDW = f'style="{_TD_BASE};color:#ffffff;font-weight:600"'
TDWC= f'style="{_TD_BASE};color:#ffffff;font-weight:600;text-align:center"'
TDBC= f'style="{_TD_BASE};color:#3b82f6;font-weight:700;text-align:center"'
TDGC= f'style="{_TD_BASE};color:#34d399;font-weight:600;text-align:center"'

def badge_type(t):
    c = {"슬라이드":"background:#1e1b4b;color:#a5b4fc","릴스":"background:#3f0012;color:#fda4af","이미지":"background:#431407;color:#fdba74"}
    s = c.get(t,"background:#1e293b;color:#94a3b8")
    return f'<span style="{s};padding:3px 10px;border-radius:20px;font-size:.7rem;font-weight:700">{t}</span>'

# 유형 테이블
type_rows = ""
for t in [x for x in ["슬라이드","릴스","이미지"] if x in type_agg.index]:
    r = type_agg.loc[t]
    is_best = (t == best_type_engage)
    rbg = "background:#0f1929" if is_best else ""
    best_tag = ' <span style="background:#1e3a5f;color:#3b82f6;padding:2px 8px;border-radius:12px;font-size:.65rem;font-weight:700;margin-left:6px">BEST</span>' if is_best else ""
    type_rows += (
        f'<tr class="trow" style="{rbg}">'
        f'<td {TD}>{badge_type(t)}{best_tag}</td>'
        f'<td {TDC}><span class="num-val">{int(r["게시수"])}</span></td>'
        f'<td {TDWC}><span class="num-val">{int(r["평균도달"]):,}</span></td>'
        f'<td {TDGC}><span class="num-val">{r["평균저장"]:.1f}</span></td>'
        f'<td {TDBC}><span class="num-val">{r["평균공유"]:.1f}</span></td>'
        f'<td style="{_TD_BASE};color:#f87171;font-weight:600;text-align:center"><span class="num-val">{r["평균댓글"]:.1f}</span></td>'
        f'<td style="{_TD_BASE};text-align:center"><span style="background:#1e3a5f;color:#3b82f6;padding:4px 10px;border-radius:20px;font-size:.8rem;font-weight:700" class="num-val">{r["평균참여율"]:.2f}%</span></td>'
        f'</tr>'
    )

# 요일 테이블
day_rows = ""
for d, r in day_agg.iterrows():
    is_best  = (d == best_day_reach)
    is_worst = (d == worst_day_reach)
    rbg = "background:#0f1929" if is_best else ("background:#1a0e0e" if is_worst else "")
    tag = ""
    if is_best:
        tag = ' <span style="background:#1e3a5f;color:#3b82f6;padding:2px 8px;border-radius:12px;font-size:.65rem;font-weight:700;margin-left:6px">최고 도달</span>'
    elif is_worst:
        tag = ' <span style="background:#3f1010;color:#ef4444;padding:2px 8px;border-radius:12px;font-size:.65rem;font-weight:700;margin-left:6px">최저 도달</span>'
    day_rows += (
        f'<tr class="trow" style="{rbg}">'
        f'<td {TDW}>{d}요일{tag}</td>'
        f'<td {TDC}><span class="num-val">{int(r["게시수"])}</span></td>'
        f'<td {TDWC}><span class="num-val">{int(r["평균도달"]):,}</span></td>'
        f'<td {TDBC}><span class="num-val">{r["평균참여율"]:.2f}%</span></td>'
        f'<td {TDGC}><span class="num-val">{r["평균저장"]:.1f}</span></td>'
        f'</tr>'
    )

# 시간대 테이블
hour_rows = ""
for hr, r in hour_agg.sort_index().iterrows():
    is_golden  = hr in top_hours
    is_worst_h = (hr == worst_hour)
    rbg = "background:#0f1929" if is_golden else ("background:#1a0e0e" if is_worst_h else "")
    tag = ""
    if is_golden:
        rank = top_hours.index(hr)+1
        tag = f' <span style="background:#1e3a5f;color:#3b82f6;padding:2px 8px;border-radius:12px;font-size:.65rem;font-weight:700;margin-left:6px">골든타임 #{rank}</span>'
    elif is_worst_h:
        tag = ' <span style="background:#3f1010;color:#ef4444;padding:2px 8px;border-radius:12px;font-size:.65rem;font-weight:700;margin-left:6px">최저</span>'
    hour_rows += (
        f'<tr class="trow" style="{rbg}">'
        f'<td {TDW}>{hr:02d}:00{tag}</td>'
        f'<td {TDC}><span class="num-val">{int(r["게시수"])}</span></td>'
        f'<td {TDWC}><span class="num-val">{int(r["평균도달"]):,}</span></td>'
        f'<td {TDBC}><span class="num-val">{r["평균참여율"]:.2f}%</span></td>'
        f'<td {TDGC}><span class="num-val">{r["평균저장"]:.1f}</span></td>'
        f'</tr>'
    )

# ── 인스타그램 임베드 HTML ────────────────────────────────────────────────────────
def make_embed(url, post_type, reach, engage):
    return (
        '<div class="ig-embed-wrap">'
        f'<p style="font-size:.7rem;font-weight:600;color:#4b5d78;letter-spacing:.06em;text-transform:uppercase;margin-bottom:8px">'
        f'{post_type} &nbsp;·&nbsp; 도달 <span style="color:#3b82f6">{int(reach):,}명</span>'
        f' &nbsp;·&nbsp; 참여율 <span style="color:#3b82f6">{engage:.2f}%</span>'
        f'</p>'
        f'<blockquote class="instagram-media"'
        f'  data-instgrm-permalink="{url}"'
        f'  data-instgrm-version="14"'
        f'  style="border:0;border-radius:8px;width:100%;min-width:0;margin:0 auto">'
        f'  <div style="padding:12px;text-align:center">'
        f'    <a href="{url}" target="_blank" rel="noopener"'
        f'       style="color:#3b82f6;font-size:.8rem">Instagram에서 보기 ↗</a>'
        f'  </div>'
        f'</blockquote>'
        f'</div>'
    )

# ── 임베드 3행 그룹 빌더 ─────────────────────────────────────────────────────────
def make_embed_row(df_sub, label, accent):
    cards = "".join(
        make_embed(r["고유 링크"], r["게시물 유형"], r["도달"], r["참여율"])
        for _, r in df_sub.iterrows()
    )
    return (
        f'<div style="margin-bottom:36px">'
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:14px">'
        f'<span style="width:3px;height:16px;background:{accent};border-radius:2px;display:inline-block"></span>'
        f'<p style="font-size:.72rem;font-weight:700;color:{accent};letter-spacing:.1em;text-transform:uppercase">{label}</p>'
        f'</div>'
        f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px">{cards}</div>'
        f'</div>'
    )

embeds_html = (
    make_embed_row(embed_new3,   "NEW — 최근 발행 3개",   "#60a5fa") +
    make_embed_row(embed_best3,  "BEST — 도달 상위 3개",  "#3b82f6") +
    make_embed_row(embed_worst3, "WORST — 도달 하위 3개", "#ef4444")
)

# ── RAW DATA 테이블 (도달 상위 30개) ────────────────────────────────────────────
_RD = "padding:11px 16px;border-bottom:1px solid #1e2d45;font-size:.78rem;letter-spacing:-.015em"
RD_TH  = f'style="{_RD};color:#4b5d78;font-weight:600;text-align:left;background:#1a2236;position:sticky;top:0;white-space:nowrap"'
RD_THC = f'style="{_RD};color:#4b5d78;font-weight:600;text-align:center;background:#1a2236;position:sticky;top:0;white-space:nowrap"'

raw_top30  = df.nlargest(30, "도달").reset_index(drop=True)
raw_rows   = ""
csv_lines  = ["게시일,콘텐츠 유형,도달 수,저장 수,공유 수,댓글 수,참여율"]
for i, r in raw_top30.iterrows():
    row_bg  = "background:#0f1929" if i % 2 == 0 else ""
    eng_str = "N/A" if pd.isna(r["참여율"]) else f'{r["참여율"]:.2f}%'
    dt_str  = r["게시 시간"].strftime("%Y.%m.%d %H:%M")
    raw_rows += (
        f'<tr class="trow" style="{row_bg}">'
        f'<td style="{_RD};color:#94a3b8;white-space:nowrap">{dt_str}</td>'
        f'<td style="{_RD};color:#94a3b8">{r["게시물 유형"]}</td>'
        f'<td style="{_RD};color:#ffffff;font-weight:600;text-align:center"><span class="num-val">{int(r["도달"]):,}</span></td>'
        f'<td style="{_RD};color:#34d399;text-align:center"><span class="num-val">{int(r["저장"])}</span></td>'
        f'<td style="{_RD};color:#3b82f6;text-align:center"><span class="num-val">{int(r["공유"])}</span></td>'
        f'<td style="{_RD};color:#f87171;text-align:center"><span class="num-val">{int(r["댓글"])}</span></td>'
        f'<td style="{_RD};color:#3b82f6;font-weight:700;text-align:center"><span class="num-val">{eng_str}</span></td>'
        f'</tr>'
    )
    csv_lines.append(f'{dt_str},{r["게시물 유형"]},{int(r["도달"])},{int(r["저장"])},{int(r["공유"])},{int(r["댓글"])},{eng_str}')

csv_data_js = json.dumps("\n".join(csv_lines))

generated_at = datetime.now().strftime("%Y년 %m월 %d일 %H:%M")
IG_LINK = "https://www.instagram.com/ballop_official?utm_source=ig_web_button_share_sheet&igsh=ZDNlZDc0MzIxNw=="

# 공통 인라인 스타일 상수
CARD   = "background:#161c2d;border-radius:14px;border:1px solid #1e2d45;overflow:hidden"
CARD_P = "background:#161c2d;border-radius:14px;border:1px solid #1e2d45;padding:26px 26px 22px"
SEC_T  = "font-size:1rem;font-weight:700;color:#ffffff;letter-spacing:-.03em;margin:0 0 16px"
SUB_L  = "font-size:.7rem;font-weight:600;color:#4b5d78;letter-spacing:.06em;text-transform:uppercase;margin:0 0 6px"

html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1.0"/>
  <title>BALLOP Instagram 성과 리포트</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="preconnect" href="https://fonts.googleapis.com"/>
  <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600;700;800&display=swap" rel="stylesheet"/>
  <style>{CSS}</style>
</head>
<body>

<!-- ══ LIGHTBOX ════════════════════════════════════════════════════════════════ -->
<div id="lightbox" onclick="closeLightbox()">
  <button id="lb-close" onclick="closeLightbox()" title="닫기">✕</button>
  <img id="lb-img" src="" alt="차트 확대" onclick="event.stopPropagation()"/>
</div>

<!-- ══ HEADER ══════════════════════════════════════════════════════════════════ -->
<div style="background:#0b0f19;border-bottom:1px solid #1e2d45;padding:48px 0 40px">
  <div style="max-width:1200px;margin:0 auto;padding:0 32px">
    <div style="display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:16px">
      <div>
        <p style="font-size:.7rem;font-weight:600;color:#3b82f6;letter-spacing:.1em;text-transform:uppercase;margin-bottom:10px">
          Instagram Channel Performance Report
        </p>
        <h1 style="font-size:2rem;font-weight:800;letter-spacing:-.04em;line-height:1.2;margin-bottom:10px">
          @ballop_official
          <span style="display:block;font-size:1.15rem;font-weight:600;color:#94a3b8;margin-top:6px;letter-spacing:-.03em">
            인스타그램 채널 성과 분석 리포트
          </span>
        </h1>
        <p style="font-size:.8rem;color:#4b5d78;letter-spacing:-.01em">
          분석 기간&nbsp;
          <span style="color:#94a3b8;font-weight:600">{date_start} ~ {date_end}</span>
          &nbsp;·&nbsp; 총&nbsp;
          <span style="color:#3b82f6;font-weight:700">{total_posts}개</span>
          &nbsp;게시물 기준
        </p>
      </div>
      <p style="font-size:.72rem;color:#2d3f56;text-align:right;letter-spacing:-.01em">
        Generated {generated_at}<br/>Powered by Meta Business Suite Insights
      </p>
    </div>
  </div>
</div>

<div style="max-width:1200px;margin:0 auto;padding:40px 32px 0">

  <!-- ══ KPI 카드 (모든 핵심 숫자 블루 통일) ════════════════════════════════════ -->
  <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:14px;margin-bottom:32px">

    <div class="kpi-card">
      <p style="{SUB_L}">총 게시물</p>
      <p style="font-size:2.1rem;font-weight:800;letter-spacing:-.04em;color:#3b82f6;margin:4px 0 2px">{total_posts}</p>
      <p style="font-size:.72rem;color:#4b5d78">건</p>
    </div>

    <div class="kpi-card">
      <p style="{SUB_L}">평균 도달</p>
      <p style="font-size:2.1rem;font-weight:800;letter-spacing:-.04em;color:#3b82f6;margin:4px 0 2px">{int(avg_reach):,}</p>
      <p style="font-size:.72rem;color:#4b5d78">명 / 게시물</p>
    </div>

    <div class="kpi-card">
      <p style="{SUB_L}">평균 참여율</p>
      <p style="font-size:2.1rem;font-weight:800;letter-spacing:-.04em;color:#3b82f6;margin:4px 0 2px">{avg_engage:.2f}%</p>
      <p style="font-size:.72rem;color:#4b5d78">좋아요+댓글+공유+저장 / 도달</p>
    </div>

    <div class="kpi-card">
      <p style="{SUB_L}">베스트 요일</p>
      <p style="font-size:2.1rem;font-weight:800;letter-spacing:-.04em;color:#3b82f6;margin:4px 0 2px">{best_day_reach}요일</p>
      <p style="font-size:.72rem;color:#4b5d78">도달 {int(day_agg.loc[best_day_reach,"평균도달"]):,}명</p>
    </div>

    <div class="kpi-card">
      <p style="{SUB_L}">골든 타임</p>
      <p style="font-size:2.1rem;font-weight:800;letter-spacing:-.04em;color:#3b82f6;margin:4px 0 2px">{top_hours[0]:02d}시</p>
      <p style="font-size:.72rem;color:#4b5d78">참여율 {hour_agg.loc[top_hours[0],"평균참여율"]:.2f}%</p>
    </div>

  </div>

  <!-- ══ INSIGHT CARDS ══════════════════════════════════════════════════════════ -->
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-bottom:32px">
    <div style="{CARD_P}">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:22px">
        <span style="width:3px;height:18px;background:#3b82f6;border-radius:2px;display:inline-block;flex-shrink:0"></span>
        <h2 style="font-size:.95rem;font-weight:700;color:#ffffff;letter-spacing:-.03em">긍정 포인트 — 잘 되고 있는 것</h2>
      </div>
      {positives_html}
    </div>
    <div style="{CARD_P}">
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:22px">
        <span style="width:3px;height:18px;background:#ef4444;border-radius:2px;display:inline-block;flex-shrink:0"></span>
        <h2 style="font-size:.95rem;font-weight:700;color:#ffffff;letter-spacing:-.03em">개선 포인트 — 액션이 필요한 것</h2>
      </div>
      {negatives_html}
    </div>
  </div>

  <!-- ══ 추천 전략 배너 ══════════════════════════════════════════════════════════ -->
  <div style="background:#0f1929;border:1px solid #1e3a5f;border-radius:14px;padding:22px 26px;margin-bottom:32px;display:flex;align-items:flex-start;gap:18px">
    <div style="background:#1e3a5f;border-radius:10px;padding:10px 12px;flex-shrink:0"><span style="font-size:1.3rem">📌</span></div>
    <div>
      <p style="font-size:.7rem;font-weight:600;color:#3b82f6;letter-spacing:.08em;text-transform:uppercase;margin-bottom:6px">추천 업로드 최적 조합</p>
      <p style="font-size:.95rem;font-weight:700;color:#ffffff;letter-spacing:-.03em;line-height:1.6">
        <span style="color:#3b82f6">[{best_type_engage}]</span>&nbsp;포맷 ＋
        <span style="color:#3b82f6">&nbsp;[{best_day_reach}요일]</span>&nbsp;＋
        <span style="color:#3b82f6">&nbsp;{top_hours[0]:02d}시~{top_hours[0]+1:02d}시</span>
        <span style="color:#94a3b8;font-weight:500;font-size:.85rem">&nbsp;업로드 → 도달·참여율 동시 극대화</span>
      </p>
      <p style="font-size:.78rem;color:#4b5d78;margin-top:6px;letter-spacing:-.01em">
        릴스 주 1회 이상 정기 발행 목표 설정 권장 &nbsp;·&nbsp; 슬라이드로 정보형 저장 콘텐츠 강화
      </p>
    </div>
  </div>

  <!-- ══ 유형별 테이블 ═══════════════════════════════════════════════════════════ -->
  <div style="{CARD};margin-bottom:20px">
    <div style="padding:20px 24px 14px;border-bottom:1px solid #1e2d45;display:flex;align-items:center;justify-content:space-between">
      <h2 style="{SEC_T}">📊 게시물 유형별 성과 비교</h2>
      <span style="font-size:.7rem;color:#4b5d78">* 참여율 = (좋아요+댓글+공유+저장) ÷ 도달 × 100</span>
    </div>
    <div style="overflow-x:auto">
      <table>
        <thead>
          <tr>
            <th {TH}>유형</th><th {THC}>게시수</th><th {THC}>평균 도달</th>
            <th {THC}>평균 저장</th><th {THC}>평균 공유</th><th {THC}>평균 댓글</th><th {THC}>평균 참여율</th>
          </tr>
        </thead>
        <tbody>{type_rows}</tbody>
      </table>
    </div>
  </div>

  <!-- ══ 유형별 차트 (라이트박스 적용) ════════════════════════════════════════════ -->
  <div style="{CARD_P};margin-bottom:32px">
    <h2 style="{SEC_T}">📈 게시물 유형별 성과 차트 <span style="font-size:.7rem;font-weight:400;color:#4b5d78;margin-left:8px">클릭하면 확대됩니다</span></h2>
    <div class="chart-wrap" onclick="openLightbox(this.querySelector('img'))">
      <img src="data:image/png;base64,{b64_type}" alt="유형별 성과 차트" class="chart-img"/>
    </div>
  </div>

  <!-- ══ 요일별 테이블 + 차트 ═══════════════════════════════════════════════════ -->
  <div style="display:grid;grid-template-columns:2fr 3fr;gap:20px;margin-bottom:20px">
    <div style="{CARD}">
      <div style="padding:20px 24px 14px;border-bottom:1px solid #1e2d45">
        <h2 style="{SEC_T}">📅 요일별 성과 비교</h2>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead>
            <tr><th {TH}>요일</th><th {THC}>건수</th><th {THC}>평균 도달</th><th {THC}>참여율</th><th {THC}>저장</th></tr>
          </thead>
          <tbody>{day_rows}</tbody>
        </table>
      </div>
    </div>
    <div style="{CARD_P}">
      <h2 style="{SEC_T}">요일별 성과 차트 <span style="font-size:.7rem;font-weight:400;color:#4b5d78;margin-left:8px">클릭하면 확대됩니다</span></h2>
      <div class="chart-wrap" onclick="openLightbox(this.querySelector('img'))">
        <img src="data:image/png;base64,{b64_week}" alt="요일별 성과 차트" class="chart-img"/>
      </div>
    </div>
  </div>

  <!-- ══ 시간대별 차트 + 테이블 ════════════════════════════════════════════════ -->
  <div style="display:grid;grid-template-columns:3fr 2fr;gap:20px;margin-bottom:40px">
    <div style="{CARD_P}">
      <h2 style="{SEC_T}">⏰ 골든타임 차트 <span style="font-size:.7rem;font-weight:400;color:#4b5d78;margin-left:8px">클릭하면 확대됩니다</span></h2>
      <div class="chart-wrap" onclick="openLightbox(this.querySelector('img'))">
        <img src="data:image/png;base64,{b64_hour}" alt="시간대별 성과 차트" class="chart-img"/>
      </div>
    </div>
    <div style="{CARD}">
      <div style="padding:20px 24px 14px;border-bottom:1px solid #1e2d45">
        <h2 style="{SEC_T}">⏰ 시간대별 성과 비교</h2>
        <p style="font-size:.72rem;color:#4b5d78;margin-top:4px">🌟 = 참여율 골든타임 TOP 3</p>
      </div>
      <div style="overflow-x:auto;max-height:460px;overflow-y:auto">
        <table>
          <thead>
            <tr><th {TH}>시간대</th><th {THC}>건수</th><th {THC}>평균 도달</th><th {THC}>참여율</th><th {THC}>저장</th></tr>
          </thead>
          <tbody>{hour_rows}</tbody>
        </table>
      </div>
    </div>
  </div>

</div><!-- /max-w -->

<!-- ══ 인스타그램 피드 임베드 (3행) ══════════════════════════════════════════════ -->
<div style="background:#0d1320;border-top:1px solid #1e2d45;padding:48px 32px">
  <div style="max-width:1200px;margin:0 auto">

    <div style="margin-bottom:32px">
      <p style="font-size:.7rem;font-weight:600;color:#3b82f6;letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px">
        Live Preview
      </p>
      <h2 style="font-size:1.15rem;font-weight:700;color:#ffffff;letter-spacing:-.03em;margin-bottom:4px">
        @ballop_official 콘텐츠 미리보기
      </h2>
      <p style="font-size:.8rem;color:#4b5d78;letter-spacing:-.01em">
        최신 게시물 / 도달 Best 3 / 도달 Worst 3 — 인스타그램 공식 임베드
      </p>
    </div>

    {embeds_html}

  </div>
</div>

<!-- ══ FOOTER ═══════════════════════════════════════════════════════════════════ -->
<div style="background:#161c2d;border-top:1px solid #1e2d45;padding:36px 32px">
  <div style="max-width:1200px;margin:0 auto;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:20px">
    <div>
      <p style="font-size:.95rem;font-weight:700;color:#ffffff;letter-spacing:-.03em;margin-bottom:5px">@ballop_official</p>
      <p style="font-size:.75rem;color:#4b5d78;letter-spacing:-.01em">
        본 리포트는 메타 비즈니스 스위트 인사이트 데이터를 기반으로 자동 생성되었습니다.<br/>
        Generated {generated_at}
      </p>
    </div>
    <a href="{IG_LINK}"
       target="_blank"
       rel="noopener noreferrer"
       style="display:inline-flex;align-items:center;gap:8px;background:#1e3a5f;color:#3b82f6;font-size:.85rem;font-weight:700;letter-spacing:-.02em;padding:13px 22px;border-radius:10px;border:1px solid #2d5a9e;text-decoration:none;white-space:nowrap"
       onmouseover="this.style.background='#25497a'" onmouseout="this.style.background='#1e3a5f'">
      Ballop 공식 인스타그램 채널 바로가기
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>
        <polyline points="15 3 21 3 21 9"/>
        <line x1="10" y1="14" x2="21" y2="3"/>
      </svg>
    </a>
  </div>
</div>

<!-- ══ RAW DATA 테이블 ════════════════════════════════════════════════════════════ -->
<div style="background:#0b0f19;border-top:1px solid #1e2d45;padding:48px 32px">
  <div style="max-width:1200px;margin:0 auto">

    <div style="margin-bottom:24px;display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:12px">
      <div>
        <p style="font-size:.7rem;font-weight:600;color:#3b82f6;letter-spacing:.1em;text-transform:uppercase;margin-bottom:8px">
          Raw Data
        </p>
        <h2 style="font-size:1.15rem;font-weight:700;color:#ffffff;letter-spacing:-.03em;margin-bottom:4px">
          원본 콘텐츠 성과 통계 — 도달 상위 30개 게시물
        </h2>
        <p style="font-size:.8rem;color:#4b5d78;letter-spacing:-.01em">
          meta_insight_data.csv 원본 기준 · 도달 수 내림차순 정렬
        </p>
      </div>
      <button onclick="downloadCSV()"
        style="display:inline-flex;align-items:center;gap:7px;background:#1e3a5f;color:#3b82f6;font-size:.82rem;font-weight:700;letter-spacing:-.02em;padding:11px 18px;border-radius:10px;border:1px solid #2d5a9e;cursor:pointer;white-space:nowrap;transition:background .15s;flex-shrink:0;margin-top:4px"
        onmouseover="this.style.background='#25497a'" onmouseout="this.style.background='#1e3a5f'">
        데이터 다운로드
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="7 10 12 15 17 10"/>
          <line x1="12" y1="15" x2="12" y2="3"/>
        </svg>
        <span style="font-size:.75rem;opacity:.7">.csv</span>
      </button>
    </div>

    <div style="background:#161c2d;border:1px solid #1e2d45;border-radius:14px;overflow:hidden">
      <div style="overflow-x:auto;max-height:560px;overflow-y:auto">
        <table style="width:100%;border-collapse:collapse">
          <thead>
            <tr>
              <th {RD_TH}>게시일</th>
              <th {RD_TH}>콘텐츠 유형</th>
              <th {RD_THC}>도달 수</th>
              <th {RD_THC}>저장 수</th>
              <th {RD_THC}>공유 수</th>
              <th {RD_THC}>댓글 수</th>
              <th {RD_THC}>참여율</th>
            </tr>
          </thead>
          <tbody>{raw_rows}</tbody>
        </table>
      </div>
    </div>

  </div>
</div>

<!-- ══ 인스타그램 임베드 스크립트 + CSV 데이터 주입 ═══════════════════════════════ -->
<script>window._csvData = {csv_data_js};</script>
<script async src="https://www.instagram.com/embed.js"></script>
<script>{JS}</script>

</body>
</html>"""

with open(REPORT_HTML, "w", encoding="utf-8") as f:
    f.write(html)
print(f"[HTML 리포트 저장] {REPORT_HTML}")
print("\n✅ 모든 파일 생성 완료!")
print(f"   - {REPORT_HTML}")
print(f"   - {REPORT_TXT}")
print(f"   - {CHART_TYPE}, {CHART_WEEK}, {CHART_HOUR}, {CHART_ALL}")

# ── 7. 웹 배포 자동화 (Netlify CLI → Vercel CLI 순서로 시도) ─────────────────────
def deploy_to_web(deploy_dir, html_file="report.html"):
    B  = "\033[1m"
    BL = "\033[94m"
    GR = "\033[92m"
    RD = "\033[91m"
    YL = "\033[93m"
    RS = "\033[0m"

    print(f"\n{'='*58}")
    print(f"  🚀 웹 배포 자동화")
    print(f"{'='*58}")

    def try_netlify():
        cli = shutil.which("netlify") or shutil.which("netlify.cmd")
        if not cli:
            npm = shutil.which("npm")
            if not npm:
                return None, "npm 없음"
            print(f"  {YL}📦 netlify-cli 설치 중 (최초 1회)...{RS}")
            r = subprocess.run([npm, "install", "-g", "netlify-cli"],
                               capture_output=True, text=True, timeout=120)
            cli = shutil.which("netlify") or shutil.which("netlify.cmd")
            if not cli:
                return None, f"설치 실패: {r.stderr[:120]}"

        # 로그인 상태 확인
        st = subprocess.run([cli, "status"], capture_output=True, text=True, timeout=20)
        if "not authenticated" in (st.stdout + st.stderr).lower():
            print(f"  {YL}🔐 Netlify 로그인이 필요합니다. 브라우저를 확인해 주세요...{RS}")
            subprocess.run([cli, "login"], timeout=120)

        print(f"  📤 Netlify 배포 중...")
        r = subprocess.run(
            [cli, "deploy", "--dir", deploy_dir, "--prod"],
            capture_output=True, text=True, timeout=180
        )
        combined = r.stdout + r.stderr
        match = re.search(r'https://[^\s]+\.netlify\.app[^\s]*', combined)
        if match:
            return match.group(0).rstrip('/'), None
        if r.returncode != 0:
            return None, combined[-300:]
        return None, "URL 파싱 실패"

    def try_vercel():
        cli = shutil.which("vercel") or shutil.which("vercel.cmd")
        if not cli:
            npm = shutil.which("npm")
            if not npm:
                return None, "npm 없음"
            print(f"  {YL}📦 vercel CLI 설치 중 (최초 1회)...{RS}")
            subprocess.run([npm, "install", "-g", "vercel"],
                           capture_output=True, text=True, timeout=120)
            cli = shutil.which("vercel") or shutil.which("vercel.cmd")
            if not cli:
                return None, "설치 실패"

        print(f"  📤 Vercel 배포 중...")
        r = subprocess.run(
            [cli, "--yes", "--prod"],
            capture_output=True, text=True, timeout=180,
            cwd=deploy_dir
        )
        combined = r.stdout + r.stderr
        match = re.search(r'https://[^\s]+\.vercel\.app[^\s]*', combined)
        if match:
            return match.group(0).rstrip('/'), None
        return None, combined[-300:]

    # Netlify 우선 시도
    url, err = try_netlify()
    if not url:
        print(f"  {YL}⚠️  Netlify 실패 ({err[:60]}...) → Vercel 시도{RS}")
        url, err = try_vercel()

    if url:
        full_url = f"{url}/{html_file}"
        print(f"\n{GR}{'='*58}{RS}")
        print(f"{GR}  🎉 대시보드 배포 완료!{RS}")
        print(f"{B}{BL}  📎 공유 링크: {full_url}{RS}")
        print(f"{GR}{'='*58}{RS}")
        return full_url
    else:
        print(f"\n{RD}  ❌ 자동 배포 실패. 수동 배포 방법:{RS}")
        print(f"  {B}방법 1 (Netlify CLI):{RS}")
        print(f"    npm install -g netlify-cli && netlify login")
        print(f"    netlify deploy --dir '{deploy_dir}' --prod")
        print(f"  {B}방법 2 (Vercel CLI):{RS}")
        print(f"    npm install -g vercel && vercel login")
        print(f"    cd '{deploy_dir}' && vercel --yes --prod")
        print(f"  {B}방법 3 (Surge.sh):{RS}")
        print(f"    npm install -g surge")
        print(f"    surge '{deploy_dir}' ballop-report.surge.sh")
        return None

deploy_to_web(BASE_DIR)
