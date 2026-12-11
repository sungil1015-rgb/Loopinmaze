#!/usr/bin/env python3
"""Generate the reorganized, 100% self-contained single-file monochrome HTML report
(outputs/analysis/loop_wall_register_report.html):
  - Executive Summary (3 Core Claims) upfront
  - Part I: Spatial Register (Wall) — Sections 1, 2 (Figure 1), 3 (Iso-param + 100k vs 1M)
  - Part II: Pure Positionless Register (static_wall + R=8) — Sections 4, 5 (Figures 2 & 3)
  - Appendix A (collapsible <details>): L8 Local Position vs Global Path Length R^2
  - All 3 figures embedded directly as Base64 PNG Data URIs (0 external dependencies).
"""
from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_HTML = ROOT / "outputs/analysis/loop_wall_register_report.html"
VIZ_DIR = ROOT / "outputs/analysis/reg8_mech_viz"


def b64_png(name: str) -> str:
    data = base64.b64encode((VIZ_DIR / name).read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> None:
    fig1_uri = b64_png("fig0_sec2_8model_3seed_bw.png")
    fig2_uri = b64_png("fig_reg8_timewarp_and_cleanup.png")
    fig3_uri = b64_png("fig2_reg8_corridor_norm_maps.png")
    fig4_uri = b64_png("fig4_wall_t0_dual_state_bw.png")

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>2D Maze Loop 모델의 Register Token 실험 결과 정리 (3-시드 확정)</title>
  <style>
    :root {{
      --bg: #ffffff;
      --surface: #f7f7f7;
      --surface-alt: #efefef;
      --ink: #111111;
      --ink-muted: #525252;
      --ink-light: #737373;
      --line: #d4d4d4;
      --line-strong: #171717;
      --radius: 4px;
    }}

    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}

    body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", "Malgun Gothic", "Segoe UI", sans-serif;
      font-size: 14.5px;
      line-height: 1.66;
      -webkit-font-smoothing: antialiased;
    }}

    /* Sticky Top Navigation */
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(255, 255, 255, 0.96);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(4px);
    }}

    .topbar-inner {{
      max-width: 1020px;
      margin: 0 auto;
      padding: 10px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      flex-wrap: wrap;
    }}

    .brand {{
      font-size: 12px;
      font-weight: 800;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--ink);
    }}

    .nav-links {{
      display: flex;
      gap: 13px;
      flex-wrap: wrap;
      font-size: 12.5px;
    }}

    .nav-links a {{
      color: var(--ink-muted);
      text-decoration: none;
      padding: 2px 3px;
      border-bottom: 1px solid transparent;
      transition: color 0.15s, border-color 0.15s;
    }}

    .nav-links a:hover {{
      color: var(--ink);
      border-bottom-color: var(--ink);
    }}

    .container {{
      max-width: 1020px;
      margin: 0 auto;
      padding: 38px 24px 72px;
    }}

    /* Document Header */
    header.doc-header {{
      border-bottom: 2px solid var(--line-strong);
      padding-bottom: 22px;
      margin-bottom: 24px;
    }}

    .doc-kicker {{
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.12em;
      text-transform: uppercase;
      color: var(--ink-muted);
      margin-bottom: 8px;
    }}

    h1 {{
      margin: 0 0 12px;
      font-size: 27px;
      line-height: 1.3;
      letter-spacing: -0.02em;
      font-weight: 800;
      color: var(--ink);
    }}

    .doc-lead {{
      margin: 0 0 16px;
      color: var(--ink-muted);
      font-size: 14.5px;
    }}

    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}

    .meta-pill {{
      display: inline-block;
      padding: 3px 9px;
      border: 1px solid var(--line-strong);
      border-radius: 2px;
      background: var(--bg);
      color: var(--ink);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 11.5px;
    }}

    .meta-pill.solid {{
      background: var(--ink);
      color: #ffffff;
    }}

    /* Top 3 Core Claims */
    .claims-box {{
      border: 2px solid var(--line-strong);
      background: var(--surface);
      padding: 18px 22px;
      margin: 22px 0 20px;
    }}

    .claims-title {{
      font-size: 13px;
      font-weight: 800;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin: 0 0 10px;
      padding-bottom: 6px;
      border-bottom: 1px solid var(--line);
      color: var(--ink);
    }}

    .claims-box ol {{
      margin: 0;
      padding-left: 20px;
    }}

    .claims-box li {{
      margin: 8px 0;
      font-size: 13.8px;
      color: var(--ink);
    }}

    /* Glossary Callout */
    .callout {{
      background: #ffffff;
      border: 1px solid var(--line);
      border-left: 3px solid var(--line-strong);
      padding: 12px 16px;
      margin: 16px 0 28px;
    }}

    .callout-title {{
      font-size: 12.5px;
      font-weight: 700;
      margin: 0 0 6px;
      color: var(--ink);
    }}

    .callout ul {{
      margin: 0;
      padding-left: 18px;
    }}

    .callout li {{
      margin: 3px 0;
      font-size: 13.2px;
      color: var(--ink-muted);
    }}

    .callout li strong {{ color: var(--ink); }}

    /* Part Banners */
    .part-banner {{
      margin: 48px 0 22px;
      padding: 12px 16px;
      background: var(--ink);
      color: #ffffff;
      scroll-margin-top: 64px;
    }}

    .part-kicker {{
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.14em;
      text-transform: uppercase;
      opacity: 0.78;
    }}

    .part-title {{
      font-size: 17.5px;
      font-weight: 800;
      margin-top: 2px;
      letter-spacing: -0.01em;
    }}

    /* Sections */
    section {{
      margin-top: 32px;
      scroll-margin-top: 64px;
    }}

    h2 {{
      margin: 0 0 10px;
      padding-bottom: 7px;
      border-bottom: 1.5px solid var(--line-strong);
      font-size: 18px;
      font-weight: 800;
      letter-spacing: -0.015em;
      color: var(--ink);
    }}

    h3 {{
      margin: 24px 0 8px;
      font-size: 15px;
      font-weight: 700;
      color: var(--ink);
    }}

    p {{ margin: 8px 0 12px; }}

    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.4px;
      background: var(--surface-alt);
      padding: 1px 5px;
      border-radius: 2px;
      color: var(--ink);
    }}

    .col-guide {{
      margin: 6px 0 12px;
      padding: 9px 14px;
      background: var(--surface);
      border: 1px solid var(--line);
      font-size: 12.8px;
      color: var(--ink-muted);
    }}

    .col-guide ul {{
      margin: 0;
      padding-left: 18px;
    }}

    .col-guide li {{ margin: 3px 0; }}
    .col-guide strong {{ color: var(--ink); }}

    /* Academic Booktabs Tables */
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      margin: 10px 0 14px;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.2px;
      font-variant-numeric: tabular-nums;
      border-top: 2px solid var(--line-strong);
      border-bottom: 2px solid var(--line-strong);
    }}

    thead th {{
      background: var(--surface);
      color: var(--ink);
      font-weight: 700;
      padding: 8.5px 10px;
      text-align: center;
      border-bottom: 1.5px solid var(--line-strong);
      white-space: nowrap;
    }}

    thead th.left, tbody td.left {{ text-align: left; }}

    tbody td {{
      padding: 7.5px 10px;
      text-align: center;
      border-bottom: 1px solid #e5e5e5;
      color: var(--ink);
      white-space: nowrap;
    }}

    tbody tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: #f5f5f5; }}
    tbody tr.group-sep td {{ border-top: 1.5px dashed #737373; }}
    tbody tr.model-sep td {{ border-top: 1px solid #bdbdbd; }}
    tbody tr.highlight-row td {{ background: #f2f2f2; }}
    tbody tr.delta-row td {{
      background: var(--surface);
      font-weight: 700;
      border-top: 1px solid #bdbdbd;
    }}

    td.num {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.4px;
    }}

    td.strong-num {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.4px;
      font-weight: 800;
      color: #000000;
    }}

    .tag {{
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      padding: 1px 6px;
      border: 1px solid var(--ink);
      border-radius: 2px;
    }}

    .tag.loop {{ background: var(--ink); color: #ffffff; }}
    .tag.nonloop {{ background: #ffffff; color: var(--ink); }}

    .note-inline {{
      font-size: 11.8px;
      color: var(--ink-light);
      font-style: italic;
      margin-left: 3px;
    }}

    ul.findings {{
      margin: 8px 0 16px;
      padding-left: 20px;
    }}

    ul.findings li {{ margin: 5px 0; }}

    .caveat-box {{
      margin: 12px 0 16px;
      padding: 11px 15px;
      background: var(--surface);
      border: 1px dashed var(--line-strong);
      font-size: 13px;
      color: var(--ink);
    }}

    /* Figures */
    figure.viz-card {{
      margin: 16px 0 22px;
      padding: 14px;
      border: 1px solid var(--line);
      background: var(--surface);
    }}

    .viz-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}

    .viz-label {{
      font-size: 12.8px;
      font-weight: 700;
      color: var(--ink);
    }}

    .bw-toggle {{
      font-family: inherit;
      font-size: 11.5px;
      font-weight: 600;
      padding: 4px 10px;
      background: #ffffff;
      color: var(--ink);
      border: 1px solid var(--line-strong);
      border-radius: 2px;
      cursor: pointer;
    }}

    .bw-toggle:hover {{
      background: var(--ink);
      color: #ffffff;
    }}

    figure.viz-card img {{
      display: block;
      width: 100%;
      height: auto;
      border: 1px solid var(--line);
      background: #ffffff;
      transition: filter 0.2s ease;
    }}

    figure.viz-card img.mono {{
      filter: grayscale(100%) contrast(1.06);
    }}

    .fig-guide {{
      margin-top: 12px;
      padding: 12px 15px;
      background: #ffffff;
      border: 1px solid var(--line);
      border-left: 3px solid var(--line-strong);
      font-size: 12.9px;
      color: var(--ink);
      line-height: 1.62;
    }}

    .fig-guide-title {{
      font-size: 12.5px;
      font-weight: 800;
      margin: 0 0 6px;
      color: var(--ink);
    }}

    .fig-guide ul {{
      margin: 4px 0 0;
      padding-left: 18px;
    }}

    .fig-guide li {{
      margin: 4px 0;
      color: var(--ink-muted);
    }}

    .fig-guide li strong {{ color: var(--ink); }}

    /* Collapsible Appendix */
    details.appendix {{
      margin-top: 38px;
      border: 1.5px solid var(--line-strong);
      background: var(--surface);
      padding: 0;
      scroll-margin-top: 64px;
    }}

    details.appendix summary {{
      padding: 13px 18px;
      font-size: 15px;
      font-weight: 800;
      cursor: pointer;
      list-style: none;
      display: flex;
      justify-content: space-between;
      align-items: center;
      color: var(--ink);
    }}

    details.appendix summary::-webkit-details-marker {{ display: none; }}

    details.appendix summary::after {{
      content: "펼치기 ▾";
      font-size: 12px;
      font-weight: 600;
      padding: 2px 8px;
      border: 1px solid var(--line-strong);
      background: #ffffff;
    }}

    details.appendix[open] summary {{
      border-bottom: 1px solid var(--line);
    }}

    details.appendix[open] summary::after {{
      content: "접기 ▴";
    }}

    .appendix-body {{
      padding: 16px 18px 18px;
      background: #ffffff;
    }}

    /* Evidence files */
    .files-list {{
      list-style: none;
      padding: 0;
      margin: 10px 0 0;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 8px;
    }}

    .files-list li {{
      border: 1px solid var(--line);
      background: var(--surface);
      padding: 8px 12px;
      font-size: 12.4px;
      color: var(--ink-muted);
    }}

    .files-list code {{
      background: transparent;
      padding: 0;
      font-weight: 600;
      color: var(--ink);
      word-break: break-all;
    }}

    footer {{
      margin-top: 44px;
      padding-top: 14px;
      border-top: 1px solid var(--line);
      font-size: 12px;
      color: var(--ink-light);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 8px;
    }}

    @media print {{
      .topbar, .bw-toggle {{ display: none !important; }}
      .container {{ max-width: 100%; padding: 0; }}
      section {{ break-inside: avoid-page; }}
      table {{ font-size: 11px; }}
      figure.viz-card img {{ filter: grayscale(100%) contrast(1.06) !important; }}
    }}
  </style>
</head>
<body>

  <nav class="topbar">
    <div class="topbar-inner">
      <div class="brand">LoopInMaze · 3-Seed Monochrome Report</div>
      <div class="nav-links">
        <a href="#claims">핵심 주장</a>
        <a href="#part1">Part I (벽)</a>
        <a href="#sec1">1. 3단계</a>
        <a href="#sec2">2. 9모델</a>
        <a href="#sec3">3. 통제검증</a>
        <a href="#part2">Part II (R=8)</a>
        <a href="#sec4">4. 성능·분산</a>
        <a href="#sec5">5. 작동원리</a>
        <a href="#part3">Part III (인과·전감독)</a>
        <a href="#sec6">6. 이중상태·인과</a>
        <a href="#sec7">7. 전토큰감독(t=0)</a>
        <a href="#appendix">부록 A·B</a>
      </div>
    </div>
  </nav>

  <main class="container">
    <header class="doc-header">
      <div class="doc-kicker">2D Parallel Maze · Controlled Multi-Seed Study</div>
      <h1>2D Maze Loop 모델의 Register Token 실험 결과 정리</h1>
      <p class="doc-lead">
        <code>15×15</code> 2D 병렬 미로(<code>2D RoPE</code>, 유효 깊이 <code>D_eff = 16</code>)에서
        <strong>Part I. 공간 레지스터(벽, <code>global</code>)</strong>,
        <strong>Part II. 순수 무위치 레지스터(<code>static_wall + R=8</code>)</strong>,
        <strong>Part III. 인과적 이중 상태(<code>h_t, c_t</code>) 증명 · 알고리즘 해부 · 전 토큰 감독(<code>wall_target = 0</code>) 통제</strong>를
        <strong>3-시드(<code>seed = 0, 42, 123</code>) 평균 ± 표준편차</strong>로 통제 검증한 단독 보고서입니다.
        <em>(본 문서에는 <code>static_wall + R=8</code> 결과만 수록하며 <code>global + R=8</code>은 제외합니다.)</em>
      </p>
      <div class="meta-strip">
        <span class="meta-pill solid">3-SEED CONFIRMED (0, 42, 123)</span>
        <span class="meta-pill">D_eff = 16</span>
        <span class="meta-pill">train = 100k / 1M</span>
        <span class="meta-pill">eval n = 4,096</span>
        <span class="meta-pill">SELF-CONTAINED HTML (4 Base64 Figures)</span>
      </div>
    </header>

    <!-- ================= 4 CORE CLAIMS UPFRONT ================= -->
    <div id="claims" class="claims-box">
      <div class="claims-title">상위 관점 및 핵심 주장 4가지 (3-시드 확정 요약)</div>
      <p style="margin: 0 0 12px; font-size: 13.8px; color: var(--ink);">
        <strong>핵심 테마 — 적재적소의 작업 메모리 조직화 (손실 유무와 무관):</strong>
        루프 트랜스포머는 단순히 "추가 레지스터 토큰(<code>R=8</code>)을 잘 쓴다"를 넘어, 주어진 입력 환경에서
        <strong>보조 토큰이 가진 구조적 성질(2D 위치·배치 밀도)에 맞춰 이를 반복 계산의 작업 메모리로 자발적으로 재편성</strong>합니다.
        심지어 <strong>모든 225칸에 출력 손실을 거는 전 토큰 감독(<code>wall_target = 0</code>)</strong>에서도 쉬운 벽 토큰의 직교 영공간(<code>62~87%</code>)을 작업 메모리로 보존합니다.
      </p>
      <div class="table-wrap" style="margin: 10px 0 14px;">
        <table style="background:#ffffff;">
          <thead>
            <tr>
              <th class="left">보조 토큰 종류</th>
              <th class="left">구조적 성질</th>
              <th class="left">루프(<code>ouro</code>)가 부여한 역할</th>
              <th class="left">비공유(<code>deep-16</code>)의 반응</th>
              <th>위치</th>
            </tr>
          </thead>
          <tbody>
            <tr class="highlight-row">
              <td class="left"><strong>동적 벽 토큰 (<code>global</code>)</strong></td>
              <td class="left" style="white-space:normal;">2D 좌표 있음 · 통로 옆 적재적소 배치 · 손실 마스킹(<code>-100</code>)</td>
              <td class="left" style="white-space:normal;"><strong>출력 분리 · 전 층 공유 2D 작업 상태(<code>c_t</code>)</strong> (16층 벽 복원 <code>43~52%</code>, <code>d58 98.7%</code>)</td>
              <td class="left" style="white-space:normal;">일관된 좌표계 미형성 · 16층 벽 노름 <code>0.63~0.74×</code> 축소 (벽 복원 <code>5.5%</code>, <code>L8</code> 국소 조향 <code>0.02%</code>)</td>
              <td><strong>Part I · III</strong></td>
            </tr>
            <tr>
              <td class="left"><strong>무위치 레지스터 (<code>R=8</code>)</strong></td>
              <td class="left" style="white-space:normal;">2D 좌표 없음 · 고정 소수(8개)</td>
              <td class="left" style="white-space:normal;"><strong>고정점 전역 싱크</strong> (<code>2x8·4x4</code> 분산 <code>7~12×</code> 축소; 단 공간 가지치기 대체 불가 · <code>1x16</code> 노름 폭증 주의)</td>
              <td class="left" style="white-space:normal;">층별 스케일 붕괴(<code>Rewind -33.6%p</code>), <code>R=0</code>부터 이상치 <code>1.64</code>로 무효(<code>-1.4%p</code>)</td>
              <td><strong>Part II</strong></td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong>전 토큰 감독 벽 (<code>wall_target = 0</code>)</strong></td>
              <td class="left" style="white-space:normal;">2D 좌표 있음 · <strong>벽에도 <code>0</code> 출력 손실 직접 부과</strong> (손실 없는 토큰 0개)</td>
              <td class="left" style="white-space:normal;"><strong>출력 축 <code>13~38%</code>만으로 <code>0</code> 정확도 <code>100%</code> + 나머지 <code>62~87%</code> 영공간 메모리 보존</strong> (<code>Mean-Ablate -8~-44%p</code>, <code>1M d58 91~94%</code>)</td>
              <td class="left" style="white-space:normal;">벽 에너지 <strong><code>96~98%</code>가 1D 출력 축에 압사</strong>, 벽 메모리 완전 소멸 (<code>Mean-Ablate -1.2%p</code>, <code>L8→L16 0.2~16%</code>, <code>1M d58 42.9%</code>)</td>
              <td><strong>Part III</strong></td>
            </tr>
          </tbody>
        </table>
      </div>
      <ol>
        <li><strong>루프 고유의 공간 작업 메모리 조직화 (파라미터·데이터 무관):</strong> <code>0.21M~3.54M</code> 전 구간과 <code>100k/1M</code> 데이터 모두에서 루프 5종만 비출력 벽 토큰을 <strong>전 층 공유 좌표계(<code>SharedWall 8층 67~76%</code>)</strong>와 <strong>크기 불변 작업 메모리(수렴 완료 후 16층 벽 단독 미로 완전복원 <code>43~52% · 19×19 12~18%</code> vs <code>deep-16 5.5% · 0.1%</code>)</strong>로 조직화합니다.</li>
        <li><strong>벽 레지스터의 질적 조직화 → 일반화 천장 상승:</strong> 동파라미터(<code>3.2~3.5M</code>)에서 벽 상승폭(<code>GL - SW</code>) 자체는 루프·<code>deep-16</code>이 유사(<code>d58 +24~28%p</code>)하지만, 최종 성능과 안정성은 루프(<code>ouro-2x8_d384</code>: <code>d58 98.7±0.6% · 19×19 99.1±0.2%</code>)가 <code>deep-16</code>(<code>72.7±7.2% · 74.7±3.7%</code>)을 <code>+24~26%p</code> 압도합니다. <code>1M</code>으로 <code>deep-16</code> 과적합을 없애도 <code>ood_d58</code> 격차(<code>78.5~89.8%</code> vs <code>49.5±25.0%</code>)는 오히려 커집니다.</li>
        <li><strong>순수 무위치 레지스터(<code>static_wall + R=8</code>) = '고정점 전역 싱크':</strong> <code>R=8</code>은 미로별 저장고가 아닌 <code>1~4층</code>에 수렴하는 공통 싱크(<code>X-Swap</code> 셀 변화율 <code>0.01~0.09%</code>, <code>Rewind L12←L4</code> 루프 <code>0.0%p</code> vs <code>deep-16 -33.6%p</code>)로 작동하며, 통로 노름 이상치가 생기는 루프(<code>2x8, 4x4</code>)에서만 시드 분산을 <code>7~12배</code> 줄입니다(<code>deep-16</code>은 이상치 <code>1.64</code>로 무효, <code>ouro-1x16</code>은 노름 폭증으로 <code>19×19</code> 하락 트레이드오프 존재).</li>
        <li><strong>인과적 이중 상태(<code>h_t, c_t</code>) 메커니즘 &amp; 전 토큰 감독(<code>wall_target = 0</code>) 돌파:</strong> 벽은 수동적 메아리가 아니라 양방향 BFS 거리장·외벽 전역 <code>d*</code>·우회 비용(<code>Slack</code>)을 담아 <strong>유효 파면 전파 속도를 2~4층 가속하고 장거리 경로 끊김(<code>85~98%</code>)을 해소하는 능동적 보조 상태</strong>입니다(<code>L8</code> 비경로벽 <code>+2Δ</code> 조향 시 통로 무손상 상태에서 인접 가지 <code>14~49×</code> 국소 반전 vs <code>deep-16 0.02%</code>). 특히 <strong>벽에도 <code>0</code> 손실을 거는 <code>wall_target = 0</code></strong> 조건에서 <code>deep-16</code> 2종은 벽 에너지 <code>96~98%</code>가 출력 축에 압사되며 인과 의존도가 소멸(<code>Mean-Ablate -1.2%p</code>)하지만, 루프 5종은 <code>62~87%</code> 직교 영공간에 작업 메모리를 그대로 보존(<code>SharedWall 67~74%</code>, <code>Mean-Ablate -8~-44%p</code>, <code>1M d58 91~94%</code> vs <code>deep-16 42.9%</code>)합니다.</li>
      </ol>
    </div>

    <div class="callout">
      <div class="callout-title">실험 설정 · 비교 모델 4계열 · 핵심 지표 안내</div>
      <ul>
        <li><strong>2D 병렬 미로 태스크</strong>: 입력은 <code>15×15 = 225</code> 격자 토큰(<code>0=벽</code>, <code>1=통로</code>, <code>2=출발 S</code>, <code>3=도착 G</code>, <code>2D RoPE</code>)이며, 모든 225칸이 최단경로 위인지(<code>0/1</code>) 병렬 분류합니다. <strong><code>Exact%</code></strong>는 통로 칸을 단 한 칸도 안 틀리고 전체 경로를 맞힌 비율입니다.</li>
        <li><strong>비교 모델 4계열 (<code>D_eff = 16</code>, 기본 <code>dim=128</code>, <code>heads=4</code>)</strong>:
          (1) <strong>엄격한 루프</strong>(<code>ouro-1x16 0.214M</code>, <code>ouro-2x8 0.427M</code> [행렬 <code>426,752</code>], <code>ouro-4x4 0.854M</code>, 대형 <code>1x16_d512 3.22M</code>, <code>2x8_d384 3.54M</code>: M개 블록을 K회 반복 <code>W<sub>l</sub> = W<sub>l mod M</sub></code>) ·
          (2) <strong>기저 혼합</strong>(<code>basis2-16 0.431M</code> [행렬 <code>426,752</code>]: 2개 기저의 층별 선형 결합) ·
          (3) <strong>무작위 깊이 해싱</strong>(<code>hash2-16 0.431M</code> [행렬 <code>426,752</code>]: 2블록 공유 버퍼에서 층마다 고정 무작위 인덱스·부호로 추출, 압축만 동일) ·
          (4) <strong>비공유 표준</strong>(<code>deep-16_d64 0.85M</code>, <code>deep-16_d128 3.413M</code>: 16개 독립 블록).
        </li>
        <li><strong>통제 조건 &amp; 학습·평가</strong>: 벽 3단계(<code>no_wall</code> 삭제 / <code>static_wall</code> 읽기 전용 고정 / <code>global</code> 동적 업데이트), 손실(<code>wall_target=-100</code> 벽 제외 vs <code>0</code> 전 칸 감독), 레지스터(<code>R=8</code> 무위치 vs <code>R=9</code> 2D 앵커). <code>15×15</code> 유일 최단경로 미로(<code>braid_prob=0.15</code>, D4 중복 0건, 학습 <code>d=4..42</code>)에서 <code>AdamW · lr=5e-4 · bs=128 · 20k/40k steps · 3-시드(0,42,123)</code>로 학습하고 <code>test_id</code>·<code>ood_d50</code>·<code>ood_d58</code>·<code>19×19</code> 각 <code>n=4,096</code>에서 평가했습니다.</li>
        <li><strong>핵심 지표 1줄 풀이</strong>: <code>SharedWall L8</code>(전 층 공통 선형 분류기 8층 점수) · <code>L16 벽 단독 복원</code>(통로 0개 사용 시 벽만으로 미로 복원율) · <code>L8→L16 교차 읽기</code>(8층 분류기를 16층에 그대로 적용) · <code>E_out</code>(1D 출력 축 에너지 비율 cos²θ) · <code>Mean-Ablate @L8</code>(8층 벽만 미로 평균으로 치환 시 낙폭) · <code>+2Δ 국소 조향</code>(8층 비경로 벽 조작 시 인접 통로 반전율) · <code>Rewind L12←L4</code>(12층 레지스터를 4층으로 되감을 시 변화) · <code>Max/Med</code>(통로 L2 노름 최댓값/중앙값).</li>
      </ul>
    </div>

    <!-- ================= PART I ================= -->
    <div id="part1" class="part-banner">
      <div class="part-kicker">Part I · Spatial Register (Wall Tokens)</div>
      <div class="part-title">공간 레지스터(벽): 루프는 벽을 어떻게 작업 메모리로 쓰는가?</div>
    </div>

    <!-- SECTION 1 -->
    <section id="sec1">
      <h2>1. 문제 제기: 벽 토큰 3단계 통제 (<code>no_wall → static_wall → global</code>, <code>100k</code>)</h2>
      <p>Core-4 모델(<code>dim=128</code>, <code>D=16</code>)에서 벽 토큰의 역할만 3단계(삭제 → 읽기 전용 고정 → 동적 업데이트 허용)로 바꿔 비교했습니다.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th class="left">조건</th>
              <th><code>test_id</code></th>
              <th><code>ood_d50</code></th>
              <th><code>ood_d58</code></th>
              <th><code>19×19</code></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td class="left"><code>no_wall</code> (벽 삭제)</td>
              <td class="num">94.8 ± 3.8</td>
              <td class="num">24.5 ± 20.7</td>
              <td class="num">0.3 ± 0.3</td>
              <td class="num">6.2 ± 4.1</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code> (벽 고정)</td>
              <td class="num">100.0 ± 0.1</td>
              <td class="num">92.8 ± 2.8</td>
              <td class="num">53.6 ± 23.6</td>
              <td class="num">83.3 ± 4.5</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td class="left"><code>global</code> (벽 업데이트 허용)</td>
              <td class="num">98.7 ± 1.8</td>
              <td class="num">95.5 ± 3.0</td>
              <td class="strong-num">83.6 ± 3.8</td>
              <td class="num">74.8 ± 23.5</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td class="left"><code>no_wall</code></td>
              <td class="num">97.5 ± 1.4</td>
              <td class="num">35.7 ± 3.4</td>
              <td class="num">1.0 ± 0.7</td>
              <td class="num">17.1 ± 14.0</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.6 ± 0.5</td>
              <td class="num">95.8 ± 1.1</td>
              <td class="num">75.7 ± 7.2</td>
              <td class="num">67.2 ± 17.5</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.9 ± 0.1</td>
              <td class="num">96.0 ± 1.0</td>
              <td class="strong-num">80.5 ± 5.5</td>
              <td class="strong-num">83.8 ± 1.9</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td class="left"><code>no_wall</code></td>
              <td class="num">99.2 ± 0.3</td>
              <td class="num">62.0 ± 17.8</td>
              <td class="num">8.8 ± 6.5</td>
              <td class="num">50.1 ± 17.6</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.7 ± 0.2</td>
              <td class="num">93.7 ± 4.2</td>
              <td class="num">61.0 ± 29.0</td>
              <td class="num">73.6 ± 7.6</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.6 ± 0.2</td>
              <td class="num">96.5 ± 0.7</td>
              <td class="strong-num">84.3 ± 5.8</td>
              <td class="strong-num">84.8 ± 0.8</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td class="left"><code>no_wall</code></td>
              <td class="num">97.4 ± 2.5</td>
              <td class="num">44.7 ± 9.5</td>
              <td class="num">2.0 ± 2.0</td>
              <td class="num">31.2 ± 22.1</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.3 ± 0.7</td>
              <td class="num">75.8 ± 1.4</td>
              <td class="num">10.4 ± 9.6</td>
              <td class="num">76.0 ± 14.1</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.0 ± 0.6</td>
              <td class="num">75.6 ± 7.2</td>
              <td class="num">23.0 ± 18.2</td>
              <td class="num">70.8 ± 14.8</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td class="left"><code>no_wall</code></td>
              <td class="num">66.4 ± 9.3</td>
              <td class="num">6.2 ± 3.6</td>
              <td class="num">1.1 ± 0.4</td>
              <td class="num">1.4 ± 1.2</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">89.4 ± 2.7</td>
              <td class="num">77.0 ± 2.6</td>
              <td class="num">65.5 ± 2.2</td>
              <td class="num">12.3 ± 3.7</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>global</code></td>
              <td class="num">92.3 ± 1.1</td>
              <td class="num">69.6 ± 1.6</td>
              <td class="num">46.4 ± 6.0</td>
              <td class="num">23.7 ± 6.3</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td class="left"><code>no_wall</code></td>
              <td class="num">98.8 ± 0.9</td>
              <td class="num">80.7 ± 4.1</td>
              <td class="num">37.7 ± 2.4</td>
              <td class="num">67.9 ± 9.7</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.0 ± 0.4</td>
              <td class="num">88.9 ± 2.5</td>
              <td class="num">48.4 ± 13.0</td>
              <td class="num">71.4 ± 9.2</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.3 ± 0.1</td>
              <td class="num">94.4 ± 0.7</td>
              <td class="num">72.7 ± 7.2</td>
              <td class="num">74.7 ± 3.7</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><code>no_wall</code>에서는 <code>deep-16</code>이 압승(<code>d58 37.7%</code>)하지만, 읽기 전용 벽(<code>static_wall</code>)만 복원해도 루프 3종이 역전하고, 동적 벽(<code>global</code>)에서는 루프 3종이 <code>ood_d58</code> <strong><code>80.5~84.3%</code></strong>로 <code>deep-16</code>(<code>72.7%</code>)을 <code>+8~12%p</code> 앞섭니다. 동파라미터(<code>0.43M</code>) 비순환 대조군인 기저 혼합(<code>basis2-16</code>: <code>d58 23.0%</code>)과 무작위 해싱(<code>hash2-16</code>: <code>SW 65.5% → GL 46.4%</code>, 오히려 하락·<code>19×19 23.7%</code>) 모두 루프에 크게 못 미칩니다.</li>
        <li><strong>인과적 필수성 확인:</strong> <code>global</code> 학습 후 추론 시 통로→벽 어텐션을 차단(<code>block_c2w</code>)하면 9개 모델 전체 정답률이 <strong><code>0.0~4.8%</code></strong>로 즉시 붕괴합니다(<code>hash2-16 0.0%</code>).</li>
      </ul>
    </section>

    <!-- SECTION 2 -->
    <section id="sec2">
      <h2>2. 파라미터 통제 (<code>0.21M~3.54M</code> 9모델 대조, <code>100k global</code>)</h2>
      <p>
        소형 <code>deep-16(0.85M)</code>, 소프트 가중치 공유(<code>basis2-16 0.43M</code>), 무작위 깊이 해싱(<code>hash2-16 0.43M</code>), 대형 루프(<code>3.22M, 3.54M</code>)를 함께 비교해
        벽 메모장 현상이 <strong>단순 파라미터 압축의 산물인지, 엄격한 루프 구조 자체의 귀납 편향인지</strong> 분리 검증했습니다.
      </p>

      <figure class="viz-card">
        <div class="viz-header">
          <span class="viz-label">Figure 1. 파라미터 규모별(0.21M–3.54M) 루프 5종 vs 비루프 3종 벽 메모장 계단 분리 (3-시드 평균 ± 표준편차 · 표에는 hash2-16 포함 9모델 수록)</span>
        </div>
        <img src="{fig1_uri}" alt="Loop vs Non-Loop Wall Register Separation Across Parameter Scales (3-Seed Mean ± Std)" />
        <figcaption>
          <div class="fig-guide">
            <div class="fig-guide-title">이 그림 읽는 법 및 핵심 관찰 (통로 벡터 0개 사용 · 3-시드 오차막대)</div>
            <ul>
              <li><strong>막대 구분</strong>: 세로 점선 왼쪽 <strong>검은/회색 실선 막대 5개</strong>는 엄격한 루프 모델(<code>0.21M~3.54M</code>), 오른쪽 <strong>빗금 막대 3개</strong>는 비루프 대조군(<code>basis2-16 0.43M</code>, <code>deep-16 0.85M</code>, <code>deep-16 3.41M</code>)입니다.</li>
              <li><strong>패널 (a) <code>SharedWall L8 F1</code> (전 층 공통 좌표계)</strong>: 1~16층 전체에 <strong>단 하나의 선형 판독기</strong>만 학습해 8층 벽을 읽은 점수입니다. 파라미터가 17배 변해도 루프 5종(<strong><code>67.2~75.5%</code></strong>)과 비루프 3종(<strong><code>44.1~48.1%</code></strong>)이 단 1개 시드도 겹치지 않고 계단식으로 갈립니다.</li>
              <li><strong>패널 (b) <code>L16 Wall-Only Full-Maze Exact</code> (수렴 완료 후 순수 벽 메모장 품질)</strong>: 모든 모델이 정답률 <code>99.3~100%</code>로 수렴을 마친 <strong>16층</strong>에서, 통로 벡터 없이 주변 8칸 벽만으로 미로 전체를 단 한 칸도 안 틀리고 복원한 비율입니다(검은 막대 <code>15×15 test_id</code>, 회색 막대 <code>19×19</code> 제로샷). 8층 조기 수렴 효과를 완전히 배제한 시점에서도 대형 루프(<strong><code>52.3% / 17.7%</code></strong>, <strong><code>43.0% / 11.7%</code></strong>)가 동파라미터 <code>deep-16</code>(<code>5.5% / 0.1%</code>)을 8~100배 이상 압도합니다.</li>
              <li><strong>패널 (c) <code>L8 Wall-8 MeanPool (dim D) → 19×19 Transfer</code> (입력 크기 공정화 + 크기 불변성)</strong>: 벽 8칸을 이어붙이지 않고 단순 평균내 통로 프로브와 입력 크기를 <code>1:1</code>로 맞춘 뒤, <code>15×15</code> 학습 판독기를 수정 없이 <code>19×19</code> 미로에 적용한 점수입니다. 루프 5종(<strong><code>52.7~57.5%</code></strong>)은 크기가 커져도 규칙이 유지되지만 비루프 3종(<code>9.1~26.4%</code>)은 크게 무너집니다.</li>
            </ul>
          </div>
        </figcaption>
      </figure>

      <h3>2-A. 일반화 성능 (<code>n=4,096</code>, <code>Exact%</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">그룹</th>
              <th class="left">모델</th>
              <th>파라미터</th>
              <th><code>test_id</code></th>
              <th><code>ood_d58</code></th>
              <th><code>19×19</code></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="num">0.21M</td>
              <td class="num">98.7 ± 1.8</td>
              <td class="num">83.6 ± 3.8</td>
              <td class="num">74.8 ± 23.5</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="num">0.43M</td>
              <td class="num">99.9 ± 0.1</td>
              <td class="num">80.5 ± 5.5</td>
              <td class="num">83.8 ± 1.9</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Med Loop</span></td>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="num">0.85M</td>
              <td class="num">99.6 ± 0.2</td>
              <td class="num">84.3 ± 5.8</td>
              <td class="num">84.8 ± 0.8</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="num">3.22M</td>
              <td class="num">99.9 ± 0.1</td>
              <td class="strong-num">91.4 ± 6.7</td>
              <td class="strong-num">97.5 ± 1.6</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="num">3.54M</td>
              <td class="num">100.0 ± 0.0</td>
              <td class="strong-num">98.7 ± 0.6</td>
              <td class="strong-num">99.1 ± 0.2</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><span class="tag nonloop">Soft Sharing</span></td>
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">0.43M</td>
              <td class="num">99.0 ± 0.6</td>
              <td class="num">23.0 ± 18.2</td>
              <td class="num">70.8 ± 14.8</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Depth Hash</span></td>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">0.43M</td>
              <td class="num">92.3 ± 1.1</td>
              <td class="num">46.4 ± 6.0</td>
              <td class="num">23.7 ± 6.3</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Small Untied</span></td>
              <td class="left"><code>deep-16_d64</code></td>
              <td class="num">0.85M</td>
              <td class="num">97.8 ± 0.8</td>
              <td class="num">67.9 ± 6.0</td>
              <td class="num">47.7 ± 7.8</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Large Untied</span></td>
              <td class="left"><code>deep-16_d128</code></td>
              <td class="num">3.41M</td>
              <td class="num">99.3 ± 0.1</td>
              <td class="num">72.7 ± 7.2</td>
              <td class="num">74.7 ± 3.7</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>2-B. 벽 선형 프로빙 ① — 전 층 공유 기저 &amp; 수렴 완료(16층) 벽 단독 복원 (<code>test_id[:256]</code>)</h3>
      <div class="col-guide">
        <ul>
          <li><strong>전층공유벽 8층 F1 (<code>SharedWall</code>)</strong>: 1~16층 전체에 단 하나의 선형 판독기를 학습했을 때 8층 점수(전 층이 같은 좌표계로 벽 메모장을 쓰는지 확인).</li>
          <li><strong>16층 벽 8칸 F1 / 미로 완전복원</strong>: 수렴이 끝난 <strong>16층</strong>에서 통로 벡터를 0개 쓰고 주변 8칸 벽만으로 통로 정답을 복원한 점수(<code>L0</code> 기저 전원 <code>F1 0.0% / Exact 0.0%</code>).</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">그룹</th>
              <th class="left">모델</th>
              <th>전층공유벽 8층 F1</th>
              <th>16층 벽 8칸 F1</th>
              <th>16층 벽 단독 완전복원 (<code>id</code>)</th>
              <th>16층 벽 단독 완전복원 (<code>19×19</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="strong-num">71.6 ± 4.1</td>
              <td class="num">88.5 ± 3.4</td>
              <td class="num">3.2 ± 1.4%</td>
              <td class="num">0.4 ± 0.3%</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="strong-num">70.2 ± 0.8</td>
              <td class="num">93.8 ± 2.2</td>
              <td class="num">19.0 ± 14.2%</td>
              <td class="num">0.7 ± 0.7%</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Med Loop</span></td>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="strong-num">67.2 ± 1.3</td>
              <td class="num">94.2 ± 0.7</td>
              <td class="num">18.2 ± 6.1%</td>
              <td class="num">0.4 ± 0.6%</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="strong-num">72.5 ± 1.4</td>
              <td class="strong-num">98.0 ± 0.2</td>
              <td class="strong-num">52.3 ± 3.4%</td>
              <td class="strong-num">17.7 ± 4.5%</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="strong-num">75.5 ± 1.2</td>
              <td class="strong-num">97.4 ± 0.7</td>
              <td class="strong-num">43.0 ± 10.1%</td>
              <td class="strong-num">11.7 ± 5.0%</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><span class="tag nonloop">Soft Sharing</span></td>
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">47.1 ± 1.9</td>
              <td class="num">91.1 ± 1.0</td>
              <td class="num">6.1 ± 1.9%</td>
              <td class="num">0.4 ± 0.0%</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Depth Hash</span></td>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">32.5 ± 7.1</td>
              <td class="num">64.6 ± 6.1</td>
              <td class="num">0.0 ± 0.0%</td>
              <td class="num">0.0 ± 0.0%</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Small Untied</span></td>
              <td class="left"><code>deep-16_d64</code></td>
              <td class="num">44.1 ± 4.4</td>
              <td class="num">74.9 ± 6.2</td>
              <td class="num">1.9 ± 1.3%</td>
              <td class="num">0.0 ± 0.0%</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Large Untied</span></td>
              <td class="left"><code>deep-16_d128</code></td>
              <td class="num">48.1 ± 3.5</td>
              <td class="num">90.6 ± 0.2</td>
              <td class="num">5.5 ± 2.7%</td>
              <td class="num">0.1 ± 0.2%</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>2-C. 벽 선형 프로빙 ② — 입력 크기 공정화(단순평균) &amp; <code>19×19</code> 제로샷 전이 (8층 · 수렴 완료 16층)</h3>
      <div class="col-guide">
        <ul>
          <li><strong>벽 8칸 단순평균 (<code>D</code>차원)</strong>: 벽 8칸을 이어붙이지 않고 단순 평균해 통로 프로브와 입력 크기를 <code>1:1</code>로 맞춘 뒤, <code>15×15</code> 학습 판독기를 수정 없이 <code>d58</code>과 <code>19×19</code>에 적용한 F1 점수.</li>
          <li><strong>수렴 완료 16층 병기</strong>: 8층 조기 수렴 혼동을 배제하기 위해 모든 모델이 수렴을 마친 <strong>16층 단순평균</strong> 결과를 중심으로 비교했습니다.</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">그룹</th>
              <th class="left">모델</th>
              <th>8층 평균 (<code>19×19</code> F1)</th>
              <th>16층 평균 (<code>id</code> F1)</th>
              <th>16층 평균 (<code>d58</code> F1)</th>
              <th>16층 평균 (<code>19×19</code> F1)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="num">53.9 ± 1.4</td>
              <td class="num">88.0 ± 3.0</td>
              <td class="num">88.1 ± 2.3</td>
              <td class="num">78.4 ± 7.3</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Small Loop</span></td>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="num">55.0 ± 2.5</td>
              <td class="num">90.4 ± 0.5</td>
              <td class="strong-num">90.0 ± 0.9</td>
              <td class="strong-num">84.5 ± 1.9</td>
            </tr>
            <tr>
              <td class="left"><span class="tag loop">Med Loop</span></td>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="num">53.8 ± 0.4</td>
              <td class="num">86.6 ± 2.0</td>
              <td class="num">85.3 ± 3.9</td>
              <td class="strong-num">79.1 ± 2.9</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="num">52.7 ± 2.5</td>
              <td class="strong-num">91.2 ± 1.3</td>
              <td class="num">87.8 ± 1.9</td>
              <td class="strong-num">85.8 ± 3.3</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><span class="tag loop">Large Loop</span></td>
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="strong-num">57.5 ± 1.7</td>
              <td class="strong-num">91.0 ± 0.2</td>
              <td class="num">88.1 ± 1.6</td>
              <td class="strong-num">87.0 ± 1.1</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><span class="tag nonloop">Soft Sharing</span></td>
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">26.4 ± 7.5</td>
              <td class="num">85.5 ± 3.3</td>
              <td class="num">78.7 ± 1.8</td>
              <td class="num">79.6 ± 4.2</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Depth Hash</span></td>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">19.1 ± 9.0</td>
              <td class="num">55.7 ± 7.9</td>
              <td class="num">61.0 ± 12.0</td>
              <td class="num">39.1 ± 0.3</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Small Untied</span></td>
              <td class="left"><code>deep-16_d64</code></td>
              <td class="num">9.1 ± 1.9</td>
              <td class="num">67.2 ± 6.9</td>
              <td class="num">68.2 ± 6.2</td>
              <td class="strong-num">51.0 ± 10.7</td>
            </tr>
            <tr>
              <td class="left"><span class="tag nonloop">Large Untied</span></td>
              <td class="left"><code>deep-16_d128</code></td>
              <td class="num">24.4 ± 2.2</td>
              <td class="num">84.1 ± 1.6</td>
              <td class="num">83.5 ± 2.2</td>
              <td class="strong-num">74.6 ± 2.9</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        수렴이 완료된 <strong>16층 단순평균 <code>19×19</code> 전이</strong>에서도 동파라미터 기준 대형 루프(<strong><code>85.8~87.0%</code></strong>)가
        <code>deep-16_d128</code>(<code>74.6%</code>)을 <code>+11~12%p</code>, <code>ouro-4x4_d128</code>(<strong><code>79.1%</code></strong>)이
        <code>deep-16_d64</code>(<code>51.0%</code>)을 <code>+28%p</code> 앞섭니다.
      </p>
    </section>

    <!-- SECTION 3 -->
    <section id="sec3">
      <h2>3. 반론 차단 통제 2종: 동파라미터 벽 기여분(<code>3.2~3.5M</code>) &amp; 데이터 과적합 해소(<code>100k → 1M</code>)</h2>

      <h3>3-A. 동파라미터(<code>3.2~3.5M</code>) <code>static_wall</code> vs <code>global</code> 비교 (3-시드, <code>n=4,096</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th>파라미터</th>
              <th class="left">조건</th>
              <th><code>test_id</code></th>
              <th><code>ood_d50</code></th>
              <th><code>ood_d58</code></th>
              <th><code>19×19</code></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="num">3.22M</td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.6 ± 0.4</td>
              <td class="num">94.0 ± 5.7</td>
              <td class="num">63.0 ± 21.9</td>
              <td class="num">94.4 ± 3.8</td>
            </tr>
            <tr>
              <td class="left"></td><td></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.9 ± 0.1</td>
              <td class="num">98.6 ± 0.7</td>
              <td class="strong-num">91.4 ± 6.7</td>
              <td class="strong-num">97.5 ± 1.6</td>
            </tr>
            <tr class="delta-row">
              <td class="left"></td><td></td>
              <td class="left">차이 (<code>GL - SW</code>)</td>
              <td class="num">+0.3</td>
              <td class="num">+4.6</td>
              <td class="strong-num">+28.4</td>
              <td class="num">+3.1</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="num">3.54M</td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.9 ± 0.0</td>
              <td class="num">98.2 ± 0.4</td>
              <td class="num">72.7 ± 11.0</td>
              <td class="num">96.3 ± 0.8</td>
            </tr>
            <tr>
              <td class="left"></td><td></td>
              <td class="left"><code>global</code></td>
              <td class="num">100.0 ± 0.0</td>
              <td class="num">99.5 ± 0.1</td>
              <td class="strong-num">98.7 ± 0.6</td>
              <td class="strong-num">99.1 ± 0.2</td>
            </tr>
            <tr class="delta-row">
              <td class="left"></td><td></td>
              <td class="left">차이 (<code>GL - SW</code>)</td>
              <td class="num">+0.1</td>
              <td class="num">+1.3</td>
              <td class="strong-num">+26.0</td>
              <td class="num">+2.8</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>deep-16_d128</code></strong></td>
              <td class="num">3.41M</td>
              <td class="left"><code>static_wall</code></td>
              <td class="num">99.0 ± 0.4</td>
              <td class="num">88.9 ± 2.5</td>
              <td class="num">48.4 ± 13.0</td>
              <td class="num">71.4 ± 9.2</td>
            </tr>
            <tr>
              <td class="left"></td><td></td>
              <td class="left"><code>global</code></td>
              <td class="num">99.3 ± 0.1</td>
              <td class="num">94.4 ± 0.7</td>
              <td class="num">72.7 ± 7.2</td>
              <td class="num">74.7 ± 3.7</td>
            </tr>
            <tr class="delta-row">
              <td class="left"></td><td></td>
              <td class="left">차이 (<code>GL - SW</code>)</td>
              <td class="num">+0.3</td>
              <td class="num">+5.5</td>
              <td class="num">+24.3</td>
              <td class="num">+3.3</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        세 모델 모두 벽 레지스터 상승폭(<code>GL - SW</code>) 자체는 양수(<code>d58 +24~28%p</code>, <code>19×19 +2.8~3.3%p</code>)로 비슷합니다.
        핵심은 <strong>같은 벽을 어떻게 조직화하는가의 질적 차이</strong>이며, 루프는 벽을 크기 불변 작업 메모리(<strong>2-B</strong>)로 정돈해
        <code>ouro-2x8_d384</code>가 <code>d58 98.7±0.6% · 19×19 99.1±0.2%</code> 천장에 도달합니다(동파라미터 <code>deep-16</code> 대비 <code>+24~26%p</code>).
      </p>

      <h3>3-B. 데이터 규모 통제: 2D <code>100k</code> (<code>25.6 에폭</code>) vs <code>1M</code> (<code>2.56 에폭</code>, <code>global</code>, 3-시드)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th>데이터 변화</th>
              <th><code>val_id</code> loss</th>
              <th><code>ood_d58</code></th>
              <th><code>19×19</code></th>
              <th>16층 벽 평균 (<code>19×19</code> F1)</th>
              <th>16층 벽 단독 완전복원 (<code>id</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="num">0.00553 → 0.00175</td>
              <td class="strong-num">83.6 → 82.0 ± 11.7</td>
              <td class="num">74.8 → 79.1 ± 17.5</td>
              <td class="strong-num">78.4 → 79.4 ± 1.4</td>
              <td class="num">3.2 → 4.2 ± 2.6%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="num">0.00072 → 0.00041</td>
              <td class="strong-num">80.5 → 78.5 ± 3.7</td>
              <td class="strong-num">83.8 → 88.4 ± 4.6</td>
              <td class="strong-num">84.5 → 79.7 ± 3.3</td>
              <td class="strong-num">19.0 → 13.2 ± 5.9%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="num">0.00183 → 0.00034</td>
              <td class="strong-num">84.3 → 89.8 ± 2.3</td>
              <td class="num">84.8 → 82.2 ± 8.0</td>
              <td class="strong-num">79.1 → 80.1 ± 0.7</td>
              <td class="strong-num">18.2 → 16.7 ± 3.4%</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="num">0.00474 → 0.00041</td>
              <td class="num">23.0 → 29.0 ± 21.7</td>
              <td class="num">70.8 → 79.4 ± 9.4</td>
              <td class="num">79.6 → 79.3 ± 2.9</td>
              <td class="num">6.6 → 5.2 ± 0.8%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="num">0.02474 → 0.00865</td>
              <td class="num">46.4 → 54.1 ± 2.5</td>
              <td class="num">23.7 → 26.4 ± 7.8</td>
              <td class="num">39.1 → 47.2 ± 6.9</td>
              <td class="num">0.0 → 0.5 ± 0.4%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td><code>100k → 1M</code></td>
              <td class="strong-num">0.00332 → 0.00010</td>
              <td class="strong-num">72.7 → 49.5 ± 25.0</td>
              <td class="strong-num">74.7 → 89.0 ± 1.5</td>
              <td class="num">74.6 → 75.7 ± 3.3</td>
              <td class="num">5.5 → 5.6 ± 3.2%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><code>1M</code>에서 <code>deep-16</code>의 과적합이 해소되며(<code>val_loss 33배 감소</code>) <strong><code>19×19</code>는 <code>74.7 → 89.0%</code>로 안정 반등</strong>했습니다(<code>100k</code>에서는 <code>19×19</code>가 과적합 페널티를 받던 상태).</li>
        <li>반면 <strong>긴 경로 외삽(<code>ood_d58</code>)은 <code>1M</code>에서 <code>deep-16</code>이 <code>49.5 ± 25.0%</code>로 오히려 하락</strong>했고, <code>basis2-16</code>(<code>ood_d58 29.0 ± 21.7%</code>)과 <code>hash2-16</code>(<code>ood_d58 54.1 ± 2.5%</code>, <code>19×19 26.4 ± 7.8%</code>, <code>16층 벽 복원 0.5%</code>)도 과적합 완화 후 여전히 루프 3종(<code>78.5~89.8%</code>)에 크게 못 미칩니다.</li>
        <li>조기 수렴 혼동을 배제한 <strong>16층 벽 프로브</strong>에서도 <code>1M</code> 기준 루프 3종이 <code>19×19</code> 단순평균(<code>79.4~80.1%</code> vs <code>75.7%</code>)과 벽 단독 완전복원(<code>ouro-2x8 13.2%</code> · <code>ouro-4x4 16.7%</code> vs <code>deep-16 5.6%</code>) 모두 앞섭니다.</li>
      </ul>
    </section>

    <!-- ================= PART II ================= -->
    <div id="part2" class="part-banner">
      <div class="part-kicker">Part II · Pure Positionless Register (static_wall + R=8)</div>
      <div class="part-title">순수 무위치 레지스터(R=8): 벽 없이 위치 없는 토큰만 주면?</div>
    </div>

    <!-- SECTION 4 -->
    <section id="sec4">
      <h2>4. 순수 무위치 레지스터 성능 및 시드 분산 축소 (<code>R=0</code> vs <code>R=8</code>, 3-시드)</h2>
      <p>벽 업데이트를 완전히 막고(<code>static_wall</code>), 2D 위치 인코딩 없는 학습 가능 레지스터 토큰 8개만 추가했습니다 (<code>dim=128</code>, <code>D=16</code>, <code>n=4,096</code>).</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th>조건</th>
              <th><code>ood_d50</code></th>
              <th><code>ood_d58</code></th>
              <th><code>ood_d58</code> 분산 변화</th>
              <th><code>19×19</code></th>
              <th>차단 낙폭 (<code>d50</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">92.8 ± 2.8</td>
              <td class="num">53.6 ± 23.6</td>
              <td class="num">—</td>
              <td class="num">83.3 ± 4.5</td>
              <td class="num">—</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="num">88.4 ± 6.8</td>
              <td class="strong-num">56.8 ± 8.9</td>
              <td class="num">2.7× 축소</td>
              <td class="num">71.4 ± 18.3</td>
              <td class="strong-num">-14.2 ± 19.5</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">95.8 ± 1.1</td>
              <td class="num">75.7 ± 7.2</td>
              <td class="num">—</td>
              <td class="num">67.2 ± 17.5</td>
              <td class="num">—</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="strong-num">96.8 ± 0.6</td>
              <td class="strong-num">83.6 ± 0.6</td>
              <td class="strong-num">12× 축소</td>
              <td class="num">68.2 ± 11.4</td>
              <td class="strong-num">-7.2 ± 8.2</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">93.7 ± 4.2</td>
              <td class="num">61.0 ± 29.0</td>
              <td class="num">—</td>
              <td class="num">73.6 ± 7.6</td>
              <td class="num">—</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="strong-num">95.3 ± 1.4</td>
              <td class="strong-num">76.5 ± 4.2</td>
              <td class="strong-num">7× 축소</td>
              <td class="strong-num">79.7 ± 5.7</td>
              <td class="num">-1.9 ± 1.1</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">75.8 ± 1.4</td>
              <td class="num">10.4 ± 9.6</td>
              <td class="num">—</td>
              <td class="num">76.0 ± 14.1</td>
              <td class="num">—</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="strong-num">83.4 ± 2.6</td>
              <td class="strong-num">48.2 ± 14.7</td>
              <td class="num">+37.8%p (분산 확대)</td>
              <td class="num">54.7 ± 22.7</td>
              <td class="strong-num">-7.6 ± 2.9</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">77.0 ± 2.6</td>
              <td class="num">65.5 ± 2.2</td>
              <td class="num">—</td>
              <td class="num">12.3 ± 3.7</td>
              <td class="num">—</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="num">71.6 ± 8.9</td>
              <td class="num">50.5 ± 11.8</td>
              <td class="num">악화 (-15.0%p)</td>
              <td class="num">20.5 ± 8.7</td>
              <td class="strong-num">-18.4 ± 6.1</td>
            </tr>
            <tr class="model-sep">
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td><code>R=0</code></td>
              <td class="num">88.9 ± 2.5</td>
              <td class="num">48.4 ± 13.0</td>
              <td class="num">—</td>
              <td class="num">71.4 ± 9.2</td>
              <td class="num">—</td>
            </tr>
            <tr>
              <td class="left"></td>
              <td><strong><code>R=8</code></strong></td>
              <td class="num">88.1 ± 4.2</td>
              <td class="strong-num">47.0 ± 17.2</td>
              <td class="num">악화</td>
              <td class="num">78.9 ± 5.5</td>
              <td class="num">-1.7 ± 1.0</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="caveat-box">
        <strong>조건부 한계 (공간 벽 vs 무위치 <code>R=8</code> 구분):</strong> <code>ouro-2x8</code>(<code>s0/42/123: 83.3/83.2/84.5%</code>)과 <code>ouro-4x4</code>(<code>81.0/77.8/70.9%</code>)는 <code>R=8</code> 추가만으로 <code>ood_d58</code> 평균 상승(<code>+7.9~+15.5%p</code>)과 시드 분산 <code>7~12배</code> 축소를 달성했으나, 단일 블록을 16회 강공유하는 <code>ouro-1x16</code>은 <code>ood_d58</code> 분산은 줄어든 반면 <code>19×19</code>가 하락(<code>83.3 → 71.4%</code>)하는 트레이드오프가 나타났습니다. 소프트 기저 공유 <code>basis2-16</code>도 <code>R=8</code>에서 <code>d58</code>이 <code>10.4 → 48.2%</code>(<code>+37.8%p</code>, 차단 <code>-7.6%p</code>)로 크게 반등했으나 역시 <code>19×19</code>가 하락(<code>76.0 → 54.7%</code>)했고 <code>ouro-2x8(83.6%)</code>에는 크게 못 미칩니다. 반면 무작위 해싱 <code>hash2-16</code>(<code>-15.0%p</code>, 분산 악화·<code>Rewind -15.9%p</code>)과 비공유 <code>deep-16</code>(<code>-1.4%p</code>, 분산 악화·<code>Rewind -33.6%p</code>)은 모두 <code>ood_d58</code>이 하락했습니다.
      </div>
    </section>

    <!-- SECTION 5 -->
    <section id="sec5">
      <h2>5. 순수 레지스터 작동 원리: 시간 왜곡 개입 &amp; 통로 노름 청소 (3-시드)</h2>

      <figure class="viz-card">
        <div class="viz-header">
          <span class="viz-label">Figure 2. static_wall + R=8 Time-Warp 개입 및 층별 통로 노름·어텐션 청소 분석 (s42)</span>
          <button class="bw-toggle" type="button" onclick="toggleMono(this)">원본 컬러 보기</button>
        </div>
        <img class="mono" src="{fig2_uri}" alt="static_wall + R=8 Time-Warp 및 노름/어텐션 청소 분석" />
        <figcaption>
          <div class="fig-guide">
            <div class="fig-guide-title">이 그림 읽는 법 및 패널별 핵심 관찰 (우측 버튼으로 원본 색상 전환 가능)</div>
            <ul>
              <li><strong>시간 왜곡 개입 패널 (<code>ood_d50</code>)</strong>: 추론 중 레지스터 토큰 8개만 조작했을 때 최종 정확도 변화(<code>ΔExact%p</code>)를 보여줍니다. <code>Freeze @L0</code>(초기값 고정)에서는 루프 3종이 크게 떨어지지만, <code>Freeze @L4</code>·<code>Fast-Fwd L4←L12</code>·<code>Rewind L12←L4</code>에서는 루프 3종이 모두 <strong><code>0%p</code> 부근의 평평한 고정점</strong>을 유지합니다. 반면 <code>deep-16</code>은 <code>Rewind L12←L4</code>에서 후반 비공유 층의 노름 스케일이 깨지며 <code>-71.1%p</code>(3-시드 평균 <code>-33.6%p</code>) 급락합니다.</li>
              <li><strong>다른 미로 스왑 (<code>X-Maze Swap L4 / L8</code>)</strong>: 전혀 다른 미로의 레지스터를 통째로 바꿔 끼워도 4개 모델 모두 거의 변화가 없습니다(3-시드 평균 셀 변화율 <code>0.01~0.09%</code>). 즉 <code>R=8</code>은 미로별 개별 정보를 담는 저장고가 아니라 모든 미로에서 공통으로 쓰는 <strong>전역 어텐션 싱크</strong>입니다.</li>
              <li><strong>층별 통로 노름 <code>Max/Med</code> 궤적 (<code>R=0</code> 점선 vs <code>R=8</code> 실선)</strong>: <code>ouro-4x4</code>는 <code>R=0</code>에서 중간~후반 층 통로 노름이 중앙값의 <code>4.5~6배</code>까지 튀었다가 <code>R=8</code>에서 절반 이하로 가라앉습니다. 반면 <code>deep-16</code>은 <code>R=0</code>부터 전 층이 <code>~1.6배</code>로 평탄해 청소할 이상치 자체가 없고, <code>ouro-1x16</code>은 반대로 <code>R=8</code>에서 노름 스파이크가 증폭됩니다.</li>
            </ul>
          </div>
        </figcaption>
      </figure>

      <h3>5-A. 레지스터 시간 왜곡(Time-Warp) 및 다른 미로 바꿔치기 개입 (<code>ood_d50[:256]</code>, 3-시드)</h3>
      <div class="col-guide">
        <ul>
          <li><strong><code>Freeze @L0</code> / <code>Freeze @L4</code></strong>: 0층(입력 직후) 또는 4층 이후 레지스터가 더 업데이트되지 않게 고정했을 때의 <code>Exact%</code> 변화(<code>%p</code>).</li>
          <li><strong><code>Rewind L12←L4</code> (되감기)</strong>: 12층 레지스터를 4층 값으로 덮어썼을 때의 <code>Exact%</code> 변화(<code>0</code>이면 4층 이후 정적 고정점).</li>
          <li><strong><code>X-Swap L4</code> 셀 변화율</strong>: 다른 미로의 4층 레지스터를 통째로 바꿔 끼웠을 때 예측이 바뀐 통로 칸 비율(<code>0%</code>에 가까울수록 공통 싱크).</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th>정상 <code>d50</code></th>
              <th><code>Freeze @L0</code></th>
              <th><code>Freeze @L4</code></th>
              <th><code>Rewind L12←L4</code></th>
              <th><code>X-Swap L4</code> 셀 변화율</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td class="num">89.1 ± 5.5%</td>
              <td class="num">-12.4 ± 15.8</td>
              <td class="num">-0.7 ± 0.7</td>
              <td class="strong-num">0.0 ± 0.0</td>
              <td class="num">0.09 ± 0.10%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td class="num">97.0 ± 0.7%</td>
              <td class="num">-30.9 ± 39.3</td>
              <td class="num">-0.1 ± 0.2</td>
              <td class="strong-num">0.0 ± 0.0</td>
              <td class="num">0.01 ± 0.01%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td class="num">96.0 ± 1.2%</td>
              <td class="num">-7.5 ± 7.6</td>
              <td class="num">-4.7 ± 6.7</td>
              <td class="strong-num">+0.3 ± 0.2</td>
              <td class="num">0.04 ± 0.01%</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td class="num">82.9 ± 3.6%</td>
              <td class="num">-19.1 ± 9.4</td>
              <td class="num">-7.0 ± 2.0</td>
              <td class="strong-num">-1.7 ± 2.4</td>
              <td class="num">0.10 ± 0.07%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td class="num">71.9 ± 8.8%</td>
              <td class="num">-18.5 ± 6.9</td>
              <td class="num">-11.2 ± 6.6</td>
              <td class="strong-num">-15.9 ± 10.0</td>
              <td class="num">0.10 ± 0.06%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td class="num">88.8 ± 4.2%</td>
              <td class="num">-10.0 ± 2.1</td>
              <td class="num">-1.8 ± 1.3</td>
              <td class="strong-num">-33.6 ± 26.9</td>
              <td class="num">0.01 ± 0.01%</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>5-B. 통로 노름 이상치(<code>Max/Med</code>) 변화 (<code>test_id[:256]</code>, <code>R=0</code> vs <code>R=8</code>, 3-시드)</h3>
      <div class="col-guide">
        <ul>
          <li><strong><code>Max/Med</code></strong>: 한 미로 안의 통로 칸 중 <strong>가장 큰 벡터 크기(L2 노름) ÷ 통로 중앙값</strong>. 값이 클수록 특정 통로 1~2칸이 혼자 튀는(ViT 이상치) 현상이 심함.</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델</th>
              <th>전 층 평균 <code>Max/Med</code> (<code>R=0</code>)</th>
              <th>전 층 평균 <code>Max/Med</code> (<code>R=8</code>)</th>
              <th>16층 <code>Max/Med</code> (<code>R=0</code>)</th>
              <th>16층 <code>Max/Med</code> (<code>R=8</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td class="num">2.94 ± 0.38</td>
              <td class="num">7.27 ± 3.96 <span class="note-inline">증폭</span></td>
              <td class="num">2.47 ± 0.60</td>
              <td class="num">4.58 ± 1.99 <span class="note-inline">증폭</span></td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td class="num">4.34 ± 1.46</td>
              <td class="strong-num">3.77 ± 0.87 <span class="note-inline">감소</span></td>
              <td class="num">3.43 ± 1.48</td>
              <td class="strong-num">2.73 ± 0.62 <span class="note-inline">감소</span></td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td class="num">3.03 ± 1.14</td>
              <td class="num">2.86 ± 0.91</td>
              <td class="num">2.80 ± 1.20</td>
              <td class="num">2.39 ± 0.67</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td class="num">1.79 ± 0.08</td>
              <td class="num">1.72 ± 0.35</td>
              <td class="num">1.30 ± 0.04</td>
              <td class="num">1.41 ± 0.03</td>
            </tr>
            <tr>
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td class="num">2.69 ± 0.42</td>
              <td class="num">2.55 ± 0.69</td>
              <td class="num">1.93 ± 0.42</td>
              <td class="num">1.65 ± 0.15</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td class="strong-num">1.64 ± 0.12</td>
              <td class="num">1.84 ± 0.25</td>
              <td class="strong-num">1.51 ± 0.13</td>
              <td class="num">1.48 ± 0.06</td>
            </tr>
          </tbody>
        </table>
      </div>

      <h3>5-C. 실제 2D 통로 L2 노름 맵 시각화 (<code>s42</code>, All-8-PASS <code>ood_d50 #1</code>)</h3>
      <figure class="viz-card">
        <div class="viz-header">
          <span class="viz-label">Figure 3. 실제 2D 통로 L2 노름 맵 — static_wall R=0 vs R=8 (All-8-PASS ood_d50 #1)</span>
          <button class="bw-toggle" type="button" onclick="toggleMono(this)">원본 컬러 보기</button>
        </div>
        <img class="mono" src="{fig3_uri}" alt="2D Corridor L2 Norm Maps: static_wall R=0 vs R=8" />
        <figcaption>
          <div class="fig-guide">
            <div class="fig-guide-title">이 그림 읽는 법 및 행별 관찰 (4개 모델 × 5개 열 · 공통 명암 척도 [0.35×, 4.5×])</div>
            <ul>
              <li><strong>격자 구성</strong>: 4개 행은 Core-4 모델(<code>ouro-1x16, 2x8, 4x4, deep-16</code>), 5개 열은 <code>정답 미로</code> · <code>8층 R=0</code> · <code>8층 R=8</code> · <code>16층 R=0</code> · <code>16층 R=8</code>입니다. 벽 칸은 어둡게 가렸고, 통로 칸의 밝기는 <strong>해당 칸의 은닉 상태 크기(L2 노름) ÷ 통로 중앙값</strong>을 나타냅니다(점선=정답 최단경로, <code>S/G</code>=출발·도착).</li>
              <li><strong><code>ouro-4x4</code> (가장 뚜렷한 ViT식 이상치 정리)</strong>: <code>R=0</code>에서 혼자 극단적으로 튀던 출발점 <code>S</code> 칸(<code>L8 6.28×</code>, <code>L16 5.43×</code>)이 <code>R=8</code>에서 거의 완전히 사라지며(<code>L8 2.82×</code>, <code>L16 1.89×</code>) 전체 맵이 균일하게 정돈됩니다.</li>
              <li><strong><code>ouro-2x8</code> (완만한 완화 + 최단경로 골짜기 유지)</strong>: <code>S</code>와 막다른 길 피크가 완만하게 줄어들면서(<code>L8 6.58× → 5.57×</code>, <code>L16 5.40× → 5.10×</code>), 정답 최단경로를 따라 형성된 어두운 저노름 골짜기가 깔끔하게 유지됩니다.</li>
              <li><strong><code>ouro-1x16</code> (부작용의 시각적 증거)</strong>: <code>R=8</code>에서 <code>S/G</code>와 막다른 길 끝의 고노름이 <strong>오히려 증폭</strong>되며(<code>L8 4.34× → 11.46×</code>, <code>L16 7.28× → 8.28×</code>), <code>19×19</code> 하락 부작용과 정확히 일치합니다.</li>
              <li><strong><code>deep-16</code> (정리할 이상치 자체가 없음)</strong>: 애초에 <code>R=0</code>부터 맵 전체가 평탄해(<code>L8 1.64× → 1.44×</code>, <code>L16 2.37× → 1.62×</code>) <code>R=8</code>로 얻을 청소 이득이 없습니다.</li>
              <li><strong>왜 <code>R=8</code> 후에도 막다른 길 끝은 밝게 남는가?</strong> <code>R=8</code>은 2D 위치 정보가 없는 전역 싱크이므로 <code>S</code> 같은 단일 전역 스파이크만 흡수합니다. 벽이 얼어 있는(<code>static_wall</code>) 상태에서 막다른 길을 가지치기하려면 2D 좌표를 가진 막다른 길 끝 통로 칸 자체가 강한 신호를 유지해야 하기 때문입니다.</li>
            </ul>
          </div>
        </figcaption>
      </figure>
    </section>

    <!-- ================= PART III ================= -->
    <div id="part3" class="part-banner">
      <div class="part-kicker">Part III · Causal Dual-State Mechanism &amp; Full-Grid Supervision Control</div>
      <div class="part-title">인과적 이중 상태(h_t, c_t) 증명 · 알고리즘 해부 · 전 토큰 감독(wall_target = 0)</div>
    </div>

    <!-- SECTION 6 -->
    <section id="sec6">
      <h2>6. 벽은 실제 추론에서 무엇을 하는가: 역할 분화 · 인과 조향 · 알고리즘 해부 · 전파 가속 (3-시드)</h2>
      <p>
        Part I이 <em>"벽에 정답 정보가 풍부하게 담긴다"</em>를 보였다면, 섹션 6은
        <strong>(1) 벽과 통로가 기하학적으로 어떻게 역할을 분화하는지</strong>,
        <strong>(2) 벽이 단순 수동적 메아리가 아니라 통로 결정을 인과적으로 조향하는지</strong>,
        <strong>(3) 벽에 어떤 알고리즘 변수가 담기고 실제 어떤 추론 실패를 해결하는지</strong>를 3-시드로 검증합니다.
      </p>

      <h3>6-A. 출력 부분공간 분리 &amp; <code>L8→L16</code> 동일 언어 유지 (<code>100k global</code>, 3-시드)</h3>
      <div class="col-guide">
        <ul>
          <li><strong><code>E_out</code> (출력 축 투영 에너지)</strong>: <code>model.norm</code> 통과 후 이진 결정 축 <code>v_out = (w_1 - w_0)/||w_1 - w_0||</code> 방향 에너지 비율(<code>cos²θ</code>). 낮을수록 출력 헤드와 직교하는 영공간(내부 작업 공간)에 머무름.</li>
          <li><strong><code>L8→L16</code> 벽 교차 읽기 F1</strong>: 8층 벽에서만 학습한 단순 선형 분류기 1개를 <strong>재학습 없이 16층 벽에 그대로 적용</strong>해 맞힌 F1(전 층이 같은 언어로 벽 상태를 누적하는지 측정).</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델 (<code>global</code>)</th>
              <th><code>d58 L16</code> 통로 <code>E_out</code></th>
              <th><code>d58 L16</code> 벽 <code>E_out</code></th>
              <th><code>cos(L8, L16)</code> 벽</th>
              <th><code>L8→L16</code> 벽 교차 읽기 F1</th>
              <th><code>id L16</code> 벽/통로 노름비</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="num">19.8%</td>
              <td class="strong-num">2.9% <span class="note-inline">97% 영공간</span></td>
              <td class="strong-num">0.799</td>
              <td class="strong-num">79.3 ± 9.1%</td>
              <td class="num">1.07×</td>
            </tr>
            <tr>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="num">26.1%</td>
              <td class="strong-num">4.2% <span class="note-inline">96% 영공간</span></td>
              <td class="strong-num">0.800</td>
              <td class="strong-num">87.5 ± 3.3%</td>
              <td class="num">0.96×</td>
            </tr>
            <tr>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="num">28.5%</td>
              <td class="strong-num">4.9% <span class="note-inline">95% 영공간</span></td>
              <td class="strong-num">0.840</td>
              <td class="strong-num">73.5 ± 11.4%</td>
              <td class="num">0.96×</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="num">9.8%</td>
              <td class="strong-num">5.8% <span class="note-inline">94% 영공간</span></td>
              <td class="strong-num">0.862</td>
              <td class="strong-num">80.0 ± 8.1%</td>
              <td class="num">0.99×</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="num">17.6%</td>
              <td class="strong-num">4.6% <span class="note-inline">95% 영공간</span></td>
              <td class="strong-num">0.861</td>
              <td class="strong-num">70.3 ± 13.1%</td>
              <td class="num">0.92×</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">25.1%</td>
              <td class="num">9.7%</td>
              <td class="num">0.572</td>
              <td class="num">24.8 ± 13.3%</td>
              <td class="num">0.91×</td>
            </tr>
            <tr>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">34.2%</td>
              <td class="num">10.5%</td>
              <td class="num">0.813</td>
              <td class="num">16.0 ± 21.9%</td>
              <td class="num">1.03×</td>
            </tr>
            <tr>
              <td class="left"><code>deep-16_d64</code></td>
              <td class="num">75.4%</td>
              <td class="num">18.9%</td>
              <td class="num">0.627</td>
              <td class="num">54.9 ± 6.9%</td>
              <td class="num">0.63×</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16_d128</code></strong></td>
              <td class="num">79.8%</td>
              <td class="num">49.5% <span class="note-inline">id 74.0%</span></td>
              <td class="num">0.412 <span class="note-inline">통로 0.134</span></td>
              <td class="num">34.2 ± 6.9%</td>
              <td class="num">0.74×</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><strong>자발적 이중 상태 분리:</strong> <code>deep-16</code>은 층마다 기저를 회전시키며 계산하다(<code>cos 0.134</code>) 마지막 <code>L15–L16</code>에서 통로(<code>id 93.7%</code>)와 벽(<code>id 74.0%</code>)을 한꺼번에 출력 축에 정렬합니다. 반면 루프 5종은 매 반복 같은 가중치 제약 때문에 <strong>통로(<code>h_t</code>, 출력 정렬)</strong>와 <strong>벽(<code>c_t</code>, 영공간 <code>94~97%</code> · <code>L8→L16</code> 동일 언어 <code>70~88%</code>)</strong>을 자발적으로 분리합니다.</li>
      </ul>

      <h3>6-B. 능동적 인과 결합 — 통로 토큰 0% 수정 벽 개입 (<code>ood_d58[:512]</code>, <code>@L8</code>, 3-시드)</h3>
      <div class="col-guide">
        <ul>
          <li><strong><code>Mean-Ablate @L8</code></strong>: <code>L9</code> 직전 딱 1회, 각 벽 칸 <code>(r, c)</code>을 512개 미로의 좌표별 평균 벽 벡터로 치환(층 분포·위치·공통 싱크·통로 100% 보존, 현재 미로 고유 기억만 삭제; <code>L9~L16</code> 정상 실행).</li>
          <li><strong>국소 의미 조향 (<code>비경로벽 +2Δ</code>)</strong>: 같은 미로 내 <code>Δ = mean(경로벽) − mean(비경로벽)</code>을 <strong>비경로 벽에만</strong> 더했을 때 인접 비경로 통로가 <code>0→1</code>로 뒤집히는 비율을 동일 노름 직교 랜덤 벡터 및 단일 가지 패치(대상 vs 비대상)와 대조.</li>
        </ul>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델 (<code>ood_d58 @L8</code>)</th>
              <th><code>Mean-Ablate</code> (ΔEx)</th>
              <th>경로벽 vs 비경로벽 삭제</th>
              <th>비경로벽 <code>+2Δ</code> (<code>0→1</code>)</th>
              <th>직교 랜덤 (<code>0→1</code>)</th>
              <th>단일가지 (대상 / 비대상)</th>
            </tr>
          </thead>
          <tbody>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16_d128</code></strong></td>
              <td class="strong-num">-41.2 ± 32.0</td>
              <td class="num">-22.1 vs -8.3</td>
              <td class="strong-num">1.47%</td>
              <td class="num">0.25% <span class="note-inline">5.9×</span></td>
              <td class="strong-num">2.47% / 0.05% <span class="note-inline">49×</span></td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8_d128</code></strong></td>
              <td class="strong-num">-28.8 ± 10.1</td>
              <td class="num">-10.6 vs +1.2</td>
              <td class="strong-num">1.06%</td>
              <td class="num">0.39% <span class="note-inline">2.7×</span></td>
              <td class="strong-num">1.54% / 0.11% <span class="note-inline">14×</span></td>
            </tr>
            <tr>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="num">-11.7 ± 1.0</td>
              <td class="num">-2.4 vs +0.5</td>
              <td class="num">0.05%</td>
              <td class="num">0.05%</td>
              <td class="num">0.03% / 0.01%</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="strong-num">-41.2 ± 10.0</td>
              <td class="num">-9.4 vs +0.3</td>
              <td class="strong-num">0.58%</td>
              <td class="num">0.08% <span class="note-inline">7.3×</span></td>
              <td class="strong-num">0.88% / 0.05% <span class="note-inline">18×</span></td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="num">-12.6 ± 10.2</td>
              <td class="num">-2.5 vs -0.3</td>
              <td class="strong-num">0.28%</td>
              <td class="num">0.04% <span class="note-inline">7.0×</span></td>
              <td class="strong-num">0.41% / 0.01% <span class="note-inline">41×</span></td>
            </tr>
            <tr class="group-sep">
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">-20.4 ± 18.5</td>
              <td class="num">-14.2 vs -3.8</td>
              <td class="num">1.25% <span class="note-inline">1M 0.08%</span></td>
              <td class="num">0.45% <span class="note-inline">2.8×</span></td>
              <td class="num">1.65% / 0.14% <span class="note-inline">12×</span></td>
            </tr>
            <tr>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">-7.2 ± 3.6</td>
              <td class="num">-2.4 vs -0.7</td>
              <td class="num">0.03%</td>
              <td class="num">0.01%</td>
              <td class="num">0.01% / 0.00%</td>
            </tr>
            <tr>
              <td class="left"><code>deep-16_d64</code></td>
              <td class="num">+0.3 ± 1.5</td>
              <td class="num">-0.3 vs +1.4</td>
              <td class="num">0.06%</td>
              <td class="num">0.04%</td>
              <td class="num">0.14% / 0.00%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16_d128</code></strong></td>
              <td class="num">-11.1 ± 8.0</td>
              <td class="num">-3.6 vs +0.5</td>
              <td class="strong-num">0.02%</td>
              <td class="num">0.00%</td>
              <td class="num">0.05% / 0.00%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><strong>수동적 메아리 반증 (<code>R=8</code>과 정반대):</strong> 동일 <code>ood_d50</code> 분할에서 <code>R=8</code>은 <code>X-Swap Flip 0.01~0.09%</code>·<code>Rewind 0.0%p</code>였으나, <code>global</code> 벽은 공유 좌표 <code>X-Swap @L4 Flip 1.0~11.3%</code>(100배 이상)·<code>Rewind -15.6~-36.5%p</code>입니다. 특히 통로 무손상 상태에서 비경로 벽에만 <code>+2Δ</code>를 더하면 강공유 루프 4종(<code>1x16/2x8</code>)에서는 <strong>바로 옆 그 가지 통로만 골라 <code>14~49배</code> 국소 반전</strong>하는 반면, <code>deep-16_d128</code>은 <strong><code>0.02%</code></strong>로 사실상 반응이 0입니다.</li>
      </ul>

      <h3>6-C. 벽에 담긴 실제 알고리즘 변수 X-Ray (<code>L4 → L8 → L16</code>, 3-시드)</h3>
      <p>
        <code>val_id</code> 512개 미로에서 정확한 BFS 변수로 단순 선형(Ridge) 프로브를 학습하고 <code>test_id</code> 256개 미로의 벽 토큰에서 평가했습니다.
      </p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">벽에 담긴 알고리즘 변수 (선형 프로브)</th>
              <th><code>ouro-1x16_d128</code> (<code>L4→L8→L16</code>)</th>
              <th><code>ouro-2x8_d384</code> (<code>L4→L8→L16</code>)</th>
              <th><code>deep-16_d128</code> (<code>L4→L8→L16</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr class="highlight-row">
              <td class="left"><strong>양방향 파면 <code>min(d_S, d_G)</code></strong> (R²)</td>
              <td class="strong-num">0.59 → 0.73 → 0.71</td>
              <td class="strong-num">0.57 → 0.78 → 0.78</td>
              <td class="num">0.28 → 0.58 → 0.83</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong>테두리 외벽(<code>Border</code>) 전역 길이 <code>d*</code></strong> (R²)</td>
              <td class="strong-num">0.38 → 0.76 → 0.97</td>
              <td class="strong-num">0.40 → 0.90 → 0.99</td>
              <td class="num">0.13 → 0.22 → 0.94</td>
            </tr>
            <tr>
              <td class="left"><strong>우회 비용 <code>Slack (d_S+d_G−d*)</code></strong> (R²)</td>
              <td class="strong-num">0.36 → 0.59 → 0.70</td>
              <td class="strong-num">0.36 → 0.68 → 0.74</td>
              <td class="num">0.14 → 0.30 → 0.80</td>
            </tr>
            <tr>
              <td class="left"><strong>4방향별 정답 (<code>N/S/E/W</code>)</strong> (F1)</td>
              <td class="num">6% → 11% → 38%</td>
              <td class="strong-num">29% → 56% → 90%</td>
              <td class="num">10% → 19% → 61%</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><code>S/G</code> 절대 좌표 (R²) <span class="note-inline">없음</span></td>
              <td class="num">0.04 → 0.04 → 0.03</td>
              <td class="num">0.18 → 0.23 → 0.25</td>
              <td class="num">0.05 → 0.06 → 0.13</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><strong>전반부 실시간 BFS 격자 + 외벽 <code>d*</code> 보드:</strong> 루프 벽에는 <code>S/G</code> 절대 좌표가 아니라 <strong>양방향 BFS 파면 거리(<code>d_S, d_G</code>), 우회 비용(<code>Slack</code>), 인접 4방향 정답</strong>이 <code>L4~L8</code>부터 실시간으로 채워지며, 경로에서 떨어진 맨 바깥 <strong>외벽(<code>Border</code>)</strong>까지 <code>L8</code>에 <code>0.76~0.90</code>·<code>L16</code>에 <code>0.97~0.99</code>로 전역 최단거리 <code>d*</code>를 방송합니다. 반면 <code>deep-16</code>은 <code>L8</code>까지 외벽 <code>0.22</code>로 거의 비어 있다가 막판(<code>L12~L16</code>)에 뒤늦게 올라옵니다.</li>
      </ul>

      <h3>6-D. 벽이 해결하는 추론 실패(<code>n=4,096</code>) &amp; 테스트 시점 깊이 외삽(<code>K=16→48</code>)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델 (3-시드 평균)</th>
              <th><code>SW→GL</code> 구제 중 <strong>경로 끊김</strong></th>
              <th>사이클 오류</th>
              <th><code>L14</code> Exact (<code>SW→GL</code>)</th>
              <th><code>K=16 → 20</code> (<code>SW / GL</code>)</th>
              <th><code>K=48</code> (<code>SW / GL</code>)</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="strong-num">85.4% <span class="note-inline">FN 65%</span></td>
              <td class="num">0.6%</td>
              <td class="num">6.7 → 32.9%</td>
              <td class="num">51.7→78.0 / <strong>83.2→96.1%</strong></td>
              <td class="num">54.0 / <strong>85.7%</strong></td>
            </tr>
            <tr>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="strong-num">92.1% <span class="note-inline">FN 80%</span></td>
              <td class="num">0.2%</td>
              <td class="num">24.4 → 40.9%</td>
              <td class="num">74.8→96.3 / 79.8→94.8%</td>
              <td class="num"><strong>93.2</strong> / 56.7%</td>
            </tr>
            <tr>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="strong-num">95.9% <span class="note-inline">FN 84%</span></td>
              <td class="num">0.1%</td>
              <td class="num">7.4 → 4.1%</td>
              <td class="num">60.6→93.7 / <strong>83.8→97.3%</strong></td>
              <td class="num">55.2 / 51.0%</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="strong-num">90.8% <span class="note-inline">FN 80%</span></td>
              <td class="num">0.2%</td>
              <td class="strong-num">28.0 → 57.1%</td>
              <td class="num">62.5→90.0 / <strong>91.1→98.2%</strong></td>
              <td class="num">64.9 / <strong>88.5%</strong></td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="strong-num">97.3% <span class="note-inline">FN 92%</span></td>
              <td class="num">0.2%</td>
              <td class="strong-num">32.8 → 76.2%</td>
              <td class="num">72.3→95.2 / <strong>98.5→99.9%</strong></td>
              <td class="num">54.0 / <strong>90.6%</strong></td>
            </tr>
            <tr class="group-sep">
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="strong-num">98.6% <span class="note-inline">FN 99%</span></td>
              <td class="num">0.0%</td>
              <td class="num">0.0 → 0.0%</td>
              <td class="num">— <span class="note-inline">확장 불가</span></td>
              <td class="num">—</td>
            </tr>
            <tr>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="strong-num">91.4% <span class="note-inline">FN 91%</span></td>
              <td class="num">0.0%</td>
              <td class="num">0.2 → 0.0%</td>
              <td class="num">— <span class="note-inline">확장 불가</span></td>
              <td class="num">—</td>
            </tr>
            <tr>
              <td class="left"><code>deep-16_d128</code></td>
              <td class="strong-num">98.4% <span class="note-inline">FN 92%</span></td>
              <td class="num">0.0%</td>
              <td class="num">0.4 → 0.0%</td>
              <td class="num">— <span class="note-inline">확장 불가</span></td>
              <td class="num">—</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="caveat-box">
        <strong>기각된 예측 및 트레이드오프 (정직한 보고):</strong>
        (1) <strong>ViT식 통로 노름 정리 기각</strong> — <code>SW→GL</code>에서 통로 <code>Max/Med</code>는 <code>ouro-1x16_d512</code>(<code>7.31→1.85</code>) 외 미개선.
        (2) <strong>사이클 분기 해결 기각</strong> — 구제 실패의 <code>85.4~98.4%</code>가 <strong>장거리 경로 끊김(Path Break)</strong>이며 사이클 오류는 <code>0.0~0.6%</code>뿐. 벽의 핵심 추론 기능은 <strong>유효 파면 전파 속도 2~4층 가속</strong>(<code>L14</code> 수렴 2~5배 · <code>SW</code> <code>K=16→20</code> 시 <code>+21~33%p</code> 급반등).
        (3) <strong>소형 루프 <code>K=48</code> 드리프트</strong> — 대형 루프(<code>d512/d384</code>)와 <code>1x16_d128</code>은 <code>K=48</code>에서도 <code>GL(85.7~90.6%) &gt; SW(54.0~64.9%)</code>이나, 소형 <code>2x8/4x4</code> 일부 시드(<code>s42</code>)에서는 게이트 없는 벽 상태 드리프트로 <code>K=32~48</code>에서 <code>GL</code>이 붕괴(<code>3.7%, 5.2%</code>).
      </div>
    </section>

    <!-- SECTION 7 -->
    <section id="sec7">
      <h2>7. 전 토큰 감독 통제 (<code>wall_target = 0</code>, 손실 없는 토큰 = 0개, 3-시드)</h2>
      <p>
        <em>"벽에 출력 손실이 없어서(<code>target = -100</code>) 생긴 미로 특수 현상 아닌가?"</em>라는 반론을 정면 검증하기 위해,
        <strong>모든 225칸(벽 포함)에 <code>wall_target = 0</code> 출력 손실을 직접 부과</strong>해
        Part I 전체(<code>basis2-16·hash2-16</code> 포함 9모델 <code>0.21M~3.54M</code> + <code>1M</code> 6모델, 3-시드)를 동일 하이퍼파라미터로 재현했습니다.
        전 모델이 벽 <code>0</code> 예측 정확도 <strong><code>100.0%</code></strong>를 달성했습니다.
      </p>

      <figure class="viz-card">
        <div class="viz-header">
          <span class="viz-label">Figure 4. 전 토큰 감독(wall_target = 0, 모든 225칸 감독) 8모델 요약 — 출력 축 압사 vs 영공간 보존 &amp; 인과 의존도 (3-시드 · 표에는 hash2-16 포함 9모델 수록)</span>
        </div>
        <img src="{fig4_uri}" alt="Full-Grid Supervision Control (wall_target = 0): Loop vs Non-Loop (3-Seed Mean ± Std)" />
        <figcaption>
          <div class="fig-guide">
            <div class="fig-guide-title">이 그림 읽는 법 및 핵심 관찰 (전 모델 벽 0 정확도 100.0% 달성 · 3-시드 오차막대)</div>
            <ul>
              <li><strong>패널 (a) <code>L16 Wall Output-Axis Energy (ood_d58)</code></strong>: 벽에 <code>0</code> 출력 손실을 걸면(검은/빗금 막대) <strong>비공유 <code>deep-16</code> 2종(<code>d64, d128</code>)은 벽 에너지의 <code>95.5~96.8%</code>(<code>id 96.4~97.9%</code>)가 1차원 출력 축(<code>-v_out</code>)에 완전히 납작하게 압사</strong>됩니다. 반면 엄격한 루프 5종은 <code>12.6~38.3%</code>만 출력 축에 쓰고 <strong>나머지 <code>62~87%</code>를 직교 영공간에 그대로 보존</strong>합니다(<code>basis2-16 53.9%</code>는 정확히 중간).</li>
              <li><strong>패널 (b) <code>Wall Causal Reliance (Mean-Ablate @L8)</code></strong>: <code>wall_target = 0</code>에서 <code>L8</code> 벽의 미로별 고유 기억만 삭제(통로 0% 수정)하면 <strong>비공유 <code>deep-16</code> 2종 모두 낙폭 <code>-1.2%p</code>로 벽 작업 메모리 의존도가 완전히 소멸</strong>하는 반면, <strong>루프 5종 전원은 <code>-8.3 ~ -43.8%p</code> 인과 의존도를 끝까지 유지</strong>합니다.</li>
              <li><strong>패널 (c) <code>SharedWall L8 F1 &amp; L16 Wall-Only Exact</code></strong>: 전 토큰 감독 상태에서도 Part I의 <strong><code>SharedWall L8</code> 계단 분리(루프 <code>67.0~74.2%</code> vs 비루프 <code>42.8~49.3%</code>)</strong>와 <strong>16층 벽 단독 완전복원(대형 루프 <code>30.9~42.2%</code> vs <code>deep-16 0.1~3.8%</code>)</strong>이 그대로 유지됩니다.</li>
            </ul>
          </div>
        </figcaption>
      </figure>

      <h3>7-A. 9모델 파라미터 통제 재현 (<code>0.21M~3.54M</code>, <code>100k wall_target = 0</code>, 3-시드)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델 (<code>wall_target=0</code>)</th>
              <th><code>ood_d58</code> (<code>wt0</code> / 기존)</th>
              <th><code>19×19</code> (<code>wt0</code> / 기존)</th>
              <th>전층공유벽 <code>L8</code> F1</th>
              <th><code>L16</code> 벽 단독복원 (<code>id / 19×19</code>)</th>
              <th><code>d58 L16</code> 벽 <code>E_out</code></th>
              <th><code>Mean-Ablate @L8</code></th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="left"><code>ouro-1x16_d128</code></td>
              <td class="strong-num">84.8 / 83.6</td>
              <td class="num">63.0 / 74.8</td>
              <td class="strong-num">73.8 ± 1.2</td>
              <td class="num">8.1% / 0.3%</td>
              <td class="strong-num">33.3%</td>
              <td class="strong-num">-43.8 ± 12.5</td>
            </tr>
            <tr>
              <td class="left"><code>ouro-2x8_d128</code></td>
              <td class="num">77.1 / 80.5</td>
              <td class="strong-num">87.8 / 83.8</td>
              <td class="strong-num">70.6 ± 0.6</td>
              <td class="strong-num">21.6% / 1.8%</td>
              <td class="strong-num">31.0%</td>
              <td class="strong-num">-21.2 ± 3.7</td>
            </tr>
            <tr>
              <td class="left"><code>ouro-4x4_d128</code></td>
              <td class="num">81.8 / 84.3</td>
              <td class="strong-num">86.5 / 84.8</td>
              <td class="strong-num">67.0 ± 2.2</td>
              <td class="strong-num">22.5% / 1.4%</td>
              <td class="strong-num">38.3%</td>
              <td class="num">-8.3 ± 6.3</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
              <td class="strong-num">91.1 / 91.4</td>
              <td class="strong-num">97.9 / 97.5</td>
              <td class="strong-num">74.2 ± 4.2</td>
              <td class="strong-num">42.2% / 10.8%</td>
              <td class="strong-num">12.6%</td>
              <td class="strong-num">-12.0 ± 8.1</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
              <td class="strong-num">91.7 / 98.7</td>
              <td class="strong-num">97.5 / 99.1</td>
              <td class="strong-num">74.0 ± 2.6</td>
              <td class="strong-num">30.9% / 5.9%</td>
              <td class="strong-num">16.1%</td>
              <td class="strong-num">-23.7 ± 13.3</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><code>basis2-16_d128</code></td>
              <td class="num">47.7 / 23.0</td>
              <td class="num">65.8 / 70.8</td>
              <td class="num">48.5 ± 6.4</td>
              <td class="num">1.9% / 0.1%</td>
              <td class="num">53.9%</td>
              <td class="num">-30.9 ± 23.5</td>
            </tr>
            <tr>
              <td class="left"><code>hash2-16_d128</code></td>
              <td class="num">44.5 / 46.4</td>
              <td class="num">17.3 / 23.7</td>
              <td class="num">34.1 ± 13.0</td>
              <td class="num">0.8% / 0.0%</td>
              <td class="num">63.4%</td>
              <td class="num">-4.2 ± 3.2</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16_d64</code></strong></td>
              <td class="num">57.0 / 67.9</td>
              <td class="num">37.9 / 47.7</td>
              <td class="num">42.8 ± 5.0</td>
              <td class="num">0.1% / 0.0%</td>
              <td class="strong-num">95.5%</td>
              <td class="strong-num">-1.2 ± 0.3</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16_d128</code></strong></td>
              <td class="num">65.6 / 72.7</td>
              <td class="num">85.7 / 74.7</td>
              <td class="num">49.3 ± 1.3</td>
              <td class="num">3.8% / 0.0%</td>
              <td class="strong-num">96.8%</td>
              <td class="strong-num">-1.2 ± 2.0</td>
            </tr>
          </tbody>
        </table>
      </div>
      <ul class="findings">
        <li><strong>보조 지표도 전원 분리 유지:</strong> <code>wall_target = 0</code>에서 <code>cos(L8, L16)</code> 벽은 루프 5종 <strong><code>0.742~0.936</code></strong> vs 비루프 4종 <code>0.266~0.604</code>(<code>hash2-16 0.604</code>), <code>L16</code> 단순평균 <code>19×19</code> 전이는 루프 5종 <strong><code>78.6~83.0%</code></strong> vs 비루프 4종 <code>34.8~74.6%</code>(<code>hash2-16 38.9%</code>)로 겹침 없이 갈립니다. 특히 <code>hash2-16</code>은 <code>1M wall_target = 0</code>에서 <code>Mean-Ablate @L8 = -0.3 ± 4.3%p</code>로 벽 인과 의존도가 완전히 사라집니다.</li>
      </ul>

      <h3>7-B. <code>1M</code> 데이터 통제 재현 (<code>wall_target = 0</code> vs 기존 <code>-100</code>, 3-시드)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th class="left">모델 (<code>1M, d128</code>)</th>
              <th><code>val_id</code> loss (<code>wt0</code> / 기존)</th>
              <th><code>ood_d58</code> (<code>wt0</code> / 기존)</th>
              <th><code>19×19</code> (<code>wt0</code> / 기존)</th>
              <th><code>L16</code> 벽 평균 (<code>19×19</code> F1)</th>
              <th><code>L16</code> 벽 단독복원 (<code>id</code>, <code>wt0</code> / 기존)</th>
            </tr>
          </thead>
          <tbody>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-1x16</code></strong></td>
              <td class="num">0.00311 / 0.00175</td>
              <td class="strong-num">94.4 ± 0.4 / 82.0</td>
              <td class="num">54.0 ± 3.2 / 79.1</td>
              <td class="num">76.5%</td>
              <td class="strong-num">7.5% / 4.2%</td>
            </tr>
            <tr class="highlight-row">
              <td class="left"><strong><code>ouro-2x8</code></strong></td>
              <td class="num">0.00053 / 0.00041</td>
              <td class="strong-num">91.4 ± 5.8 / 78.5</td>
              <td class="num">83.8 ± 14.6 / 88.4</td>
              <td class="num">77.4%</td>
              <td class="strong-num">10.3% / 13.2%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>ouro-4x4</code></strong></td>
              <td class="num">0.00073 / 0.00034</td>
              <td class="num">67.9 ± 17.8 / 89.8</td>
              <td class="strong-num">85.2 ± 5.2 / 82.2</td>
              <td class="strong-num">78.8%</td>
              <td class="strong-num">16.5% / 16.7%</td>
            </tr>
            <tr class="group-sep">
              <td class="left"><strong><code>basis2-16</code></strong></td>
              <td class="num">0.00237 / 0.00041</td>
              <td class="strong-num">69.1 ± 12.8 / 29.0</td>
              <td class="num">56.3 ± 7.0 / 79.4</td>
              <td class="num">69.8%</td>
              <td class="num">3.1% / 5.2%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>hash2-16</code></strong></td>
              <td class="num">0.01029 / 0.00865</td>
              <td class="num">49.4 ± 11.0 / 54.1</td>
              <td class="num">19.8 ± 14.2 / 26.4</td>
              <td class="num">29.6%</td>
              <td class="num">0.5% / 0.5%</td>
            </tr>
            <tr>
              <td class="left"><strong><code>deep-16</code></strong></td>
              <td class="num">0.00102 / 0.00010</td>
              <td class="num">42.9 ± 23.2 / 49.5</td>
              <td class="num">85.3 ± 6.1 / 89.0</td>
              <td class="num">75.0%</td>
              <td class="num">2.7% / 5.6%</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="caveat-box">
        <strong>트레이드오프 및 Vision·LLM 일반화 함의:</strong>
        (1) <strong>트레이드오프</strong> — <code>wall_target = 0</code>에서 <code>ouro-2x8_d384</code> <code>d58</code>(<code>98.7→91.7%</code>), <code>ouro-1x16</code> <code>19×19</code>(<code>74.8→63.0%</code>, <code>1M 79.1→54.0%</code>), <code>1M ouro-4x4</code> <code>d58</code>(<code>89.8→67.9%</code>)은 하락했고, <code>L8</code> 1D 선형 조향(<code>+2Δ</code>)도 <code>ouro-1x16_d128</code>(<code>2.68%</code>, <code>35×</code> 국소)만 강하게 남고 <code>2x8/d512/d384</code>는 <code>0.04~0.13%</code>로 약화됐습니다(반면 <code>deep-16_d128</code> <code>100k 19×19</code>는 <code>74.7→85.7%</code> 상승).
        (2) <strong>실전 일반화 의미</strong> — 손실 마스킹(<code>-100</code>)이 필수 조건이 아니므로, <strong>모든 토큰에 손실이 걸리는 세그멘테이션 배경 패치나 LLM 사전학습의 저엔트로피 토큰(구두점·기능어·필러)</strong>에서도 Untied는 출력 축에 압사시켜 버리는 반면, Looped는 직교 영공간을 잠재 작업 메모리(<code>c_t</code>)로 재활용하는 구조적 강점이 성립합니다.
      </div>
    </section>

    <!-- ================= APPENDIX A (COLLAPSIBLE) ================= -->
    <details id="appendix" class="appendix">
      <summary>부록 A. 반대 질문 2개 비교 (Register Token 원 논문 방식, 수렴 완료 16층, 3-시드)</summary>
      <div class="appendix-body">
        <p>
          모든 모델이 수렴을 마친 <strong>16층</strong>에서 벽 <strong>단 1칸</strong>만 꺼내서
          <strong>자기 자리 정보(원래 행·열 <code>(r, c)</code>)</strong>와
          <strong>미로 전체 정보(미로 전체 최단경로 길이)</strong>를 동시에 선형 회귀(<code>R²</code>)로 예측한 보충 실험입니다
          (<code>L0</code> 기저 전원 <code>0.000</code>, 8층 조기 수렴 혼동 배제).
        </p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="left">그룹</th>
                <th class="left">모델</th>
                <th>자기 위치 <code>(r, c)</code> R²</th>
                <th>주변 4칸 경계 정확도</th>
                <th>미로 전체 길이 R² (벽 1칸)</th>
                <th>미로 전체 길이 R² (통로 1칸)</th>
                <th>벽 − 통로</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="left"><span class="tag loop">Small Loop</span></td>
                <td class="left"><code>ouro-1x16_d128</code></td>
                <td class="strong-num">0.266 ± 0.106</td>
                <td class="num">78.3 ± 3.5%</td>
                <td class="strong-num">0.955 ± 0.044</td>
                <td class="num">0.929 ± 0.065</td>
                <td class="num">+0.026</td>
              </tr>
              <tr>
                <td class="left"><span class="tag loop">Small Loop</span></td>
                <td class="left"><code>ouro-2x8_d128</code></td>
                <td class="num">0.496 ± 0.215</td>
                <td class="num">91.3 ± 2.6%</td>
                <td class="strong-num">0.971 ± 0.010</td>
                <td class="num">0.963 ± 0.009</td>
                <td class="num">+0.008</td>
              </tr>
              <tr>
                <td class="left"><span class="tag loop">Med Loop</span></td>
                <td class="left"><code>ouro-4x4_d128</code></td>
                <td class="num">0.721 ± 0.073</td>
                <td class="num">96.9 ± 0.3%</td>
                <td class="strong-num">0.950 ± 0.026</td>
                <td class="num">0.927 ± 0.031</td>
                <td class="num">+0.023</td>
              </tr>
              <tr class="highlight-row">
                <td class="left"><span class="tag loop">Large Loop</span></td>
                <td class="left"><strong><code>ouro-1x16_d512</code></strong></td>
                <td class="num">0.802 ± 0.045</td>
                <td class="num">99.2 ± 0.4%</td>
                <td class="strong-num">0.987 ± 0.011</td>
                <td class="num">0.984 ± 0.013</td>
                <td class="num">+0.003</td>
              </tr>
              <tr class="highlight-row">
                <td class="left"><span class="tag loop">Large Loop</span></td>
                <td class="left"><strong><code>ouro-2x8_d384</code></strong></td>
                <td class="num">0.806 ± 0.027</td>
                <td class="num">99.5 ± 0.5%</td>
                <td class="strong-num">0.994 ± 0.001</td>
                <td class="num">0.990 ± 0.001</td>
                <td class="num">+0.003</td>
              </tr>
              <tr class="group-sep">
                <td class="left"><span class="tag nonloop">Soft Sharing</span></td>
                <td class="left"><code>basis2-16_d128</code></td>
                <td class="num">0.521 ± 0.185</td>
                <td class="num">93.1 ± 2.4%</td>
                <td class="num">0.929 ± 0.024</td>
                <td class="num">0.903 ± 0.029</td>
                <td class="num">+0.027</td>
              </tr>
              <tr>
                <td class="left"><span class="tag nonloop">Depth Hash</span></td>
                <td class="left"><code>hash2-16_d128</code></td>
                <td class="strong-num">0.923 ± 0.011</td>
                <td class="num">96.3 ± 1.1%</td>
                <td class="num">0.945 ± 0.015</td>
                <td class="num">0.839 ± 0.075</td>
                <td class="num">+0.106</td>
              </tr>
              <tr>
                <td class="left"><span class="tag nonloop">Small Untied</span></td>
                <td class="left"><code>deep-16_d64</code></td>
                <td class="num">0.761 ± 0.094</td>
                <td class="num">92.3 ± 3.0%</td>
                <td class="num">0.922 ± 0.010</td>
                <td class="num">0.803 ± 0.008</td>
                <td class="num">+0.120</td>
              </tr>
              <tr>
                <td class="left"><span class="tag nonloop">Large Untied</span></td>
                <td class="left"><code>deep-16_d128</code></td>
                <td class="strong-num">0.823 ± 0.040</td>
                <td class="num">97.9 ± 0.2%</td>
                <td class="num">0.928 ± 0.021</td>
                <td class="num">0.899 ± 0.036</td>
                <td class="num">+0.029</td>
              </tr>
            </tbody>
          </table>
        </div>
        <ul class="findings" style="margin-bottom:0;">
          <li><strong>조기 수렴 혼동 배제 후에도 분리 유지:</strong> 수렴 완료 시점(16층)에서 루프 5종(<strong><code>0.950~0.994</code></strong>)과 비루프 4종(<code>0.922~0.945</code>, <code>hash2-16 0.945</code>)이 안 겹치며, 잔차(<code>1 - R²</code>) 기준 대형 루프(<code>0.006~0.013</code>)가 동파라미터 <code>deep-16</code>(<code>0.072</code>)보다 <strong>5.5~12배 정밀</strong>합니다.</li>
          <li><strong>9개 모델 전원 벽 &gt; 통로:</strong> 출력 손실도 안 받는 벽 1칸이 통로 1칸보다 미로 전체 길이를 더 잘 담고 있으며, 특히 <code>ouro-1x16_d128</code>은 16층 끝까지 자기 위치(<code>0.266</code>)를 버리고 전역 길이(<code>0.955</code>)를 저장하는 원 논문식 대비를 유지합니다(반면 <code>hash2-16</code>은 자기 위치 <code>0.923</code>을 가장 강하게 유지).</li>
        </ul>
      </div>
    </details>

    <!-- ================= APPENDIX B (COLLAPSIBLE) ================= -->
    <details id="appendix-b" class="appendix" style="margin-top: 14px;">
      <summary>부록 B. 2D 공간 앵커 레지스터 보충 검증 (static_wall + 3×3 앵커 R=9, 3-시드)</summary>
      <div class="appendix-body">
        <p>
          <code>static_wall</code> 조건에서 무위치 레지스터(<code>R=8</code>) 대신
          <strong><code>3×3 = 9</code>개 레지스터에 2D RoPE 좌표</strong>(<code>15×15</code>: <code>(2, 7, 12)</code>, <code>19×19</code>: <code>(2.67, 9.0, 15.33)</code>)를 부여해
          <em>"2D 좌표만 주면 희소 9개 앵커도 벽처럼 미로별 공간 메모리가 되는가?"</em>를 검증한 보충 실험입니다.
        </p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th class="left">모델</th>
                <th><code>SW R=0</code> (<code>d58</code> / <code>19×19</code>)</th>
                <th><code>무위치 R=8</code> (<code>d58</code> / <code>19×19</code>)</th>
                <th><code>2D 앵커 R=9</code> (<code>d58</code> / <code>19×19</code>)</th>
                <th><code>X-Swap L4</code> 변화율</th>
                <th><code>L16 Reg/Corr</code></th>
                <th><code>Rewind L12←L4</code></th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td class="left"><strong><code>ouro-1x16</code></strong></td>
                <td class="num">53.6 / 83.3</td>
                <td class="num">56.8 / 71.4</td>
                <td class="strong-num">61.1 ± 11.8 / 69.6 ± 27.7</td>
                <td class="num">0.021%</td>
                <td class="strong-num">2.37×</td>
                <td class="strong-num">-0.3 ± 1.6</td>
              </tr>
              <tr class="highlight-row">
                <td class="left"><strong><code>ouro-2x8</code></strong></td>
                <td class="num">75.7 / 67.2</td>
                <td class="num">83.6 / 68.2</td>
                <td class="strong-num">81.2 ± 13.7 / 83.5 ± 5.2</td>
                <td class="num">0.008%</td>
                <td class="strong-num">1.74×</td>
                <td class="strong-num">-0.5 ± 0.2</td>
              </tr>
              <tr class="highlight-row">
                <td class="left"><strong><code>ouro-4x4</code></strong></td>
                <td class="num">61.0 / 73.6</td>
                <td class="num">76.5 / 79.7</td>
                <td class="strong-num">77.1 ± 2.8 / 77.8 ± 2.2</td>
                <td class="num">0.018%</td>
                <td class="strong-num">1.76×</td>
                <td class="strong-num">-0.4 ± 0.3</td>
              </tr>
              <tr class="group-sep">
                <td class="left"><strong><code>hash2-16</code></strong></td>
                <td class="num">65.5 / 12.3</td>
                <td class="num">50.5 / 20.5</td>
                <td class="num">57.1 ± 7.9 / 27.2 ± 15.9</td>
                <td class="num">0.079%</td>
                <td class="num">0.94×</td>
                <td class="strong-num">-16.7 ± 19.6</td>
              </tr>
              <tr>
                <td class="left"><strong><code>deep-16</code></strong></td>
                <td class="num">48.4 / 71.4</td>
                <td class="num">47.0 / 78.9</td>
                <td class="strong-num">66.2 ± 19.3 / 79.2 ± 4.5</td>
                <td class="num">0.013%</td>
                <td class="num">0.43×</td>
                <td class="strong-num">-17.1 ± 20.4</td>
              </tr>
            </tbody>
          </table>
        </div>
        <ul class="findings" style="margin-bottom:0;">
          <li><strong>성능 반등:</strong> 2D RoPE를 입히자 <code>ouro-2x8</code>의 <code>19×19</code>(<code>68.2 → 83.5%</code>, <code>Max/Med 3.04</code>)와 <code>deep-16</code>의 <code>ood_d58</code>(<code>47.0 → 66.2%</code>)이 크게 반등했고, <code>ouro-4x4</code>는 <code>77.1 ± 2.8%</code>로 분산이 <code>10배</code> 줄었습니다.</li>
          <li><strong>조밀한 인접성의 필요성:</strong> 그러나 다른 미로 앵커로 바꿔치기(<code>X-Swap</code>)해도 셀 변화율이 <strong><code>0.008~0.021%</code></strong>(미로 간 유사도 <code>0.94~0.97</code>)에 불과해, 희소 앵커 9개는 여전히 미로별 저장고가 아닌 <strong>공간 랜드마크 싱크</strong>에 머뭅니다. 진짜 공간 작업 메모리(<code>global</code>)가 되려면 2D 좌표뿐 아니라 통로 바로 옆(<code>d=1</code>)에 촘촘히 붙은 벽 수준의 조밀한 배치가 필요합니다.</li>
          <li><strong>루프 vs 비순환 구조 차이 유지:</strong> <code>L16 Reg/Corr</code> 노름비(루프 <code>1.74~2.37×</code> vs <code>hash2-16 0.94×</code> · <code>deep-16 0.43×</code>)와 <code>Rewind L12←L4</code>(루프 <code>-0.3~-0.5%p</code> 고정점 vs <code>hash2-16 -16.7%p</code> · <code>deep-16 -17.1%p</code> 붕괴) 차이는 2D 앵커에서도 그대로 유지됩니다.</li>
        </ul>
      </div>
    </details>

    <!-- ================= EVIDENCE FILES ================= -->
    <section id="files">
      <h2>근거 파일</h2>
      <ul class="files-list">
        <li><code>outputs/analysis/md_all_3seed_summary.json</code><br />전 섹션 3-시드 통합 확정 수치 (<code>scripts/eval_md_all_3seed.py</code>)</li>
        <li><code>outputs/analysis/static_wall_reg8_3seed_summary.json</code><br /><code>static_wall + R=8</code> 3-시드 벤치마크 및 차단 낙폭</li>
        <li><code>outputs/analysis/reg8_mech_viz/fig0_sec2_8model_3seed_bw.png</code><br />섹션 2 루프 5종 vs 비루프 3종 3-시드 흑백 3패널 요약 그래프</li>
        <li><code>outputs/analysis/reg8_mech_viz/fig_reg8_timewarp_and_cleanup.png</code><br />Time-Warp 개입 및 통로 노름/어텐션 요약 그래프</li>
        <li><code>outputs/analysis/reg8_mech_viz/fig2_reg8_corridor_norm_maps.png</code><br /><code>ood_d50 #1</code> 2D 통로 L2 노름 맵 (<code>R=0</code> vs <code>R=8</code>)</li>
        <li><code>outputs/analysis/wall_probe_v2_8models_summary.json</code><br />반대 질문 2개 + 차원 공정화 + <code>19×19</code> 전이 상세</li>
        <li><code>outputs/analysis/static_wall_grid9_3seed_summary.json</code><br />부록 B 2D 공간 앵커 레지스터(<code>R=9</code>) 3-시드 검증 결과</li>
        <li><code>outputs/analysis/dual_state_2d_3seed_summary.json</code><br />Part III 섹션 6 이중 상태 분리 · 인과 개입 · 실패 분류 · 깊이 외삽 3-시드 결과 (<code>scripts/eval_2d_dual_state_proofs.py</code>)</li>
        <li><code>outputs/analysis/wall_t0_3seed_comparison.json</code><br /><code>wall_target = 0</code> vs <code>-100</code> Core-4 3-시드 상세 비교 (<code>scripts/eval_wall_t0_vs_baseline.py</code>)</li>
        <li><code>outputs/analysis/wall_t0_html_3seed_summary.json</code><br />Part III 섹션 7 전 토큰 감독(<code>wall_target = 0</code>) 8모델 + <code>1M</code> 3-시드 통합 확정 수치 (<code>scripts/eval_html_wall_t0_3seed.py</code>)</li>
        <li><code>outputs/analysis/reg8_mech_viz/fig4_wall_t0_dual_state_bw.png</code><br />섹션 7 전 토큰 감독 8모델 흑백 3패널 요약 그래프 (<code>scripts/viz_part3_wall_t0_bw.py</code>)</li>
        <li><code>outputs/analysis/basis2_2d_full_3seed_summary.json</code><br /><code>basis2-16</code> 2D 7개 조건 × 3-시드 전수 평가 결과 (<code>scripts/eval_2d_basis2_full_suite.py</code>)</li>
        <li><code>outputs/analysis/hash2_2d_full_3seed_summary.json</code><br /><code>hash2-16</code> 2D 8개 조건 × 3-시드 전수 평가 결과 (<code>scripts/eval_2d_hash2_full_suite.py</code>)</li>
      </ul>
    </section>

    <footer>
      <span>LoopInMaze · 2D Maze Register Token Study (3-Seed Confirmed)</span>
      <span>Monochrome Single-File Edition · Print / PDF Ready</span>
    </footer>
  </main>

  <script>
    function toggleMono(btn) {{
      const img = btn.closest('figure').querySelector('img');
      const isMono = img.classList.toggle('mono');
      btn.textContent = isMono ? '원본 컬러 보기' : '흑백으로 보기';
    }}
  </script>
</body>
</html>
"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Built reorganized standalone HTML -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
