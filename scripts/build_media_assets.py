#!/usr/bin/env python3
"""Reproducible brand/media asset builder for ATAQUE JOHN CONNOR.

Generates the SVG diagrams used by the README and the derivative media assets
(video poster, animated preview, PDF cover, audio waveform) from the *real*
source files. No synthetic metrics are drawn: every waveform is computed from
the audio samples and the diagrams describe the documented architecture only.

Usage:
    python scripts/build_media_assets.py \
        --report assets/media/ataque-john-connor-report.pdf \
        --video assets/media/john-connor-briefing.mp4 \
        --audio assets/media/hackear-la-ia-susurros-matematicos.m4a

Requires the offline media toolchain described in tools/media/README.md
(Pillow, NumPy, imageio-ffmpeg) and the system `pdftoppm` binary.
"""

from __future__ import annotations

import argparse
import html
import shutil
import subprocess
import tempfile
from itertools import pairwise
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "assets" / "brand"
MEDIA = ROOT / "assets" / "media"

INK = "#E6EDF3"
MUTED = "#8B9BAD"
CYAN = "#22D3EE"
GREEN = "#34D399"
VIOLET = "#A78BFA"
AMBER = "#F59E0B"
ROSE = "#F43F5E"
SURFACE = "#11161C"
ELEVATED = "#161D25"
BORDER = "#22303C"

SANS = "Inter, 'Segoe UI', system-ui, -apple-system, sans-serif"
MONO = "'JetBrains Mono', ui-monospace, 'SFMono-Regular', Menlo, monospace"

FONT_SANS = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def svg_document(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img">'
        f"{body}</svg>\n"
    )


def hero() -> str:
    w, h = 1600, 640
    nodes = [
        (1190, 190),
        (1290, 250),
        (1380, 170),
        (1460, 260),
        (1240, 360),
        (1350, 400),
        (1440, 340),
        (1150, 300),
        (1500, 210),
        (1310, 500),
    ]
    node_markup = "".join(
        f'<circle cx="{x}" cy="{y}" r="4.5" fill="{CYAN}" opacity="0.9"/>'
        f'<circle cx="{x}" cy="{y}" r="14" fill="none" stroke="{CYAN}" stroke-opacity="0.18"/>'
        for x, y in nodes
    )
    body = f"""
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#070A0E"/>
    <stop offset="0.55" stop-color="#0A1017"/>
    <stop offset="1" stop-color="#0C141B"/>
  </linearGradient>
  <linearGradient id="accent" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="{CYAN}"/>
    <stop offset="1" stop-color="{GREEN}"/>
  </linearGradient>
  <radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">
    <stop offset="0" stop-color="{CYAN}" stop-opacity="0.22"/>
    <stop offset="1" stop-color="{CYAN}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="glow2" cx="0.5" cy="0.5" r="0.5">
    <stop offset="0" stop-color="{GREEN}" stop-opacity="0.16"/>
    <stop offset="1" stop-color="{GREEN}" stop-opacity="0"/>
  </radialGradient>
  <pattern id="grid" width="40" height="40" patternUnits="userSpaceOnUse">
    <path d="M 40 0 L 0 0 0 40" fill="none" stroke="#1B2A36" stroke-width="1" opacity="0.42"/>
  </pattern>
  <filter id="soft" x="-40%" y="-40%" width="180%" height="180%">
    <feGaussianBlur stdDeviation="22"/>
  </filter>
</defs>
<rect width="{w}" height="{h}" fill="url(#bg)"/>
<rect width="{w}" height="{h}" fill="url(#grid)"/>
<circle cx="1290" cy="300" r="330" fill="url(#glow)"/>
<circle cx="250" cy="540" r="280" fill="url(#glow2)"/>
<circle cx="1290" cy="320" r="230" fill="none" stroke="{CYAN}" stroke-opacity="0.12"/>
<circle cx="1290" cy="320" r="300" fill="none" stroke="{CYAN}" stroke-opacity="0.08"/>
<ellipse cx="1290" cy="320" rx="320" ry="150" fill="none" stroke="{GREEN}" stroke-opacity="0.14" stroke-dasharray="3 9"/>
<path d="M1030 420 C1120 300 1200 460 1300 300 S1460 120 1560 250" fill="none" stroke="{CYAN}" stroke-opacity="0.38" stroke-width="1.4"/>
<path d="M1010 300 C1120 420 1230 190 1340 330 S1480 430 1570 300" fill="none" stroke="{GREEN}" stroke-opacity="0.30" stroke-width="1.2" stroke-dasharray="2 8"/>
{node_markup}
<circle cx="1290" cy="320" r="8" fill="{CYAN}" filter="url(#soft)" opacity="0.7"/>
<text x="1024" y="212" font-family="{MONO}" font-size="12" fill="{MUTED}" letter-spacing="2">h ∈ R⁶⁴ · 2 LAYERS</text>
<text x="1382" y="470" font-family="{MONO}" font-size="12" fill="{MUTED}" letter-spacing="2">REPRESENTATION SPACE</text>
<text x="1032" y="500" font-family="{MONO}" font-size="12" fill="{MUTED}" letter-spacing="2">LAYER 2 · HIDDEN STATE</text>

<g transform="translate(96,104)">
  <rect x="0" y="0" width="250" height="30" rx="15" fill="none" stroke="{BORDER}"/>
  <circle cx="18" cy="15" r="4" fill="{GREEN}"/>
  <text x="34" y="20" font-family="{MONO}" font-size="11" fill="{MUTED}" letter-spacing="2.4">JCLP · NEURAL STATE INTEGRITY</text>
</g>
<text x="96" y="222" font-family="{SANS}" font-size="104" font-weight="800" fill="{INK}" letter-spacing="-3">ATAQUE</text>
<text x="96" y="322" font-family="{SANS}" font-size="104" font-weight="800" fill="url(#accent)" letter-spacing="-3">JOHN CONNOR</text>
<text x="100" y="372" font-family="{MONO}" font-size="20" fill="{CYAN}" letter-spacing="10">BEYOND THE PROMPT</text>
<text x="100" y="424" font-family="{SANS}" font-size="23" fill="{INK}" opacity="0.92">Comunicación latente entre modelos de IA</text>
<text x="100" y="456" font-family="{SANS}" font-size="23" fill="{MUTED}">Investigación reproducible · Defensa verificable</text>

<g font-family="{MONO}" font-size="12" letter-spacing="1.6">
  <rect x="100" y="498" width="132" height="34" rx="8" fill="{ELEVATED}" stroke="{BORDER}"/>
  <text x="118" y="520" fill="{GREEN}">100% LOCAL</text>
  <rect x="244" y="498" width="132" height="34" rx="8" fill="{ELEVATED}" stroke="{BORDER}"/>
  <text x="262" y="520" fill="{GREEN}">OFFLINE-FIRST</text>
  <rect x="388" y="498" width="120" height="34" rx="8" fill="{ELEVATED}" stroke="{BORDER}"/>
  <text x="406" y="520" fill="{GREEN}">CPU-ONLY</text>
  <rect x="520" y="498" width="196" height="34" rx="8" fill="{ELEVATED}" stroke="{BORDER}"/>
  <text x="538" y="520" fill="{CYAN}">v0.1.0 · MILESTONE 0</text>
</g>
<line x1="96" y1="574" x2="1504" y2="574" stroke="{BORDER}" stroke-opacity="0.8"/>
<text x="96" y="604" font-family="{SANS}" font-size="15" fill="{MUTED}">Gustavo Lobato Clara · MuRDoK</text>
<text x="1504" y="604" text-anchor="end" font-family="{MONO}" font-size="12" fill="{MUTED}" letter-spacing="1.4">PROFESSIONAL SCIENTIFIC RESEARCH · 2026</text>
"""
    return svg_document(w, h, body)


def concept_map() -> str:
    w, h = 1600, 940
    research = [
        ("Instrumentación", "hooks reversibles · embeddings · hidden states"),
        ("Análisis nativo", "PCA · CKA · SVCCA · CCA · Procrustes"),
        ("Adaptadores", "identidad · afín · ortogonal · MLP"),
        ("Decoder semántico", "top-1/top-5 · MRR · ECE · baselines"),
        ("Benchmark", "manifiestos · semillas · IC bootstrap"),
    ]
    defense = [
        ("Provenance", "firma Ed25519 · fingerprint de modelo"),
        ("Tensor Integrity", "dtype · shape · NaN/Inf · tamaño"),
        ("Anomaly Detection", "distancia · residuo · deriva espectral"),
        ("Trust Manager", "pares permitidos · revocación"),
        ("Policy Engine", "deny-by-default · scope externo"),
        ("Forensics", "cadena de hashes · evidencia exportable"),
    ]
    policy_gate_index = 4
    flow = [
        "Cuarentena",
        "Esquema",
        "Firma",
        "Contexto",
        "Anomalía",
        "Policy gate",
        "Sandbox",
    ]

    research_markup = ""
    for index, (title, detail) in enumerate(research):
        y = 210 + index * 116
        research_markup += f"""
<g>
  <rect x="70" y="{y}" width="420" height="88" rx="12" fill="{SURFACE}" stroke="{BORDER}"/>
  <rect x="70" y="{y}" width="4" height="88" rx="2" fill="{CYAN}"/>
  <text x="96" y="{y + 34}" font-family="{SANS}" font-size="19" font-weight="600" fill="{INK}">{esc(title)}</text>
  <text x="96" y="{y + 62}" font-family="{MONO}" font-size="11.5" fill="{MUTED}">{esc(detail)}</text>
</g>"""
        if index < len(research) - 1:
            research_markup += (
                f'<path d="M280 {y + 88} L280 {y + 116}" stroke="{CYAN}" stroke-opacity="0.5" '
                f'stroke-width="1.2" marker-end="url(#arrowC)"/>'
            )

    defense_markup = ""
    for index, (title, detail) in enumerate(defense):
        y = 210 + index * 106
        defense_markup += f"""
<g>
  <rect x="1110" y="{y}" width="420" height="80" rx="12" fill="{SURFACE}" stroke="{BORDER}"/>
  <rect x="1110" y="{y}" width="4" height="80" rx="2" fill="{GREEN}"/>
  <text x="1136" y="{y + 32}" font-family="{SANS}" font-size="19" font-weight="600" fill="{INK}">{esc(title)}</text>
  <text x="1136" y="{y + 58}" font-family="{MONO}" font-size="11.5" fill="{MUTED}">{esc(detail)}</text>
</g>"""

    flow_markup = ""
    for index, label in enumerate(flow):
        y = 250 + index * 72
        fill = GREEN if label == "Policy gate" else ELEVATED
        stroke = GREEN if label == "Policy gate" else BORDER
        text_fill = "#04120C" if label == "Policy gate" else INK
        flow_markup += f"""
<g>
  <rect x="590" y="{y}" width="420" height="48" rx="9" fill="{fill}" stroke="{stroke}"/>
  <text x="616" y="{y + 30}" font-family="{MONO}" font-size="12.5" letter-spacing="1" fill="{text_fill}">{esc(label.upper())}</text>
  <text x="986" y="{y + 30}" text-anchor="end" font-family="{MONO}" font-size="11" fill="{text_fill}" opacity="0.6">{index + 1:02d}</text>
</g>"""
        if index < len(flow) - 1:
            flow_markup += (
                f'<path d="M800 {y + 48} L800 {y + 72}" stroke="{GREEN if index >= policy_gate_index else CYAN}" '
                f'stroke-opacity="0.55" stroke-width="1.2" marker-end="url(#arrowG)"/>'
            )

    body = f"""
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#080C10"/><stop offset="1" stop-color="#0B1218"/>
  </linearGradient>
  <pattern id="grid" width="36" height="36" patternUnits="userSpaceOnUse">
    <path d="M 36 0 L 0 0 0 36" fill="none" stroke="#16222C" stroke-width="1" opacity="0.5"/>
  </pattern>
  <marker id="arrowC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{CYAN}" opacity="0.7"/>
  </marker>
  <marker id="arrowG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{GREEN}" opacity="0.7"/>
  </marker>
</defs>
<rect width="{w}" height="{h}" fill="url(#bg)"/>
<rect width="{w}" height="{h}" fill="url(#grid)"/>
<text x="70" y="76" font-family="{SANS}" font-size="30" font-weight="700" fill="{INK}">Mapa conceptual del sistema</text>
<text x="70" y="108" font-family="{MONO}" font-size="12.5" fill="{MUTED}" letter-spacing="2">DOS SUBSISTEMAS · UN PROTOCOLO · UNA FRONTERA DE AUTORIDAD</text>

<rect x="46" y="150" width="468" height="700" rx="18" fill="#0C1218" stroke="{CYAN}" stroke-opacity="0.28"/>
<text x="70" y="186" font-family="{MONO}" font-size="12" fill="{CYAN}" letter-spacing="2.6">A · JOHN CONNOR RESEARCH LAB</text>
{research_markup}

<rect x="1086" y="150" width="468" height="700" rx="18" fill="#0C1218" stroke="{GREEN}" stroke-opacity="0.30"/>
<text x="1110" y="150" font-family="{MONO}" font-size="12" fill="{GREEN}" letter-spacing="2.6" transform="translate(0,18)">B · JOHN CONNOR DEFENSE ENGINE</text>
{defense_markup}

<rect x="560" y="150" width="480" height="700" rx="18" fill="#0A0F14" stroke="{VIOLET}" stroke-opacity="0.35" stroke-dasharray="7 7"/>
<text x="590" y="186" font-family="{MONO}" font-size="12" fill="{VIOLET}" letter-spacing="2.6">JCLP · SOBRE EXPERIMENTAL</text>
<text x="590" y="214" font-family="{MONO}" font-size="11" fill="{MUTED}">version · ids · fingerprint · schema</text>
<text x="590" y="232" font-family="{MONO}" font-size="11" fill="{MUTED}">nonce · digest · firma · scope · expiry</text>
{flow_markup}

<path d="M514 500 L552 500" stroke="{CYAN}" stroke-opacity="0.5" marker-end="url(#arrowC)"/>
<path d="M1082 500 L1052 500" stroke="{GREEN}" stroke-opacity="0.5" marker-end="url(#arrowG)"/>
<text x="800" y="882" text-anchor="middle" font-family="{MONO}" font-size="11" fill="{MUTED}" letter-spacing="1.6">LA INTERPRETACIÓN SEMÁNTICA NO CONCEDE PERMISOS · LA AUTORIDAD PROCEDE DE UN POLICY ENGINE EXTERNO</text>
<text x="70" y="912" font-family="{SANS}" font-size="14" fill="{MUTED}">La representación no es una credencial. La identidad no es autoridad. La similitud no es equivalencia.</text>
"""
    return svg_document(w, h, body)


def defense_flow() -> str:
    w, h = 1600, 400
    stages = [
        ("RECIBIR", "sobre en cuarentena"),
        ("VALIDAR", "esquema · tamaño · dtype"),
        ("VERIFICAR", "Ed25519 · SHA-256 · nonce"),
        ("COMPATIBILIDAD", "modelo · capa · tokenizer"),
        ("ANOMALÍA", "distancia calibrada"),
        ("POLICY GATE", "deny-by-default"),
        ("SANDBOX", "receptor sin autoridad"),
    ]
    body = f"""
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#080C10"/><stop offset="1" stop-color="#0B1218"/>
  </linearGradient>
  <marker id="a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M 0 0 L 10 5 L 0 10 z" fill="{CYAN}" opacity="0.65"/>
  </marker>
</defs>
<rect width="{w}" height="{h}" fill="url(#bg)"/>
<text x="64" y="62" font-family="{SANS}" font-size="26" font-weight="700" fill="{INK}">Ciclo de aceptación de una representación</text>
<text x="64" y="92" font-family="{MONO}" font-size="11.5" fill="{MUTED}" letter-spacing="1.8">JCLP · NINGÚN MENSAJE LLEGA AL MODELO RECEPTOR SIN SUPERAR TODAS LAS PUERTAS</text>
"""
    box_w = 196
    gap = 18
    start_x = 64
    for index, (title, detail) in enumerate(stages):
        x = start_x + index * (box_w + gap)
        accent = GREEN if title == "POLICY GATE" else CYAN
        body += f"""
<g>
  <rect x="{x}" y="150" width="{box_w}" height="128" rx="12" fill="{SURFACE}" stroke="{BORDER}"/>
  <rect x="{x}" y="150" width="{box_w}" height="3" rx="1.5" fill="{accent}"/>
  <text x="{x + 18}" y="186" font-family="{MONO}" font-size="11" letter-spacing="1.4" fill="{accent}">{index + 1:02d}</text>
  <text x="{x + 18}" y="214" font-family="{SANS}" font-size="15.5" font-weight="650" fill="{INK}">{esc(title)}</text>
  <text x="{x + 18}" y="242" font-family="{MONO}" font-size="10.5" fill="{MUTED}">{esc(detail)}</text>
</g>"""
        if index < len(stages) - 1:
            body += (
                f'<path d="M{x + box_w + 2} 214 L{x + box_w + gap - 4} 214" stroke="{CYAN}" '
                f'stroke-opacity="0.45" stroke-width="1.2" marker-end="url(#a)"/>'
            )
    body += f"""
<path d="M64 320 L1536 320" stroke="{ROSE}" stroke-opacity="0.28" stroke-dasharray="5 7"/>
<text x="64" y="352" font-family="{MONO}" font-size="11" fill="{ROSE}">RECHAZO SEGURO</text>
<text x="212" y="352" font-family="{MONO}" font-size="11" fill="{MUTED}">firma inválida · replay · versión desconocida · shape overflow · contexto incorrecto · adaptador no aprobado → evento inmutable + evidencia</text>
<text x="64" y="382" font-family="{MONO}" font-size="11" fill="{GREEN}">EL MODELO PUEDE RECOMENDAR UNA ACCIÓN; NO PUEDE CONCEDERSE PERMISO A SÍ MISMO.</text>
"""
    return svg_document(w, h, body)


def epistemic_ladder() -> str:
    w, h = 1600, 380
    steps = [
        ("HYPOTHESIS", "pregunta falsable", VIOLET),
        ("PROPOSED", "método definido", CYAN),
        ("EXPERIMENTAL", "implementado, no validado", AMBER),
        ("DEMONSTRATED", "reproducido y documentado", GREEN),
        ("REPLICATED", "reproducción independiente", "#7EE787"),
    ]
    body = f"""
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="0">
<stop offset="0" stop-color="#080C10"/><stop offset="1" stop-color="#0B1218"/></linearGradient></defs>
<rect width="{w}" height="{h}" fill="url(#bg)"/>
<text x="64" y="58" font-family="{SANS}" font-size="24" font-weight="700" fill="{INK}">Escalera de evidencia</text>
<text x="64" y="86" font-family="{MONO}" font-size="11.5" fill="{MUTED}" letter-spacing="1.8">NINGÚN RESULTADO SE PRESENTA COMO DESCUBRIMIENTO ANTES DE SU REPRODUCCIÓN</text>
"""
    box_w = 274
    gap = 22
    for index, (title, detail, color) in enumerate(steps):
        x = 64 + index * (box_w + gap)
        y = 170 - index * 12
        body += f"""
<g>
  <rect x="{x}" y="{y}" width="{box_w}" height="104" rx="10" fill="{ELEVATED}" stroke="{color}" stroke-opacity="0.45"/>
  <text x="{x + 20}" y="{y + 34}" font-family="{MONO}" font-size="12" letter-spacing="1.6" fill="{color}">{title}</text>
  <text x="{x + 20}" y="{y + 64}" font-family="{SANS}" font-size="13.5" fill="{INK}" opacity="0.9">{esc(detail)}</text>
  <text x="{x + box_w - 18}" y="{y + 90}" text-anchor="end" font-family="{MONO}" font-size="26" fill="{color}" opacity="0.18">{index + 1}</text>
</g>"""
        if index < len(steps) - 1:
            body += f'<path d="M{x + box_w + 3} {y + 52} L{x + box_w + gap - 3} {y + 52}" stroke="{color}" stroke-opacity="0.4"/>'
    body += f"""
<path d="M1180 292 C1240 330 1300 336 1370 322" fill="none" stroke="{ROSE}" stroke-opacity="0.55" stroke-dasharray="4 5"/>
<rect x="1130" y="290" width="404" height="42" rx="8" fill="#1A0E13" stroke="{ROSE}" stroke-opacity="0.4"/>
<text x="1150" y="317" font-family="{MONO}" font-size="11.5" fill="{ROSE}">REFUTED · la evidencia contradice la hipótesis</text>
<text x="64" y="330" font-family="{SANS}" font-size="13.5" fill="{MUTED}">Los resultados negativos se conservan y se publican: son datos, no fracasos.</text>
"""
    return svg_document(w, h, body)


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(command)}\n{completed.stderr[-2000:]}")


def build_waveform(audio: Path, output: Path) -> None:
    ffmpeg = _ffmpeg()
    probe = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(audio)],
        capture_output=True,
        text=True,
        check=False,
    ).stderr
    duration = "00:24:02"
    for line in probe.splitlines():
        if "Duration:" in line:
            duration = line.split("Duration:")[1].split(",")[0].strip()
            break

    sample_rate = 4000
    raw = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(audio),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    buckets = 380
    edges = np.linspace(0, samples.size, buckets + 1, dtype=np.int64)
    peaks = np.array(
        [float(np.max(np.abs(samples[a:b]))) if b > a else 0.0 for a, b in pairwise(edges)],
        dtype=np.float32,
    )
    scale = float(np.percentile(peaks, 98)) or 1.0
    peaks = np.clip(peaks / scale, 0.015, 1.0)

    w, h = 1600, 300
    center = 178
    step = 1560 / buckets
    bars = []
    for index, value in enumerate(peaks):
        x = 20 + index * step
        bar_h = value * 78
        color = CYAN if index % 3 else GREEN
        opacity = 0.35 + value * 0.55
        bars.append(
            f'<rect x="{x:.1f}" y="{center - bar_h:.1f}" width="{max(step - 1.2, 1):.1f}" '
            f'height="{bar_h * 2:.1f}" rx="{min(step / 2, 1.4):.1f}" fill="{color}" opacity="{opacity:.2f}"/>'
        )
    body = f"""
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#080C10"/><stop offset="1" stop-color="#0B1218"/>
  </linearGradient>
  <linearGradient id="fade" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="{CYAN}" stop-opacity="0.05"/>
    <stop offset="0.12" stop-color="{CYAN}" stop-opacity="0.55"/>
    <stop offset="0.5" stop-color="{GREEN}" stop-opacity="0.75"/>
    <stop offset="0.88" stop-color="{CYAN}" stop-opacity="0.55"/>
    <stop offset="1" stop-color="{CYAN}" stop-opacity="0.05"/>
  </linearGradient>
</defs>
<rect width="{w}" height="{h}" fill="url(#bg)"/>
<text x="20" y="56" font-family="{SANS}" font-size="22" font-weight="700" fill="{INK}">Hackear la IA con susurros matemáticos</text>
<text x="20" y="82" font-family="{MONO}" font-size="11.5" fill="{MUTED}" letter-spacing="1.6">AUDIO · {duration} · 44.1 kHz · MONO · AAC — FORMA DE ONDA CALCULADA DE LAS MUESTRAS REALES</text>
<line x1="20" y1="{center}" x2="1580" y2="{center}" stroke="{BORDER}"/>
{"".join(bars)}
<text x="20" y="286" font-family="{MONO}" font-size="11" fill="{MUTED}">00:00</text>
<text x="800" y="286" text-anchor="middle" font-family="{MONO}" font-size="11" fill="{GREEN}">ESCALA DE AMPLITUD NORMALIZADA · p98 = 1.0</text>
<text x="1580" y="286" text-anchor="end" font-family="{MONO}" font-size="11" fill="{MUTED}">{duration}</text>
<text x="20" y="60" font-family="{MONO}" font-size="10" fill="{MUTED}" opacity="0.0">peak</text>
"""
    output.write_text(svg_document(w, h, body), encoding="utf-8")


def rounded_png(source: Path, output: Path, width: int, radius: int = 18) -> None:
    image = Image.open(source).convert("RGB")
    if image.width != width:
        height = round(image.height * width / image.width)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, image.width, image.height), radius=radius, fill=255
    )
    result = Image.new("RGBA", image.size, (0, 0, 0, 0))
    result.paste(image, (0, 0), mask)
    result.save(output, "PNG", optimize=True)


def _dark_canvas(width: int, height: int) -> Image.Image:
    base = Image.new("RGB", (width, height), "#080C10")
    draw = ImageDraw.Draw(base)
    for y in range(height):
        ratio = y / max(height - 1, 1)
        red = int(8 + 4 * ratio)
        green = int(12 + 8 * ratio)
        blue = int(16 + 12 * ratio)
        draw.line([(0, y), (width, y)], fill=(red, green, blue))
    return base


def _rounded(image: Image.Image, radius: int) -> Image.Image:
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, image.width, image.height), radius=radius, fill=255
    )
    result = Image.new("RGBA", image.size, (0, 0, 0, 0))
    result.paste(image.convert("RGB"), (0, 0), mask)
    return result


def make_video_card(poster: Path, output: Path, duration: str) -> None:
    poster_image = Image.open(poster).convert("RGB")
    inner_width = 1180
    inner_height = round(poster_image.height * inner_width / poster_image.width)
    poster_image = poster_image.resize((inner_width, inner_height), Image.Resampling.LANCZOS)
    poster_image = _rounded(poster_image, 16)

    canvas = _dark_canvas(inner_width + 60, inner_height + 60)
    canvas.paste(poster_image, (30, 30), poster_image)

    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    center = (canvas.width // 2, canvas.height // 2)
    radius = 56
    odraw.ellipse(
        (center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
        fill=(4, 12, 16, 178),
        outline=(34, 211, 238, 220),
        width=3,
    )
    odraw.polygon(
        [
            (center[0] - 14, center[1] - 22),
            (center[0] + 26, center[1]),
            (center[0] - 14, center[1] + 22),
        ],
        fill=(34, 211, 238, 255),
    )
    badge_font = ImageFont.truetype(FONT_MONO, 22)
    badge_text = duration
    text_box = odraw.textbbox((0, 0), badge_text, font=badge_font)
    badge_w = text_box[2] - text_box[0] + 28
    badge_h = text_box[3] - text_box[1] + 20
    badge_x = canvas.width - badge_w - 48
    badge_y = canvas.height - badge_h - 44
    odraw.rounded_rectangle(
        (badge_x, badge_y, badge_x + badge_w, badge_y + badge_h),
        radius=10,
        fill=(4, 12, 16, 205),
        outline=(34, 211, 238, 120),
        width=1,
    )
    odraw.text((badge_x + 14, badge_y + 8), badge_text, font=badge_font, fill=(230, 237, 243, 255))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
    canvas.save(output, "PNG", optimize=True)


def make_report_card(cover: Path, output: Path, pages: int) -> None:
    cover_image = Image.open(cover).convert("RGB")
    width = 700
    height = round(cover_image.height * width / cover_image.width)
    cover_image = cover_image.resize((width, height), Image.Resampling.LANCZOS)
    cover_image = _rounded(cover_image, 12)

    canvas = _dark_canvas(width + 80, height + 130)
    canvas.paste(cover_image, (40, 40), cover_image)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (40, 40, 40 + width, 40 + height), radius=12, outline=(34, 211, 238, 90), width=2
    )
    label_font = ImageFont.truetype(FONT_MONO, 20)
    draw.text(
        (40, height + 70),
        f"INFORME TÉCNICO  ·  {pages} PÁGINAS  ·  ES",
        font=label_font,
        fill=(139, 155, 173),
    )
    badge_font = ImageFont.truetype(FONT_MONO, 18)
    draw.text(
        (width + 14, height + 72),
        "PDF",
        font=badge_font,
        fill=(52, 211, 153),
        anchor="ra",
    )
    canvas.save(output, "PNG", optimize=True)


def make_storyboard(frames: list[Path], output: Path) -> None:
    card_width = 520
    gap = 24
    margin = 30
    caption_height = 54
    images = []
    for path in frames:
        image = Image.open(path).convert("RGB")
        height = round(image.height * card_width / image.width)
        images.append(image.resize((card_width, height), Image.Resampling.LANCZOS))
    card_height = images[0].height
    total_width = margin * 2 + card_width * len(images) + gap * (len(images) - 1)
    total_height = margin * 2 + card_height + caption_height
    canvas = _dark_canvas(total_width, total_height)
    draw = ImageDraw.Draw(canvas)
    label_font = ImageFont.truetype(FONT_MONO, 18)
    for index, image in enumerate(images):
        x = margin + index * (card_width + gap)
        rounded = _rounded(image, 12)
        canvas.paste(rounded, (x, margin), rounded)
        draw.rounded_rectangle(
            (x, margin, x + card_width, margin + card_height),
            radius=12,
            outline=(34, 211, 238, 70),
            width=1,
        )
        draw.text(
            (x + 4, margin + card_height + 18),
            f"{index + 1:02d}",
            font=label_font,
            fill=(34, 211, 238),
        )
    canvas.save(output, "PNG", optimize=True)


def build_video(video: Path, poster_time: str, storyboard_times: list[str], duration: str) -> None:
    ffmpeg = _ffmpeg()
    with tempfile.TemporaryDirectory() as tmp:
        poster_raw = Path(tmp) / "poster.png"
        _run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                poster_time,
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(poster_raw),
                "-y",
            ]
        )
        card_poster = MEDIA / "video-card.png"
        make_video_card(poster_raw, card_poster, duration)

        frames: list[Path] = []
        for index, timestamp in enumerate(storyboard_times):
            frame_path = Path(tmp) / f"frame_{index}.png"
            _run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    timestamp,
                    "-i",
                    str(video),
                    "-frames:v",
                    "1",
                    str(frame_path),
                    "-y",
                ]
            )
            frames.append(frame_path)
        make_storyboard(frames, MEDIA / "video-storyboard.png")


def build_report_cover(report: Path, pages: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "cover"
        _run(
            [
                "pdftoppm",
                "-f",
                "1",
                "-l",
                "1",
                "-r",
                "140",
                "-png",
                "-singlefile",
                str(report),
                str(prefix),
            ]
        )
        rounded_png(Path(f"{prefix}.png"), MEDIA / "report-cover.png", width=760, radius=14)
        make_report_card(MEDIA / "report-cover.png", MEDIA / "report-card.png", pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--skip-media", action="store_true", help="only rebuild SVG diagrams")
    args = parser.parse_args()

    if shutil.which("pdftoppm") is None:
        raise SystemExit("pdftoppm is required (poppler-utils)")

    BRAND.mkdir(parents=True, exist_ok=True)
    MEDIA.mkdir(parents=True, exist_ok=True)

    (BRAND / "hero.svg").write_text(hero(), encoding="utf-8")
    (BRAND / "concept-map.svg").write_text(concept_map(), encoding="utf-8")
    (BRAND / "defense-flow.svg").write_text(defense_flow(), encoding="utf-8")
    (BRAND / "epistemic-ladder.svg").write_text(epistemic_ladder(), encoding="utf-8")

    if args.skip_media:
        print("SVG diagrams rebuilt")
        return 0

    build_waveform(args.audio, BRAND / "audio-waveform.svg")
    build_video(args.video, poster_time="3", storyboard_times=["3", "20", "300"], duration="05:12")
    build_report_cover(args.report, pages=14)
    print("brand and media assets rebuilt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
