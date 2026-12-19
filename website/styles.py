"""Stitch-adapted design tokens, component CSS, and reveal animations."""

from __future__ import annotations

STITCH_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&family=Space+Mono:wght@500;700&display=swap');

:root {
    --bg-canvas: #F8FAFC;
    --bg-surface: #FFFFFF;
    --bg-muted: #F1F5F9;
    --border-subtle: #E2E8F0;
    --text-primary: #0F172A;
    --text-muted: #475569;

    --support-surface: #111C2D;
    --support-elevated: #263143;
    --support-border: #3C475A;
    --support-text: #FDFBFF;
    --support-text-muted: #BCC7DE;

    --accent-primary: #C2410C;
    --accent-bright: #F26330;
    --accent-tint: #FFEDE8;
    --accent-text: #832600;

    --status-empty: #16A34A;
    --status-empty-tint: #DCFCE7;
    --status-empty-text: #15803D;

    --status-occupied: #DC2626;
    --status-occupied-tint: #FEE2E2;
    --status-occupied-text: #B91C1C;

    --status-warn: #D97706;
    --status-warn-tint: #FEF3C7;
    --status-warn-text: #92400E;

    --radius-sm: 6px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --ease-out: cubic-bezier(0.23, 1, 0.32, 1);
}

/* Base typography & canvas */
html, body, [class*="css"] {
    font-family: "Geist", -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-primary);
}

.stApp {
    background-color: var(--bg-canvas);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}

/* Deep midnight slate sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--support-surface);
    border-right: 1px solid var(--support-border);
}

section[data-testid="stSidebar"] * {
    color: var(--support-text);
}

section[data-testid="stSidebar"] .stRadio,
section[data-testid="stSidebar"] .stRadio > div,
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    width: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    gap: 0.35rem !important;
}

section[data-testid="stSidebar"] .stRadio label {
    width: 100% !important;
    box-sizing: border-box !important;
    display: flex !important;
    align-items: center !important;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0.6rem 0.85rem;
    margin: 0 !important;
    cursor: pointer;
    transition: background-color 140ms var(--ease-out), border-color 140ms var(--ease-out);
}

section[data-testid="stSidebar"] .stRadio label > div:last-child {
    width: 100% !important;
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background-color: var(--accent-primary);
    border-color: var(--accent-bright);
}

section[data-testid="stSidebar"] .stRadio label > div:first-child {
    display: none;
}

section[data-testid="stSidebar"] .stRadio label p {
    font-size: 0.92rem;
    font-weight: 500;
    color: var(--support-text-muted) !important;
    margin: 0;
}

section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600;
}

@media (hover: hover) and (pointer: fine) {
    section[data-testid="stSidebar"] .stRadio label:not(:has(input:checked)):hover {
        background-color: var(--support-elevated);
    }
    section[data-testid="stSidebar"] .stRadio label:not(:has(input:checked)):hover p {
        color: var(--support-text) !important;
    }
}

/* Main area high-contrast headings & text (immune to OS dark mode) */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
.pcv-display {
    font-family: "Space Grotesk", "Geist", sans-serif !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.025em;
}

[data-testid="stMain"] [data-testid="stMetricValue"],
[data-testid="stMain"] [data-testid="stMetricValue"] > div {
    color: var(--text-primary) !important;
    font-family: "Space Mono", ui-monospace, monospace;
}

[data-testid="stMain"] [data-testid="stMetricLabel"],
[data-testid="stMain"] [data-testid="stMetricLabel"] p {
    color: var(--text-muted) !important;
}

[data-testid="stMain"] label p,
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
}

.pcv-mono {
    font-family: "Space Mono", ui-monospace, monospace;
    font-variant-numeric: tabular-nums;
}

/* Primary CTA buttons */
.stButton > button[kind="primary"] {
    background-color: var(--accent-primary);
    border: 1px solid var(--accent-primary);
    color: #FFFFFF;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.5rem 1.15rem;
    transition: transform 160ms var(--ease-out), background-color 160ms var(--ease-out);
}

.stButton > button[kind="primary"]:active {
    transform: scale(0.97);
}

@media (hover: hover) and (pointer: fine) {
    .stButton > button[kind="primary"]:hover {
        background-color: var(--accent-bright);
        border-color: var(--accent-bright);
    }
}

/* Cards & surfaces */
.pcv-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.25rem 1.4rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    transition: transform 180ms var(--ease-out), border-color 180ms var(--ease-out);
}

@media (hover: hover) and (pointer: fine) {
    .pcv-card-hover:hover {
        transform: translateY(-2px);
        border-color: #CBD5E1;
    }
}

.pcv-hero {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 2rem 2.2rem;
    margin-bottom: 1.25rem;
}

.pcv-hero-title {
    font-family: "Space Grotesk", sans-serif;
    font-size: clamp(1.9rem, 3.2vw, 2.55rem);
    line-height: 1.14;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 0.65rem 0 0.75rem 0;
}

.pcv-hero-sub {
    font-size: 1rem;
    line-height: 1.58;
    color: var(--text-muted);
    margin: 0;
    max-width: 60ch;
}

/* KPI metric cards */
.pcv-kpi {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.1rem 1.2rem;
    height: 100%;
}

.pcv-kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.pcv-kpi-value {
    font-family: "Space Mono", monospace;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.15;
    color: var(--text-primary);
    font-variant-numeric: tabular-nums;
}

.pcv-kpi-sub {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
}

/* Semantic badges */
.pcv-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    align-items: center;
}

.pcv-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.65rem;
    border-radius: 9999px;
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1.2;
}

.pcv-dot {
    width: 7px;
    height: 7px;
    border-radius: 9999px;
    display: inline-block;
}

.pcv-badge-accent {
    background: var(--accent-tint);
    color: var(--accent-text);
}

.pcv-badge-empty {
    background: var(--status-empty-tint);
    color: var(--status-empty-text);
}

.pcv-badge-occupied {
    background: var(--status-occupied-tint);
    color: var(--status-occupied-text);
}

.pcv-badge-warn {
    background: var(--status-warn-tint);
    color: var(--status-warn-text);
}

.pcv-badge-neutral {
    background: var(--bg-muted);
    color: var(--text-muted);
}

/* Callouts */
.pcv-callout {
    border-radius: var(--radius-md);
    padding: 0.95rem 1.15rem;
    font-size: 0.92rem;
    line-height: 1.5;
    margin: 0.9rem 0 1.2rem 0;
}

.pcv-callout-warn {
    background: var(--status-warn-tint);
    border: 1px solid #FDE68A;
    border-left: 4px solid var(--status-warn);
    color: var(--status-warn-text);
}

.pcv-callout-info {
    background: var(--accent-tint);
    border: 1px solid #FED7AA;
    border-left: 4px solid var(--accent-primary);
    color: var(--accent-text);
}

/* 7-stage stepper */
.pcv-stepper {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
    gap: 0.65rem;
    margin: 1rem 0 1.4rem 0;
}

.pcv-step {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--accent-primary);
    border-radius: var(--radius-md);
    padding: 0.85rem 0.9rem;
}

.pcv-step-num {
    font-family: "Space Mono", monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--accent-primary);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.pcv-step-title {
    font-family: "Space Grotesk", sans-serif;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0.25rem 0;
}

.pcv-step-desc {
    font-size: 0.8rem;
    line-height: 1.38;
    color: var(--text-muted);
}

/* Sidebar brand + meta */
.pcv-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding-bottom: 1rem;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid var(--support-border);
}

.pcv-brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 8px;
    background: var(--accent-primary);
    color: #FFFFFF;
    font-family: "Space Grotesk", sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.pcv-brand-logo {
    width: 42px;
    height: 42px;
    border-radius: 10px;
    background: #FFFFFF;
    padding: 3px;
    object-fit: contain;
    flex-shrink: 0;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.25);
}

.pcv-brand-name {
    font-family: "Space Grotesk", sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--support-text);
    line-height: 1.2;
}

.pcv-brand-sub {
    font-size: 0.75rem;
    color: var(--support-text-muted);
}

.pcv-sidebar-meta {
    margin-top: 1.6rem;
    padding-top: 0.95rem;
    border-top: 1px solid var(--support-border);
    font-size: 0.78rem;
}

.pcv-meta-row {
    display: flex;
    justify-content: space-between;
    padding: 0.24rem 0;
    gap: 0.5rem;
}

.pcv-meta-key {
    color: var(--support-text-muted);
}

.pcv-meta-val {
    font-family: "Space Mono", monospace;
    color: var(--support-text);
    font-weight: 500;
}

/* Feature bar rows (341-feature breakdown) */
.pcv-feat-row {
    margin-bottom: 0.72rem;
}

.pcv-feat-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.86rem;
    margin-bottom: 0.28rem;
}

.pcv-feat-track {
    height: 8px;
    background: var(--bg-muted);
    border-radius: 9999px;
    overflow: hidden;
}

.pcv-feat-fill {
    height: 100%;
    border-radius: 9999px;
    background: var(--accent-primary);
}

/* Streamlit container polish */
div[data-testid="stMetric"] {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 0.9rem 1.05rem;
}

/* Overview extra components (Stitch-aligned) */
.pcv-lot-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    padding: 0.62rem 0.85rem;
    border-radius: 8px;
    background: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    margin-bottom: 0.55rem;
    font-size: 0.88rem;
}

.pcv-lot-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.pcv-cta-banner {
    background: var(--support-surface);
    border: 1px solid var(--support-border);
    border-radius: var(--radius-md);
    padding: 1.6rem 1.9rem;
    margin-top: 0.75rem;
}

.pcv-cta-banner h2,
.pcv-cta-banner h3 {
    color: var(--support-text) !important;
    margin: 0 0 0.35rem 0;
}

.pcv-cta-banner p {
    color: var(--support-text-muted) !important;
    margin: 0;
    font-size: 0.9rem;
}

.pcv-footer {
    margin-top: 1.5rem;
    padding-top: 0.9rem;
    border-top: 1px solid var(--border-subtle);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    font-size: 0.82rem;
    color: var(--text-muted);
}

/* Compositor-only CSS reveal animations */
@keyframes pcv-reveal-up {
    from {
        opacity: 0;
        transform: translateY(10px) scale(0.985);
    }
    to {
        opacity: 1;
        transform: translateY(0) scale(1);
    }
}

@keyframes pcv-reveal-fade {
    from { opacity: 0; }
    to { opacity: 1; }
}

.pcv-reveal {
    opacity: 0;
    transform: translateY(10px) scale(0.985);
    animation: pcv-reveal-up 280ms var(--ease-out) forwards;
}

.pcv-d1 { animation-delay: 45ms; }
.pcv-d2 { animation-delay: 90ms; }
.pcv-d3 { animation-delay: 135ms; }
.pcv-d4 { animation-delay: 180ms; }

@media (prefers-reduced-motion: reduce) {
    .pcv-reveal {
        transform: none;
        animation-name: pcv-reveal-fade;
        animation-duration: 200ms;
    }
}
</style>
"""


def kpi_card(label: str, value: str, subtitle: str, delay_cls: str = "") -> str:
    """Render a Stitch-styled KPI card with optional reveal stagger."""
    cls = f"pcv-kpi pcv-card-hover pcv-reveal {delay_cls}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="pcv-kpi-label">{label}</div>'
        f'<div class="pcv-kpi-value">{value}</div>'
        f'<div class="pcv-kpi-sub">{subtitle}</div>'
        f"</div>"
    )
