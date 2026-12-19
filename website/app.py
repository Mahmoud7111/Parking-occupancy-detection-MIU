"""Entry point for the Parking Occupancy Detection Streamlit showcase."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAV_ITEMS = [
    "Overview",
    "How It Works",
    "Try Yourself",
    "Experiments & Results",
    "Error Analysis",
    "About & Team",
]


def _navigate_to(page: str) -> None:
    st.session_state["active_page"] = page
    st.rerun()


def _logo_data_uri(logo_path: Path) -> str | None:
    """Return a base64 data URI for the sidebar logo PNG."""
    import base64

    if not logo_path.is_file():
        return None
    encoded = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def main() -> None:
    from website import pages
    from website.styles import STITCH_CSS

    logo_path = ROOT / "website" / "assets" / "logo.png"
    st.set_page_config(
        page_title="Parking Occupancy Detection",
        page_icon=str(logo_path) if logo_path.is_file() else "🅿️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STITCH_CSS, unsafe_allow_html=True)

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = NAV_ITEMS[0]

    logo_uri = _logo_data_uri(logo_path)
    brand_icon_html = (
        f'<img class="pcv-brand-logo" src="{logo_uri}" alt="ParkingCV logo" />'
        if logo_uri
        else '<div class="pcv-brand-icon">P</div>'
    )

    with st.sidebar:
        st.markdown(
            f"""
            <div class="pcv-brand">
                {brand_icon_html}
                <div>
                    <div class="pcv-brand-name">ParkingCV</div>
                    <div class="pcv-brand-sub">OpenCV + SVM Showcase</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        selected = st.radio(
            "Navigation",
            NAV_ITEMS,
            index=NAV_ITEMS.index(st.session_state["active_page"]),
            label_visibility="collapsed",
        )
        if selected != st.session_state["active_page"]:
            st.session_state["active_page"] = selected
            st.rerun()

        st.markdown(
            """
            <div class="pcv-sidebar-meta">
                <div class="pcv-meta-row">
                    <span class="pcv-meta-key">Dataset</span>
                    <span class="pcv-meta-val">PKLot</span>
                </div>
                <div class="pcv-meta-row">
                    <span class="pcv-meta-key">Approach</span>
                    <span class="pcv-meta-val">Classical CV</span>
                </div>
                <div class="pcv-meta-row">
                    <span class="pcv-meta-key">Source Trace</span>
                    <span class="pcv-meta-val" style="color:#F26330;">results/tables/</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    active = st.session_state["active_page"]
    if active == "Overview":
        pages.render_overview(_navigate_to)
    elif active == "How It Works":
        pages.render_how_it_works()
    elif active == "Try Yourself":
        pages.render_try_yourself()
    elif active == "Experiments & Results":
        pages.render_experiments()
    elif active == "Error Analysis":
        pages.render_error_analysis()
    elif active == "About & Team":
        pages.render_about()


if __name__ == "__main__":
    main()
