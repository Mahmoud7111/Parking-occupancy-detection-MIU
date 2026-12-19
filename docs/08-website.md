# Website plan — Streamlit showcase for Parking Occupancy Detection

## Status
Implemented in `website/` (`app.py`, `pages.py`, `data_loader.py`, `styles.py`) with isolated dependencies in `requirements-website.txt`. Design tokens and two-tone midnight-slate sidebar layout were adapted from Google Stitch (`ParkingCV`, project `14170788609768881771`) with compositor-only CSS reveal animations (`transform` + `opacity`, `prefers-reduced-motion` fallback, pointer-gated hovers).

Run locally from `.venv`:

```bash
pip install -r requirements-website.txt
streamlit run website/app.py
```

## 1. Objective
Build a Streamlit website that presents this course project to visitors:
- what it does (classical image processing, no deep learning, one camera + OpenCV),
- how the pipeline works,
- the measured results (all traceable to `results/tables/`),
- an interactive "try yourself" demo section,
- who built it and what's future work.

Design direction comes from a Google Stitch mockup, adapted to Streamlit's component model (Stitch HTML/CSS does not fit Streamlit directly — see §4).

## 2. Audience & goals
- Course instructors/graders: pipeline, honest cross-lot results, two-dev split of work.
- Portfolio visitors: a clickable demo plus clean visuals.
- The two developers: one place to demo the project end to end.

## 3. Pages / sections
Single Streamlit app with sidebar navigation (`st.navigation` multi-page or a sidebar `st.selectbox`, decided at implementation). Proposed order:

| # | Section | What it shows | Source assets |
|---|---------|---------------|---------------|
| 1 | Landing / hero | Project one-liner, sensors-vs-CV problem, honest cross-lot + in-lot headline numbers, CTA to demo | README intro; headline F1 from `results/tables/` (E4 R1–R4 mean 0.7832, up to 0.9398 on R4; E5 no-CLAHE mean 0.8232; vs R5 in-lot 0.9983) |
| 2 | How it works (pipeline) | Seven-stage diagram + "Pipeline X-Ray" showing raw vs CLAHE crop, edge/blob segmentation, and the 341-feature breakdown (1 edge density, 2 gray, 10 LBP, 3 HSV, 324 HOG, 1 blob ratio) | `docs/FLOW.md` diagram, README pipeline table, `results/figures/crop_pair.png`, `crops_grid.png` |
| 3 | Try yourself | Lot/image picker (`pucpr` / `ufpr04` / `ufpr05`), overlay image (`"Free: X / Total: Y"`), paired `st.metric` cards (`true_free`, `pred_free`, `abs_error`) + E5/E6 comparison on that frame | `results/figures/demo_*.png` (3 already committed), `results/tables/count_error_*.csv` |
| 4 | Experiments & results | E1–E6 × R1–R5 summary table at top with cross-lot vs in-lot & E5 no-CLAHE callouts, plus Run (`R1`–`R5`) × Experiment (`E1`–`E6`) selector for confusion matrices & metrics, CLAHE ablation, and RF importance | `results/tables/metrics_E1_*.csv`, `r1_feature_sets.csv`, `svm_cross_lot.csv`, `r5_in_lot.csv`, `e5_clahe_ablation.csv`, `e6_random_forest_cross_lot.csv`, `e6_feature_importance.csv`, `results/figures/confusion_*.png`, `e5_clahe_ablation.png`, `e6_feature_importance.png` |
| 5 | Error analysis | Filterable/tabbed view of the 4 failure causes (occlusion, partial/neighbor car, shadows/sunlight, rain/wet reflection) + per-lot and per-weather error breakdowns | `results/figures/error_examples.png`, `error_causes.png`, `results/tables/error_review_summary.csv`, `error_by_lot.csv`, `error_by_weather.csv`, `error_examples.csv` |
| 6 | About / team | Two devs, split of work, course, limitations, future work (CNN/YOLO not implemented) | `WORK_SPLIT.md`, README authors/limitations/future-work |

Every number in sections 1, 4, 5 must trace to `results/tables/` — no fabricated metrics (project rule).

## 4. Design: Google Stitch → Streamlit
Stitch emits HTML/Tailwind/shadcn-style markup. Streamlit is Python with its own primitives, so the plan is to translate the *visual language*, not copy Stitch markup (raw Stitch HTML will not render in Streamlit and breaks the component model).

Stitch look to recreate:
- Clean cards, generous whitespace, rounded corners (`12px`), subtle borders/shadows.
- A hero block: big headline, sub-headline, 3–4 KPI metric cards, primary CTA button.
- Two-tone sidebar navigation, tabular numeric alignment for F1/MAE tables.

### Color tokens (light technical theme + parking overlay semantics)
Raw OpenCV `(0, 255, 0)` / `(0, 0, 255)` are too neon for UI backgrounds, so use muted, high-contrast equivalents for UI chrome while keeping the overlay semantics intact:

| Role | Token | Hex | Usage |
|---|---|---|---|
| Background (page) | `bg-canvas` | `#F8FAFC` | Main app background |
| Surface (cards / sidebar) | `bg-surface` | `#FFFFFF` | Cards, metric tiles, sidebar |
| Surface subtle | `bg-muted` | `#F1F5F9` | Table headers, code/stage pills |
| Border | `border-subtle` | `#E2E8F0` | Card outlines and dividers |
| Text primary | `text-primary` | `#0F172A` | Headings, metric values |
| Text secondary | `text-muted` | `#475569` | Captions, axis notes, subtitles |
| Sidebar (two-tone support) | `support-surface` | `#111C2D` (elevated `#263143`) | Midnight slate sidebar navigation |
| Primary accent (CTA / active nav) | `accent-primary` | `#C2410C` (bright `#F26330`, tint `#FFEDE8`) | Primary CTA button, active nav pill, stepper accents |
| Semantic empty / pass | `status-empty` | `#16A34A` (tint `#DCFCE7`) | Empty-spot badges, positive deltas |
| Semantic occupied / alert | `status-occupied` | `#DC2626` (tint `#FEE2E2`) | Occupied-spot badges, error/failure highlights |
| Semantic warning / transfer gap | `status-warn` | `#D97706` (tint `#FEF3C7`) | Cross-lot transfer caveat callouts |

### Google Stitch prompt
Use this prompt in Google Stitch to generate the reference mockup (and translate the resulting layout/spacing into Streamlit primitives):

> Design a clean, modern light-mode technical showcase web app for an academic computer vision project called **"Parking Occupancy Detection"** (classical OpenCV + SVM/Random Forest, no deep learning, evaluated cross-lot on PKLot).
>
> **Visual style:** Crisp off-white canvas (`#F8FAFC`), white cards (`#FFFFFF`) with `1px solid #E2E8F0` borders and `12px` rounded corners, slate typography (`#0F172A` headings, `#475569` body), cobalt blue primary CTA (`#2563EB`), and semantic parking-lot status badges—green (`#16A34A` on `#DCFCE7`) for "Empty" and red (`#DC2626` on `#FEE2E2`) for "Occupied". Use a left sidebar navigation with 6 sections: Overview, How It Works, Try Yourself, Experiments & Results, Error Analysis, About & Team.
>
> **Overview / Hero:** Headline "Parking Occupancy Detection from a Single Camera", concise subtitle contrasting classical OpenCV features against per-spot hardware sensors, a primary CTA button "Try the Live Demo", and 4 KPI metric cards: `0.7832` (Cross-Lot SVM Mean F1, R1–R4), `0.8232` (No-CLAHE SVM Mean F1, +0.0400), `0.9983` (In-Lot Same-Camera F1, R5), and `75,534` (Labeled 64×64 Spot Crops). Include a subtle amber callout explaining why cross-lot R1–R4 is the honest benchmark compared to in-lot R5.
>
> **How It Works:** A horizontal 7-step pipeline stepper (Acquisition → CLAHE → Perspective Crop → Canny + Blob Segmentation → 341 Features → RBF SVM → Free-Spot Overlay) plus a 2-column "Pipeline X-Ray" card showing raw vs CLAHE spot crops and the 341-feature breakdown.
>
> **Try Yourself:** Top lot selector dropdown (`PUCPR`, `UFPR04`, `UFPR05`), large annotated parking-lot image with green/red polygons and `"Free: X / Total: Y"` badge, and 3 side-by-side metric cards (`Ground Truth Free`, `Predicted Free`, `Count Error`).
>
> **Experiments & Results:** Clean E1–E6 × R1–R5 F1 comparison table at top, followed by a Run (`R1–R5`) and Experiment (`E1–E6`) selector beside a confusion matrix card and CLAHE ablation / Random Forest feature-importance chart cards.
>
> **Error Analysis & About:** 4 failure-cause summary cards (Occlusion, Partial/Neighbor Car, Shadows/Sunlight, Rain/Reflections) with example crop grid, and a clean 2-developer split card (Omar Abass & Mahmoud Sayed) + Future Work (CNN/YOLO deferred).

Streamlit implementation:
- `st.set_page_config(page_title="Parking Occupancy Detection", page_icon="🅿️", layout="wide")`.
- Custom theme via `st.markdown("<style>...</style>", unsafe_allow_html=True)` for colors, cards, and hero styling.
- Layout with `st.columns`, `st.container` / `st.expander` for cards; `st.metric` for headline numbers; `st.image` for figures; `st.dataframe` for result tables.
- Navigation via sidebar (`st.sidebar`) or Streamlit multi-page `pages/`.
- Interactive bits (demo picker, section toggles) via `st.session_state`, `st.selectbox`, `st.button`.

## 5. Tech stack & file placement
- Runtime: Python 3.11 in `.venv` (never conda — AGENTS.md hard rule).
- New dependency: `streamlit` (recommended: isolate in `requirements-website.txt` for Streamlit Community Cloud so the core ML `requirements.txt` and CI `dependencies` job stay untouched; or add to `requirements.txt` if a single environment is preferred); optional `plotly` / `altair` only if interactive charts are wanted (static PNGs from `results/figures/` are the default).
- Keep CI green: `ruff check .` and `pytest` must still pass. Website code should not break the existing CI subset.
- Location: to be decided (§9, Q1). Candidates: `website/`, `streamlit_app/`, or repo root. This plan lives in `docs/08-website.md` and is indexed from `docs/README.md`; no top-level `.md` files (AGENTS.md).
- Read-only access to repo assets: `results/tables/*.csv` and `results/figures/*.png`. Do **not** commit `data/` or `results/models/` (AGENTS.md). Trained models live in `results/models/` (gitignored) and are not shipped with the site — see §6.

## 6. The "try yourself" demo — constraints & options
The demo needs a trained model plus an image with spot polygons. The committed repo has neither (no committed images; `results/models/` is gitignored). Options, simplest first:

- **A — Precomputed overlays (recommended for v1):** use the committed `results/figures/demo_*.png` overlays (one per lot: `pucpr`, `ufpr04`, `ufpr05`), paired with each image's measured `true_free`, `pred_free`, and `abs_error` rows from `results/tables/count_error_*.csv`; the user picks a lot from a dropdown. Runs everywhere, no model or network needed at runtime.
- **B — Train on demand:** app fetches the subset and trains the SVM live. Too slow / network-dependent for a website; keep as local-only, not planned.
- **C — Load a local model:** if `results/models/svm.joblib` (from `config.MODEL_PATH`) and local `data/` + FiftyOne `PKLot` annotations exist on the user's machine, run `src/demo.py`'s `run_demo()` on a chosen sample image. Note that `run_demo()` requires both the image and its spot polygons (automatic spot detection is listed under Limitations / Future work), so arbitrary uploaded photos cannot be classified without polygons. Local-only; falls back to option A when no model or dataset is present.

Plan: implement **A** first so the site works out of the box; add **C** as a local enhancement later. Do not commit `data/` or `results/models/`; document that demo images are generated locally and never committed.

## 7. Implementation phases
1. **Phase 1 — Scaffold:** Streamlit entry point, page config, custom CSS theme, sidebar navigation, landing page.
2. **Phase 2 — Pipeline + About pages:** static copy + figures from `results/figures/`.
3. **Phase 3 — Experiments page:** load CSVs into `st.dataframe`, show confusion-matrix images + feature-importance chart.
4. **Phase 4 — Try yourself:** option A image picker + overlay + predicted-vs-true free count + count error; graceful fallback if no demo assets exist.
5. **Phase 5 — Polish:** Stitch-style CSS refinements (cards, hero, accent color), responsiveness notes, deploy instructions (local `streamlit run` or Streamlit Community Cloud).

## 8. Definition of done (website)
- `streamlit run` launches from `.venv` without errors.
- All six sections render; figures load; tables read from `results/tables/`.
- `ruff check .` and `pytest` still pass.
- Nothing from `data/` or `results/models/` is committed; no large uncommitted assets.
- Design matches the Stitch intent (cards, hero, accent color) using Streamlit primitives, not copied Stitch HTML.

## 9. Open questions for the user
1. Where should the Streamlit app live: `website/`, `streamlit_app/`, or repo root?
2. Should "try yourself" start with static precomputed overlays (option A) or aim for live prediction with a local model (option C)?
3. Interactive charts (plotly/altair) or static PNG figures from `results/figures/`? (Default: static PNGs.)
4. Preferred deploy target: local only, Streamlit Community Cloud, or something else?
5. Accent color: green/red matching the demo overlay, or the Stitch palette?
