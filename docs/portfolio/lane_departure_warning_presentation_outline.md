# Lane Departure Warning Portfolio Presentation Outline

This presentation summarizes the portfolio story as a three-stage rebuild:

1. Existing restoration: faithful Python/OpenCV reconstruction of the 2013 thesis algorithm.
2. First modern: profiled ROI selection, finite line-segment detection, golden-frame ranking, and regression validation.
3. Improved modern: control-state evaluation plus a guarded lightweight ML lane regressor.

## Slide Flow

1. Title and thesis: legacy restoration to segment-first modernization to ML-backed control evidence.
2. Portfolio thesis: the goal is engineering evidence, not a prettier lane overlay.
3. Existing restoration: preserve ROI, Hough lines, vanishing point, missing-lane estimate, fading memory, and warning persistence.
4. First modern: replace hidden fixed assumptions with profile schema, ROI policy, segment candidates, and golden ranking.
5. Improved modern: separate perception output from control-state warning decisions.
6. ML hybrid: apply the learned regressor on every generated comparison frame, but accept it only through a segment-agreement gate.
7. Four-panel evidence: original, legacy restoration, first modern, and improved modern on the same frame.
8. Metrics snapshot: show ML usage, ML acceptance, legacy warning counts, and improved states without overclaiming direct safety wins.
9. Conclusion: the project demonstrates restoration discipline, data schema thinking, control engineering framing, and measured ML integration.

## Evidence Boundaries

- The PPTX uses frame captures from local regenerated real-road comparison videos under `modern_rebuild/outputs/`.
- The raw MP4 and CSV files are intentionally ignored local evidence artifacts.
- The tracked metrics summary is `docs/portfolio/modern_comparison_metrics_snapshot.md`.
- The tracked real-road evidence note is `docs/portfolio/real_road_comparison_evidence.md`.
- The ML baseline is a lightweight learned regressor trained on generated benchmark samples, not a production ADAS model.
- On real-road Udacity clips, the ML regressor runs on every frame but is rejected by the segment-agreement gate, so the video explicitly shows domain-shift-aware gating rather than forced ML geometry.
- Future UFLD/ONNX integration should reuse the same adapter, golden evaluation, and control-state metrics.
