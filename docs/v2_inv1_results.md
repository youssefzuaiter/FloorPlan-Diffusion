# v2 Investigation 1: CubiCasa5K as a polygon dataset (22 Dec 2026)

Script: `scripts/v2_inv1_polygon_audit.py` (no model, CPU, 62 s for all 6,089 floors / 51,175 rooms).
Output: `outputs/v2/inv1/` (`summary.json`, `floors.csv`, `rooms.csv`). The test split was read as data only (no model).

**Pre-registered G1 rule:** on validation, the round trip polygons → v1 rasterizer → v1 reader gives the correct room count on ≥ 95 % of floors and area within 2 % on ≥ 98 %.

## Result: G1 FAILED, as pre-registered. The cause is the pixel reader, not the polygons.

| Measure (validation, 493 floors) | Result |
|---|---|
| A. Polygon room count = v1 label | **100 %** |
| A. Polygon area = v1 label (within 0.1 %) | **100 %** |
| D. Round trip room count exact | **91.5 %** (target 95 %) ✗ |
| D. Round trip room count within ±1 | 99.0 % |
| D. Round trip area within 2 % | **87.0 %** (target 98 %) ✗ |
| D. Round trip area ratio, median | 0.994 |

Train (5,092) and test (504) give the same picture: 92.7 % / 94.4 % exact count, 89.6 % / 88.3 % area within 2 %.

**Interpretation.** The polygons are exact: every v1 label comes straight from them. What loses accuracy is turning them into 10 cm pixels and reading them back. That costs about 8 % of room counts (rooms split or merged by the 1-pixel outline gap) and about 0.6 % of area (thin boundaries). This is the v1 reader ceiling already measured on 122 floors (91 %), now confirmed on all floors.

**Consequence for v2 (proposed, needs a decision):** v2 should measure room count and area **on the polygons**, not through the v1 pixel reader. The reader stays only for comparisons with v1. A polygon-level G1 should be registered in its place. The failed gate is kept on record and not rewritten.

## Other findings (all 6,089 floors unless stated)

**Room shapes (train, 42,864 rooms):**

| Shape | Share |
|---|---|
| Rectangle | 59.4 % |
| L-shape | 18.6 % |
| Orthogonal, 8 corners | 7.9 % |
| Orthogonal, 10+ corners | 6.1 % |
| Non-orthogonal (angled walls) | 7.0 % |
| Other orthogonal / invalid | 1.0 % |

Rectangles and L-shapes cover **78 %** of rooms; orthogonal shapes about **92 %**. This supports the staged plan (rectangles → L-shapes → orthogonal polygons). About 7 % of rooms have angled walls that a purely orthogonal model cannot represent.

**Layout coherence:**
- **Overlaps:** 15.7–17.9 % of floors have more than 0.5 m² of overlap between room polygons. The median overlap is small (0.3 % of room area), but a few floors overlap by up to 28.6 m² (annotation errors). A cleaning or filtering rule is needed.
- **Gaps:** 5.3–8.9 % of floors have more than 1 m² inside the outer boundary covered by neither a room nor a wall. The median gap is 0.
- **Invalid polygons:** 0.7–1.8 % of floors contain at least one self-intersecting or degenerate room polygon.

**Room types:** 33 distinct raw types in train. **25.8 % of rooms are untyped** (`Undefined`, `UserDefined`, `Room`). Most common typed: Bedroom (6,613), Bath (5,869), Kitchen (3,779), Entry (3,478), LivingRoom (3,290), Closet (2,250), Storage, DraughtLobby, Utility.

**Thin rooms:** 3.5–3.8 % of rooms have a shortest side under 0.9 m (mostly closets and storage). Minimum-dimension rules must allow these room types.

## Decisions needed

1. **Replace G1 with a polygon-level gate?** Proposed: polygon labels equal v1 labels (already 100 %), invalid-polygon floors ≤ 2 %, and overlap/gap rules defined. Count and area in v2 are then measured on polygons.
2. **Overlaps and gaps:** repair small ones (snap / clip), drop floors above a threshold (for example overlap > 2 m² or gap > 2 m²), and report how many floors are dropped.
3. **Untyped rooms (26 %):** keep them as an "other" group, infer a type from size and position, or train type conditioning only on typed rooms.
4. **Angled rooms (7 %):** approximate them with orthogonal polygons, or exclude such floors from the first versions.

## Decisions (owner, 22 Dec 2026)

1. **G1 replaced by a polygon-level gate.** Room count and area in v2 are measured on polygons; the failed pixel gate stays on record. The v1 reader is used only for comparisons with v1.
2. **Overlaps and gaps:** repair small ones, drop floors with more than 2 m² of overlap or gap, and report the number dropped.
3. **Untyped rooms** (`Undefined`, `UserDefined`, `Room`) form an "other" group.
4. **Angled rooms** are approximated by right-angled (orthogonal) shapes.
