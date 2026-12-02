"""Regenerates the expected values embedded in TextDetectionPostProcessingTests.cs.

Usage: python make_text_detection_fixtures.py   (rewrites the region between the `// <fixtures>` markers in ../TextDetectionPostProcessingTests.cs)
Needs numpy, cv2, torch and transformers with PPOCRV5ServerDetImageProcessor. Probability maps are digit grids (digit / 10), so they are
exactly reproducible on the C# side; boxes come from PPOCRV5ServerDetImageProcessor._boxes_from_bitmap, crops from the model card's CropByQuadPoints.
"""
import base64
import pathlib

import cv2
import numpy as np
from transformers.models.pp_ocrv5_server_det.image_processing_pp_ocrv5_server_det import PPOCRV5ServerDetImageProcessor

proc = PPOCRV5ServerDetImageProcessor()


def digit_map(w, h, shapes, specks=()):
    canvas = np.zeros((h, w), np.uint8)
    for pts, value in shapes:
        cv2.fillPoly(canvas, [np.array(pts, np.int32)], int(value))
    for x, y, v in specks:
        canvas[y, x] = v
    return canvas


def grid_literal(canvas):
    return ",\n".join('        "%s"' % "".join(str(int(v)) for v in row) for row in canvas)


def boxes_for(canvas, src_w, src_h):
    pred = np.vectorize(lambda d: np.float32(d / 10.0), otypes=[np.float32])(canvas)
    boxes, scores = proc._boxes_from_bitmap(pred, pred > 0.3, src_w, src_h, 0.6, 1.5, 3, 1000)
    return [(b.astype(int).reshape(-1).tolist(), float(s)) for b, s in zip(boxes, scores)]


def case(name, canvas, src_w, src_h):
    h, w = canvas.shape
    out = [f"    private static readonly string[] {name}Map =\n    [\n{grid_literal(canvas)},\n    ];\n"]
    exp = boxes_for(canvas, src_w, src_h)
    items = ",\n".join("        ([%s], %.9gf)" % (", ".join(map(str, b)), s) for b, s in exp)
    out.append(f"    private static readonly (int[] Corners, float Score)[] {name}Expected =\n    [\n{items}{',' if items else ''}\n    ];\n")
    out.append(f"    private const int {name}SourceWidth = {src_w}, {name}SourceHeight = {src_h};\n")
    return "\n".join(out)


def crop_reference(img, quad):
    rect = cv2.minAreaRect(np.array(quad).astype(np.int32))
    points = sorted(list(cv2.boxPoints(rect)), key=lambda x: x[0])
    a, d = (0, 1) if points[1][1] > points[0][1] else (1, 0)
    b, c = (2, 3) if points[3][1] > points[2][1] else (3, 2)
    box = np.array([points[a], points[b], points[c], points[d]], np.float32)
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    std = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    m = cv2.getPerspectiveTransform(box, std)
    warped = cv2.warpPerspective(img, m, (width, height), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(warped) if warped.shape[0] / warped.shape[1] >= 1.5 else warped


def gradient_image(w, h):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([(4 * x + y) % 256, (3 * y + x) % 256, 128 + (60 * np.sin(x / 7.0) * np.cos(y / 5.0)).astype(int)], -1).astype(np.uint8)


def crop_literal(name, img, quad):
    out = crop_reference(img, quad)
    h, w = out.shape[:2]
    b64 = base64.b64encode(out.tobytes()).decode()
    q = ", ".join("(%d, %d)" % tuple(p) for p in quad)
    chunks = [b64[i:i + 100] for i in range(0, len(b64), 100)]
    lit = " +\n        ".join('"%s"' % c for c in chunks)
    return (f"    private static readonly (int X, int Y)[] {name}Quad = [{q}];\n"
            f"    private const int {name}Width = {w}, {name}Height = {h};\n"
            f"    private const string {name}Rgb =\n        {lit};\n")


def edge_areas(hull):
    areas = []
    for i in range(len(hull)):
        e = (hull[(i + 1) % len(hull)] - hull[i]).astype(float)
        e /= np.linalg.norm(e)
        u = hull @ e
        v = hull @ np.array([-e[1], e[0]])
        areas.append((u.max() - u.min()) * (v.max() - v.min()))
    return sorted(areas)


def main():
    parts = []
    parts.append(case("TwoBlobs", digit_map(40, 24, [([(3, 4), (17, 4), (17, 10), (3, 10)], 9),
                                                      ([(22, 14), (36, 10), (37, 16), (23, 20)], 9)]), 80, 48))
    parts.append(case("TinyBlobDropped", digit_map(40, 24, [([(3, 4), (4, 4), (4, 5), (3, 5)], 9),
                                                            ([(20, 12), (34, 12), (34, 17), (20, 17)], 9)]), 80, 48))
    parts.append(case("BelowBoxThreshold", digit_map(40, 24, [([(3, 4), (17, 4), (17, 10), (3, 10)], 5)]), 80, 48))
    rng = np.random.default_rng(7)
    shapes = []
    for _ in range(7):
        cx, cy = rng.uniform(8, 56), rng.uniform(6, 34)
        w, h, ang = rng.uniform(8, 20), rng.uniform(4, 8), rng.uniform(-0.5, 0.5)
        c, s = np.cos(ang), np.sin(ang)
        pts = [(cx + dx * c - dy * s, cy + dx * s + dy * c) for dx, dy in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]]
        shapes.append(([(int(round(x)), int(round(y))) for x, y in pts], int(rng.choice([9, 9, 8, 7, 6]))))
    specks = [(int(rng.integers(0, 64)), int(rng.integers(0, 40)), int(rng.integers(3, 10))) for _ in range(25)]
    parts.append(case("Scattered", digit_map(64, 40, shapes, specks), 130, 77))

    # Min-area rectangle fuzz: random integer point sets (the hull is taken on the C# side), expected cv2.boxPoints order.
    rects = []
    for _ in range(200):
        n = int(rng.integers(3, 12))
        pts = rng.integers(0, 40, size=(n, 2)).astype(np.int32)
        hull = cv2.convexHull(pts.reshape(-1, 1, 2)).reshape(-1, 2)
        if len(hull) < 3:
            continue
        r = cv2.minAreaRect(pts.reshape(-1, 1, 2))
        areas = edge_areas(hull)
        if len(areas) > 1 and areas[1] < areas[0] * 1.0001:
            continue  # two different rectangles of (numerically) equal area: which one wins is float noise
        rects.append((pts.reshape(-1).tolist(), cv2.boxPoints(r).reshape(-1).tolist()))
    # Axis-aligned and symmetric cases (equal-area ties).
    for hull in ([(3, 2), (9, 2), (9, 4), (3, 4)], [(0, 0), (4, 0), (4, 4), (0, 4)], [(0, 2), (2, 0), (4, 2), (2, 4)]):
        r = cv2.minAreaRect(np.array(hull, np.int32).reshape(-1, 1, 2))
        rects.append((np.array(hull).reshape(-1).tolist(), cv2.boxPoints(r).reshape(-1).tolist()))
    items = ",\n".join("        ([%s], [%s])" % (", ".join(map(str, h)), ", ".join("%.7gf" % v for v in b)) for h, b in rects)
    parts.append(f"    private static readonly (int[] Points, float[] Box)[] MinAreaRects =\n    [\n{items},\n    ];\n")

    img = gradient_image(48, 32)
    parts.append("    private const int CropImageWidth = 48, CropImageHeight = 32;\n")
    parts.append(crop_literal("WideCrop", img, [(10, 12), (38, 6), (40, 14), (12, 20)]))
    parts.append(crop_literal("TallCrop", img, [(14, 4), (22, 6), (20, 28), (12, 26)]))
    parts.append(crop_literal("AxisCrop", img, [(5, 5), (30, 5), (30, 15), (5, 15)]))
    parts.append(crop_literal("OutsideCrop", img, [(-6, 10), (20, 8), (21, 18), (-5, 20)]))

    path = pathlib.Path(__file__).resolve().parent.parent / "TextDetectionPostProcessingTests.cs"
    text = path.read_text()
    a = text.index("    // <fixtures>") + len("    // <fixtures>\n")
    b = text.index("    // </fixtures>")
    path.write_text(text[:a] + "\n".join(parts) + text[b:])


main()
