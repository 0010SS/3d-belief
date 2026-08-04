import os
import re
import json
from typing import Tuple, Union

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
import supervision as sv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if api_key is None:
    raise RuntimeError("GEMINI_API_KEY env var not set")

client = genai.Client(api_key=api_key)

safety_settings = [
    types.SafetySetting(
        category="HARM_CATEGORY_DANGEROUS_CONTENT",
        threshold="BLOCK_ONLY_HIGH",
    ),
]

# Segmentation model. The `gemini-2.5-*` family now returns masks as
# `<start_of_mask><seg_N>...` tokens whose codebook is not public, so the
# original pin decodes to zero usable masks on every frame and the pipeline as
# released cannot produce a single scored row. Among models that emit locally
# decodable geometry, `gemini-robotics-er-1.6-preview` is pinned because its
# mask area is far more stable across repeated identical calls than
# `gemini-3.5-flash` (sd 1.3% vs 3.3% of image over 5 trials, and 3.5-flash
# returned a usable mask in 0/5). Stability matters more than usual here: these
# masks *define* the evaluation crop that gets unprojected and scored, rather
# than being model output under evaluation.
MODEL_NAME = "gemini-robotics-er-1.6-preview"
TEMPERATURE = 0.5
NORM_SCALE = 1000.0  # Gemini normalises spatial coordinates to 0-1000

def _empty_detections() -> sv.Detections:
    return sv.Detections(
        xyxy=np.zeros((0, 4), dtype=np.float32),
        confidence=np.zeros((0,), dtype=np.float32),
        class_id=np.zeros((0,), dtype=np.int64),
    )


def _extract_json_list(text: str):
    """
    Try to extract a JSON list from Gemini text even if it includes extra prose/code fences.
    Returns Python object (list) or None.
    """
    if not text:
        return None

    # Strip markdown code fences if present
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, list) else None
        except Exception:
            pass

    # Try to find the first [...] block (best-effort)
    m = re.search(r"(\[\s*{.*}\s*\])", text, flags=re.DOTALL)
    if m:
        candidate = m.group(1)
        try:
            obj = json.loads(candidate)
            return obj if isinstance(obj, list) else None
        except Exception:
            return None

    # Last resort: try full text
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, list) else None
    except Exception:
        return None


def _safe_detections_from_json(result_text: str, resolution_wh: Tuple[int, int]) -> sv.Detections:
    """
    Build detections from a JSON list of entries with key 'box_2d'.
    This is a fallback when sv.Detections.from_vlm fails.
    We ignore masks here (metrics often only need boxes); you can extend if you need masks.
    """
    obj = _extract_json_list(result_text)
    if not obj:
        return _empty_detections()

    w, h = resolution_wh
    xyxy_list = []
    conf_list = []
    class_id_list = []

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    for entry in obj:
        if not isinstance(entry, dict):
            continue
        box = entry.get("box_2d", None)
        if box is None:
            continue

        # Try common formats:
        # 1) {"box_2d": [x1, y1, x2, y2]}
        # 2) {"box_2d": {"x1":..., "y1":..., "x2":..., "y2":...}}
        # 3) {"box_2d": {"xmin":..., "ymin":..., "xmax":..., "ymax":...}}
        x1 = y1 = x2 = y2 = None
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x1, y1, x2, y2 = box
        elif isinstance(box, dict):
            for a, b in [("x1", "y1"), ("xmin", "ymin")]:
                if a in box and b in box:
                    x1, y1 = box[a], box[b]
                    break
            for a, b in [("x2", "y2"), ("xmax", "ymax")]:
                if a in box and b in box:
                    x2, y2 = box[a], box[b]
                    break

        if x1 is None or y1 is None or x2 is None or y2 is None:
            continue

        # Sometimes models return normalized coords [0,1]; detect + scale.
        vals = np.array([x1, y1, x2, y2], dtype=np.float32)
        if np.all(np.isfinite(vals)) and vals.max() <= 1.5:
            vals[0] *= w
            vals[2] *= w
            vals[1] *= h
            vals[3] *= h

        x1, y1, x2, y2 = [float(v) for v in vals]
        x1 = clamp(x1, 0.0, float(w))
        x2 = clamp(x2, 0.0, float(w))
        y1 = clamp(y1, 0.0, float(h))
        y2 = clamp(y2, 0.0, float(h))

        # Ensure proper ordering
        if x2 <= x1 or y2 <= y1:
            continue

        xyxy_list.append([x1, y1, x2, y2])

        # Confidence: may be missing -> default 1.0
        conf = entry.get("confidence", entry.get("score", None))
        try:
            conf = float(conf)
        except Exception:
            conf = 1.0
        conf_list.append(conf)

        # Optional: map label text to a single class id (0)
        class_id_list.append(0)

    if len(xyxy_list) == 0:
        return _empty_detections()

    return sv.Detections(
        xyxy=np.asarray(xyxy_list, dtype=np.float32),
        confidence=np.asarray(conf_list, dtype=np.float32),
        class_id=np.asarray(class_id_list, dtype=np.int64),
    )


def _rasterize_mask(spec, resolution_wh: Tuple[int, int]):
    """Turn one `mask` field into a boolean (H, W) array, or None if undecodable.

    The response format varies **per call** even for a fixed model, so shapes are
    discriminated by element arity rather than by trusting a single format:

    * ``[[y, x], ...]``               -- polygon vertices (arity 2)
    * ``[[y0, x0, y1, x1], ...]``     -- union of axis-aligned rectangles (arity 4)
    * ``[y, x, y, x, ...]``           -- flat alternating run
    * ``"data:image/png;base64,..."`` -- legacy PNG, retained so previously
                                         captured responses still parse

    Coordinates are normalised by ``NORM_SCALE`` and rasterised with PIL.
    Returning None (rather than a blank mask) is deliberate: a blank mask would
    flow downstream and score as a total miss, which is indistinguishable from
    the model genuinely predicting nothing.
    """
    from PIL import ImageDraw

    W, H = resolution_wh

    # Legacy base64 PNG
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            return None
        if s.startswith("data:"):
            s = s.split(",", 1)[-1]
        try:
            import base64, io
            m = Image.open(io.BytesIO(base64.b64decode(s))).convert("L")
            if m.size != (W, H):
                m = m.resize((W, H), Image.Resampling.NEAREST)
            arr = np.asarray(m) > 127
            return arr if arr.any() else None
        except Exception:
            return None

    if not isinstance(spec, (list, tuple)) or len(spec) == 0:
        return None

    def sx(v):
        return float(v) / NORM_SCALE * W

    def sy(v):
        return float(v) / NORM_SCALE * H

    img = Image.new("1", (W, H), 0)
    draw = ImageDraw.Draw(img)

    first = spec[0]
    try:
        if isinstance(first, (list, tuple)):
            arity = len(first)
            if arity == 2:                                   # polygon [y, x]
                pts = [(sx(p[1]), sy(p[0])) for p in spec
                       if isinstance(p, (list, tuple)) and len(p) >= 2]
                if len(pts) < 3:
                    return None
                draw.polygon(pts, fill=1)
            elif arity == 4:                                 # rectangle union
                drew = False
                for r in spec:
                    if not (isinstance(r, (list, tuple)) and len(r) >= 4):
                        continue
                    y0, x0, y1, x1 = (sy(r[0]), sx(r[1]), sy(r[2]), sx(r[3]))
                    if x1 < x0:
                        x0, x1 = x1, x0
                    if y1 < y0:
                        y0, y1 = y1, y0
                    if x1 > x0 and y1 > y0:
                        draw.rectangle([x0, y0, x1, y1], fill=1)
                        drew = True
                if not drew:
                    return None
            else:
                return None
        else:                                                # flat y, x, y, x...
            flat = [float(v) for v in spec]
            if len(flat) < 6 or len(flat) % 2:
                return None
            pts = [(sx(flat[i + 1]), sy(flat[i])) for i in range(0, len(flat), 2)]
            draw.polygon(pts, fill=1)
    except Exception:
        return None

    arr = np.asarray(img, dtype=bool)
    return arr if arr.any() else None


def _detections_from_gemini(text: str, resolution_wh: Tuple[int, int]) -> sv.Detections:
    """Parse Gemini's segmentation response into Detections with real masks.

    Replaces ``sv.Detections.from_vlm(VLM.GOOGLE_GEMINI_2_5, ...)``, which only
    understands the legacy ``data:image/png;base64,...`` mask form. On the newer
    geometric responses it appends a blank mask, skips its own confidence
    bookkeeping, and then raises on the length mismatch.

    Detections whose mask cannot be decoded are **dropped**, rather than passed
    downstream with a blank mask where they would silently score as a total miss.
    """
    W, H = resolution_wh
    items = _extract_json_list(text)
    if items is None:
        return _empty_detections()

    boxes, masks = [], []
    for it in items:
        if not isinstance(it, dict):
            continue
        box = it.get("box_2d")
        if not (isinstance(box, (list, tuple)) and len(box) >= 4):
            continue
        m = _rasterize_mask(it.get("mask"), resolution_wh)
        if m is None:
            continue
        ymin, xmin, ymax, xmax = [float(v) for v in box[:4]]
        x0, x1 = xmin / NORM_SCALE * W, xmax / NORM_SCALE * W
        y0, y1 = ymin / NORM_SCALE * H, ymax / NORM_SCALE * H
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        boxes.append([max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)])
        masks.append(m)

    if not boxes:
        return _empty_detections()
    return sv.Detections(
        xyxy=np.asarray(boxes, dtype=np.float32),
        confidence=np.ones((len(boxes),), dtype=np.float32),
        class_id=np.zeros((len(boxes),), dtype=np.int64),
        mask=np.asarray(masks, dtype=bool),
    )


def segment_label_with_gemini(
    image_np: np.ndarray,
    label: str,
    return_annotated: bool = False,
) -> Union[sv.Detections, Tuple[sv.Detections, Image.Image]]:
    """
    Run Gemini 2.5 instance segmentation for a given label.

    Args:
        image_np: HxWx3 uint8 numpy array (RGB) OR PIL Image.
        label: text label to segment, e.g. "toilet", "motorcycle".
        return_annotated: if True, also returns a PIL Image with overlays.

    Returns:
        detections or (detections, annotated_image)
    """
    # Ensure PIL image in RGB
    if isinstance(image_np, Image.Image):
        image = image_np.convert("RGB")
    else:
        image_np = np.asarray(image_np)

        # Handle common extra dimensions
        if image_np.ndim == 4:
            # e.g. (1, H, W, 3) or (T, H, W, 3)
            image_np = image_np[0]

        # Handle channel-first RGB/RGBA
        if image_np.ndim == 3 and image_np.shape[0] in (3, 4) and image_np.shape[-1] not in (3, 4):
            image_np = np.transpose(image_np, (1, 2, 0))

        # Drop alpha if RGBA
        if image_np.ndim == 3 and image_np.shape[-1] == 4:
            image_np = image_np[..., :3]

        # Validate final shape
        if image_np.ndim != 3 or image_np.shape[-1] != 3:
            raise ValueError(f"Expected image shape (H, W, 3), got {image_np.shape}")

        if image_np.dtype != np.uint8:
            image_np = np.clip(image_np, 0, 255).astype(np.uint8)

        image = Image.fromarray(image_np, mode="RGB")

    width, height = image.size
    target_height = max(1, int(1024 * height / max(1, width)))
    resized_image = image.resize((1024, target_height), Image.Resampling.LANCZOS)

    prompt = (
        f"Give the segmentation masks for the {label}. "
        "Output a JSON list of segmentation masks where each entry contains "
        'the 2D bounding box in the key "box_2d", '
        'the segmentation mask in key "mask", '
        'and the text label in the key "label". Use descriptive labels.'
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt, resized_image],
        config=types.GenerateContentConfig(
            temperature=TEMPERATURE,
            safety_settings=safety_settings,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        ),
    )

    resolution_wh = image.size

    detections = _detections_from_gemini(response.text or "", resolution_wh)

    if not return_annotated:
        return detections

    thickness = sv.calculate_optimal_line_thickness(resolution_wh=resolution_wh)
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=resolution_wh) / 3

    box_annotator = sv.BoxAnnotator(thickness=thickness)
    label_annotator = sv.LabelAnnotator(
        smart_position=True,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_position=sv.Position.CENTER,
    )
    masks_annotator = sv.MaskAnnotator()

    annotated = image
    for annotator in (box_annotator, label_annotator, masks_annotator):
        annotated = annotator.annotate(scene=annotated, detections=detections)

    if not isinstance(annotated, Image.Image):
        annotated = Image.fromarray(annotated)

    return detections, annotated