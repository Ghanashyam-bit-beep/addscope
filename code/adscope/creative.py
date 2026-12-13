"""Creative inspection. Uses local metadata by default and optional VLM inspection."""
from __future__ import annotations
from pathlib import Path
import base64, os
from PIL import Image, ImageStat
import io

def inspect_asset(dataset_dir: Path, media_path: str | None, ad_copy: str, cta: str | None,
                  video_rows=None) -> dict:
    result = {"media_path": media_path, "media_type": "unknown", "available": False,
              "copy": ad_copy or "", "cta": cta or "", "visual_summary": None,
              "visual_method": "metadata_only"}
    if not media_path:
        return result
    path = Path(dataset_dir) / media_path
    if not path.exists():
        return result
    result["available"] = True
    suffix = path.suffix.lower()
    result["media_type"] = "video" if suffix in {".mp4", ".mov", ".m4v"} else "image"
    if result["media_type"] == "image":
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                result["dimensions"] = list(im.size)
                stats = ImageStat.Stat(im.resize((64, 64)))
                result["mean_rgb"] = [round(x, 1) for x in stats.mean]
                result["visual_summary"] = (
                    f"Local image inspected: {im.width}x{im.height}; "
                    f"mean RGB {result['mean_rgb']}. Content claims are based on ad copy, not inferred from pixels."
                )
                result["visual_method"] = "Pillow_image_metadata"
        except Exception as exc:
            result["inspection_error"] = str(exc)
    if result["media_type"] == "video" and video_rows is not None and not video_rows.empty:
        v = video_rows.copy()
        v["cta_rate"] = v.apply(
            lambda x: (float(x.cta_clicks or 0) / max(float(x.playbacks_at_start or 0), 1)), axis=1
        )
        best = v.sort_values(["cta_rate", "playbacks_at_start"], ascending=False).iloc[0]
        result["best_video_segment"] = {
            "start_ms": int(best.segment_start_ms), "end_ms": int(best.segment_end_ms),
            "cta_clicks": int(best.cta_clicks or 0),
            "playbacks_at_start": int(best.playbacks_at_start or 0),
            "cta_rate": round(float(best.cta_rate), 4),
            "source_id": str(best.segment_report_id),
        }
    # Optional multimodal analysis. It is deliberately opt-in to avoid unplanned API cost.
    if os.getenv("ENABLE_VISION", "0") == "1" and os.getenv("OPENAI_API_KEY") and result["media_type"] == "image":
        try:
            from openai import OpenAI
            raw = path.read_bytes()
            mime = "image/jpeg" if suffix in {".jpg", ".jpeg"} else "image/png"
            data = base64.b64encode(raw).decode()
            client = OpenAI()
            response = client.chat.completions.create(
                model=os.getenv("OPENAI_VISION_MODEL", "gpt-4.1-mini"),
                messages=[{"role":"user","content":[
                    {"type":"text","text":"Describe only visible ad elements relevant to placement/creative testing. Separate observation from inference. Ad copy: "+(ad_copy or "")+" CTA: "+(cta or "")},
                    {"type":"image_url","image_url":{"url":f"data:{mime};base64,{data}"}}
                ]}],
                max_tokens=220
            )
            result["visual_summary"] = response.choices[0].message.content
            result["visual_method"] = "vision_language_model"
        except Exception as exc:
            result["vision_error"] = str(exc)
    return result
