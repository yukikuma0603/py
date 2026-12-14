import os
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont


@st.cache_resource
def load_chinese_font(size: int = 18):
  """自動尋找常見系統中文字型（支援 Windows / macOS / Linux）"""
  candidate_fonts = [
      "C:/Windows/Fonts/msjh.ttc",
      "C:/Windows/Fonts/kaiu.ttf",
      "/System/Library/Fonts/PingFang.ttc",
      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
      "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
  ]
  for font_path in candidate_fonts:
    if os.path.exists(font_path):
      try:
        return ImageFont.truetype(font_path, size)
      except Exception:
        pass
  return ImageFont.load_default()


def draw_boxes_with_chinese_labels(image_rgb: np.ndarray, detections: list):
  """
    使用 PIL 繪製邊界框與支援繁體中文的標籤
    detections: [{"box": (x0, y0, x1, y1), "label": str, "color": (r, g, b)}, ...]
    """
  pil_img = Image.fromarray(image_rgb)
  draw = ImageDraw.Draw(pil_img)
  font = load_chinese_font(size=18)

  for det in detections:
    x0, y0, x1, y1 = det["box"]
    label_text = det["label"]
    color = det.get("color", (18, 127, 15))

    draw.rectangle([x0, y0, x1, y1], outline=color, width=3)

    text_bbox = draw.textbbox((0, 0), label_text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]

    bg_top = max(0, y0 - text_h - 8)
    bg_bottom = max(text_h + 8, y0)
    draw.rectangle([x0, bg_top, x0 + text_w + 10, bg_bottom], fill=color)
    draw.text((x0 + 5, bg_top + 2), label_text, fill=(255, 255, 255), font=font)

  return np.array(pil_img)
