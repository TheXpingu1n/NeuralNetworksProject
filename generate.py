import os
import zipfile
import xml.etree.ElementTree as ET

os.makedirs("cnn1_svgs", exist_ok=True)

FONT = "Times New Roman, Georgia, serif"

def txt(x, y, content, size=11, weight="normal", style="normal", fill="#1e293b", anchor="middle", transform=""):
    tf = f' transform="{transform}"' if transform else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" font-style="{style}" fill="{fill}" text-anchor="{anchor}"{tf}>'
        f'{content}</text>'
    )

def box3d(x, y, w, h, d, fill_front, fill_top, fill_side, stroke="#1e293b", sw=1.1, label_top=""):
    dx = d * 0.65
    dy = -d * 0.42
    parts = [
        f'<polygon points="{x:.1f},{y:.1f} {x+dx:.1f},{y+dy:.1f} {x+w+dx:.1f},{y+dy:.1f} {x+w:.1f},{y:.1f}" fill="{fill_top}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
        f'<polygon points="{x+w:.1f},{y:.1f} {x+w+dx:.1f},{y+dy:.1f} {x+w+dx:.1f},{y+h+dy:.1f} {x+w:.1f},{y+h:.1f}" fill="{fill_side}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill_front}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round"/>',
    ]
    if label_top:
        parts.append(txt(x + w/2 + dx/2, y + dy - 7, label_top, size=10.5, style="italic", fill="#1e293b"))
    return "\n  ".join(parts)

def make_svg(w, h, body):
    return f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e293b"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>
  <rect x="10" y="10" width="{w-20}" height="{h-20}" rx="3" fill="none" stroke="#cbd5e1" stroke-width="0.9"/>
{body}
</svg>'''

def conv_block_svg(block_num, cin, cout, in_sp, out_sp, conv_p, bn_p):
    W, H = 980, 310
    cy = 158
    total_p = conv_p + bn_p
    body = f'''
  {txt(W/2, 36, f"CNN1 — Convolution Block {block_num}", size=16, weight="bold", fill="#0f172a")}
  {txt(W/2, 54, f"Channel expansion: {cin} → {cout}  |  Spatial downsampling: {in_sp} → {out_sp}  |  Block parameters: {total_p:,}", size=10.8, style="italic", fill="#475569")}

  <rect x="160" y="76" width="660" height="168" rx="4" fill="#f8fafc" stroke="#475569" stroke-width="1.0" stroke-dasharray="5,4"/>
  <rect x="176" y="67" width="166" height="18" fill="#ffffff"/>
  {txt(182, 80, f"Conv Block {block_num} (Sequential)", size=10.5, weight="bold", fill="#1e293b", anchor="start")}

  <!-- Input tensor -->
  {box3d(52, cy-48, 22, 96, 16, "#e2e8f0", "#f1f5f9", "#cbd5e1", label_top=in_sp)}
  {txt(68, cy+68, f"{cin} × {in_sp}", size=9.8, fill="#334155")}
  {txt(68, 96, "Input", size=10.8, weight="bold", fill="#0f172a")}

  <line x1="88" y1="{cy}" x2="178" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Conv2d -->
  <rect x="184" y="{cy-38}" width="136" height="76" rx="3" fill="#dbeafe" stroke="#1e293b" stroke-width="1.15"/>
  {txt(252, cy-12, f"Conv2d({cin}, {cout})", size=11, weight="bold", fill="#0f172a")}
  {txt(252, cy+5, "kernel = 3×3, stride = 1", size=9.6, fill="#334155")}
  {txt(252, cy+20, "padding = 1, bias = True", size=9.6, fill="#334155")}
  {txt(252, cy+54, f"{conv_p:,} params", size=9.3, style="italic", fill="#64748b")}

  <line x1="320" y1="{cy}" x2="358" y2="{cy}" stroke="#1e293b" stroke-width="1.2" marker-end="url(#arrow)"/>

  <!-- BatchNorm2d -->
  <rect x="364" y="{cy-38}" width="128" height="76" rx="3" fill="#e0f2fe" stroke="#1e293b" stroke-width="1.15"/>
  {txt(428, cy-12, f"BatchNorm2d({cout})", size=10.8, weight="bold", fill="#0f172a")}
  {txt(428, cy+5, "affine γ, β normalization", size=9.4, fill="#334155")}
  {txt(428, cy+20, f"({cout} channels)", size=9.4, fill="#334155")}
  {txt(428, cy+54, f"{bn_p:,} params", size=9.3, style="italic", fill="#64748b")}

  <line x1="492" y1="{cy}" x2="530" y2="{cy}" stroke="#1e293b" stroke-width="1.2" marker-end="url(#arrow)"/>

  <!-- ReLU -->
  <rect x="536" y="{cy-32}" width="96" height="64" rx="3" fill="#ede9fe" stroke="#1e293b" stroke-width="1.15"/>
  {txt(584, cy-6, "ReLU", size=11.5, weight="bold", fill="#0f172a")}
  {txt(584, cy+10, "inplace = True", size=9.4, fill="#334155")}
  {txt(584, cy+24, "f(z) = max(0, z)", size=9.1, style="italic", fill="#475569")}
  {txt(584, cy+54, "0 params", size=9.3, style="italic", fill="#64748b")}

  <line x1="632" y1="{cy}" x2="670" y2="{cy}" stroke="#1e293b" stroke-width="1.2" marker-end="url(#arrow)"/>

  <!-- MaxPool2d -->
  <rect x="676" y="{cy-38}" width="124" height="76" rx="3" fill="#ccfbf1" stroke="#1e293b" stroke-width="1.15"/>
  {txt(738, cy-12, "MaxPool2d(2)", size=11, weight="bold", fill="#0f172a")}
  {txt(738, cy+5, "kernel = 2×2, stride = 2", size=9.5, fill="#334155")}
  {txt(738, cy+20, "halves H and W", size=9.4, fill="#334155")}
  {txt(738, cy+54, "0 params", size=9.3, style="italic", fill="#64748b")}

  <line x1="800" y1="{cy}" x2="870" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Output tensor -->
  {box3d(876, cy-36, 30, 72, 20, "#dcfce7", "#f0fdf4", "#bbf7d0", label_top=out_sp)}
  {txt(896, cy+56, f"{cout} × {out_sp}", size=9.8, fill="#334155")}
  {txt(896, 96, "Output", size=10.8, weight="bold", fill="#0f172a")}

  {txt(W/2, 276, f"Figure: Internal structure of Convolution Block {block_num} in CNN1 (total trainable parameters: {total_p:,}).", size=10.5, fill="#1e293b")}
'''
    return make_svg(W, H, body)

def gap_flatten_svg():
    W, H = 820, 290
    cy = 148
    body = f'''
  {txt(W/2, 36, "CNN1 — Global Average Pooling &amp; Flatten", size=16, weight="bold", fill="#0f172a")}
  {txt(W/2, 54, "Spatial aggregation from 256 feature maps into a 256-dimensional descriptor  |  0 trainable parameters", size=10.8, style="italic", fill="#475569")}

  <!-- Input tensor -->
  {box3d(58, cy-34, 42, 68, 22, "#dbeafe", "#eff6ff", "#bfdbfe", label_top="H/16 × W/16")}
  {txt(86, cy+56, "256 × H/16 × W/16", size=9.6, fill="#334155")}
  {txt(86, 88, "From Block 4", size=10.5, weight="bold", fill="#0f172a")}

  <line x1="120" y1="{cy}" x2="206" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- AdaptiveAvgPool2d(1) -->
  <rect x="212" y="{cy-40}" width="176" height="80" rx="3" fill="#fef3c7" stroke="#1e293b" stroke-width="1.15"/>
  {txt(300, cy-12, "AdaptiveAvgPool2d(1)", size=11, weight="bold", fill="#0f172a")}
  {txt(300, cy+6, "Mean over spatial axes (H, W)", size=9.5, fill="#334155")}
  {txt(300, cy+22, "output shape: 256 × 1 × 1", size=9.5, style="italic", fill="#475569")}

  <line x1="388" y1="{cy}" x2="454" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Flatten -->
  <rect x="460" y="{cy-34}" width="124" height="68" rx="3" fill="#fde68a" stroke="#1e293b" stroke-width="1.15"/>
  {txt(522, cy-6, "Flatten()", size=11.5, weight="bold", fill="#0f172a")}
  {txt(522, cy+12, "start_dim = 1", size=9.5, fill="#334155")}
  {txt(522, cy+25, "collapse (C, 1, 1) → C", size=9.1, style="italic", fill="#475569")}

  <line x1="584" y1="{cy}" x2="652" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- 1D vector -->
  <rect x="668" y="{cy-58}" width="32" height="116" rx="2" fill="#dcfce7" stroke="#1e293b" stroke-width="1.15"/>
  {txt(684, cy+4, "256-D vector", size=9.8, weight="bold", fill="#0f172a", transform=f"rotate(-90 684 {cy+4})")}
  {txt(684, cy+74, "shape: (B, 256)", size=9.6, fill="#334155")}
  {txt(684, 78, "Output", size=10.5, weight="bold", fill="#0f172a")}

  {txt(W/2, 260, "Figure: Spatial pooling and flattening stage preceding the fully connected classifier in CNN1.", size=10.5, fill="#1e293b")}
'''
    return make_svg(W, H, body)

def fc_block_svg():
    W, H = 860, 290
    cy = 148
    body = f'''
  {txt(W/2, 36, "CNN1 — Hidden Fully Connected Layer &amp; Regularization", size=16, weight="bold", fill="#0f172a")}
  {txt(W/2, 54, "Linear projection 256 → 128 with ReLU activation and Dropout(0.4)  |  32,896 trainable parameters", size=10.8, style="italic", fill="#475569")}

  <!-- Input vector -->
  <rect x="68" y="{cy-56}" width="32" height="112" rx="2" fill="#fef3c7" stroke="#1e293b" stroke-width="1.15"/>
  {txt(84, cy+4, "256-D", size=10, weight="bold", fill="#0f172a", transform=f"rotate(-90 84 {cy+4})")}
  {txt(84, cy+72, "(B, 256)", size=9.6, fill="#334155")}
  {txt(84, 78, "Input", size=10.5, weight="bold", fill="#0f172a")}

  <line x1="100" y1="{cy}" x2="174" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Linear(256, 128) -->
  <rect x="180" y="{cy-40}" width="160" height="80" rx="3" fill="#e0e7ff" stroke="#1e293b" stroke-width="1.15"/>
  {txt(260, cy-12, "Linear(256, 128)", size=11.2, weight="bold", fill="#0f172a")}
  {txt(260, cy+5, "W: 128 × 256  (32,768)", size=9.5, fill="#334155")}
  {txt(260, cy+20, "b: 128  (bias = True)", size=9.5, fill="#334155")}
  {txt(260, cy+56, "32,896 params", size=9.3, style="italic", fill="#64748b")}

  <line x1="340" y1="{cy}" x2="394" y2="{cy}" stroke="#1e293b" stroke-width="1.2" marker-end="url(#arrow)"/>

  <!-- ReLU -->
  <rect x="400" y="{cy-32}" width="108" height="64" rx="3" fill="#ede9fe" stroke="#1e293b" stroke-width="1.15"/>
  {txt(454, cy-6, "ReLU", size=11.5, weight="bold", fill="#0f172a")}
  {txt(454, cy+10, "inplace = True", size=9.4, fill="#334155")}
  {txt(454, cy+24, "f(z) = max(0, z)", size=9.1, style="italic", fill="#475569")}
  {txt(454, cy+56, "0 params", size=9.3, style="italic", fill="#64748b")}

  <line x1="508" y1="{cy}" x2="562" y2="{cy}" stroke="#1e293b" stroke-width="1.2" marker-end="url(#arrow)"/>

  <!-- Dropout(0.4) -->
  <rect x="568" y="{cy-36}" width="128" height="72" rx="3" fill="#ffe4e6" stroke="#1e293b" stroke-width="1.15" stroke-dasharray="4,2"/>
  {txt(632, cy-10, "Dropout(p = 0.4)", size=10.8, weight="bold", fill="#0f172a")}
  {txt(632, cy+6, "randomly zeroes 40%", size=9.4, fill="#334155")}
  {txt(632, cy+20, "(active in train only)", size=9.2, style="italic", fill="#64748b")}
  {txt(632, cy+56, "0 params", size=9.3, style="italic", fill="#64748b")}

  <line x1="696" y1="{cy}" x2="754" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Output vector -->
  <rect x="762" y="{cy-44}" width="32" height="88" rx="2" fill="#dcfce7" stroke="#1e293b" stroke-width="1.15"/>
  {txt(778, cy+4, "128-D", size=10, weight="bold", fill="#0f172a", transform=f"rotate(-90 778 {cy+4})")}
  {txt(778, cy+60, "(B, 128)", size=9.6, fill="#334155")}
  {txt(778, 88, "Output", size=10.5, weight="bold", fill="#0f172a")}

  {txt(W/2, 260, "Figure: Hidden fully connected projection, non-linearity, and dropout regularization in CNN1.", size=10.5, fill="#1e293b")}
'''
    return make_svg(W, H, body)

def output_head_svg():
    W, H = 760, 280
    cy = 144
    body = f'''
  {txt(W/2, 36, "CNN1 — Classification Output Head", size=16, weight="bold", fill="#0f172a")}
  {txt(W/2, 54, "Final linear layer producing unnormalized class logits (num_classes = 11)  |  1,419 trainable parameters", size=10.8, style="italic", fill="#475569")}

  <!-- Input vector -->
  <rect x="92" y="{cy-46}" width="34" height="92" rx="2" fill="#e0e7ff" stroke="#1e293b" stroke-width="1.15"/>
  {txt(109, cy+4, "128-D", size=10, weight="bold", fill="#0f172a", transform=f"rotate(-90 109 {cy+4})")}
  {txt(109, cy+62, "(B, 128)", size=9.6, fill="#334155")}
  {txt(109, 82, "From FC1", size=10.5, weight="bold", fill="#0f172a")}

  <line x1="126" y1="{cy}" x2="236" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Linear(128, 11) -->
  <rect x="242" y="{cy-42}" width="210" height="84" rx="3" fill="#dcfce7" stroke="#1e293b" stroke-width="1.2"/>
  {txt(347, cy-14, "Linear(128, num_classes)", size=11.5, weight="bold", fill="#0f172a")}
  {txt(347, cy+4, "W: 11 × 128  (1,408 params)", size=9.6, fill="#334155")}
  {txt(347, cy+20, "b: 11  (bias = True)", size=9.6, fill="#334155")}
  {txt(347, cy+58, "1,419 total params (K = 11)", size=9.3, style="italic", fill="#64748b")}

  <line x1="452" y1="{cy}" x2="554" y2="{cy}" stroke="#1e293b" stroke-width="1.25" marker-end="url(#arrow)"/>

  <!-- Output logits -->
  <rect x="562" y="{cy-38}" width="92" height="76" rx="3" fill="#f0fdf4" stroke="#1e293b" stroke-width="1.2"/>
  {txt(608, cy-10, "Logits z", size=11.5, weight="bold", fill="#0f172a")}
  {txt(608, cy+8, "shape: (B, 11)", size=9.8, fill="#334155")}
  {txt(608, cy+24, "→ CrossEntropy / Softmax", size=8.4, style="italic", fill="#475569")}
  {txt(608, 88, "Output", size=10.5, weight="bold", fill="#0f172a")}

  {txt(W/2, 250, "Figure: Final classification layer of CNN1 mapping 128-D features to K = 11 raw class logits.", size=10.5, fill="#1e293b")}
'''
    return make_svg(W, H, body)

files = {
    "01_conv_block_1.svg": conv_block_svg(1, 3, 32, "H×W", "H/2×W/2", 896, 64),
    "02_conv_block_2.svg": conv_block_svg(2, 32, 64, "H/2×W/2", "H/4×W/4", 18496, 128),
    "03_conv_block_3.svg": conv_block_svg(3, 64, 128, "H/4×W/4", "H/8×W/8", 73856, 256),
    "04_conv_block_4.svg": conv_block_svg(4, 128, 256, "H/8×W/8", "H/16×W/16", 295168, 512),
    "05_global_avg_pool_flatten.svg": gap_flatten_svg(),
    "06_fc_block_dropout.svg": fc_block_svg(),
    "07_output_head.svg": output_head_svg(),
}

for fname, content in files.items():
    ET.fromstring(content)
    with open(os.path.join("cnn1_svgs", fname), "w", encoding="utf-8") as f:
        f.write(content)

zip_path = "cnn1_components_svgs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(files.keys()):
        zf.write(os.path.join("cnn1_svgs", fname), arcname=fname)

print(f"Created {len(files)} validated SVGs and bundled into {zip_path}")

