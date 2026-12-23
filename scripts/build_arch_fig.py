import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper", "figures")
ART_DIR = os.path.join(ROOT, "assets")
os.makedirs(ART_DIR, exist_ok=True)
PDFLATEX = shutil.which("pdflatex") or "/Library/TeX/texbin/pdflatex"

res = subprocess.run(
    [PDFLATEX, "-interaction=nonstopmode", "-halt-on-error", "duontk_arch_standalone.tex"],
    cwd=FIG_DIR,
    capture_output=True,
    text=True,
)
if res.returncode != 0:
    print(res.stdout[-2500:])
    sys.exit(1)

src_pdf = os.path.join(FIG_DIR, "duontk_arch_standalone.pdf")
dst_pdf = os.path.join(FIG_DIR, "fig0_duontk_architecture.pdf")
shutil.copyfile(src_pdf, dst_pdf)
shutil.copyfile(src_pdf, os.path.join(ART_DIR, "duontk_architecture.pdf"))

# Render PDF natively at 4.0x vector scale (~300 DPI Retina) using macOS Swift PDFKit!
png_out = os.path.join(FIG_DIR, "fig0_duontk_architecture.png")
swift_code = f'''
import Foundation
import PDFKit
import AppKit

let url = URL(fileURLWithPath: "{dst_pdf}")
guard let doc = PDFDocument(url: url), let page = doc.page(at: 0) else {{ exit(1) }}
let rect = page.bounds(for: .mediaBox)
let scale: CGFloat = 4.2
let w = Int(rect.width * scale)
let h = Int(rect.height * scale)

let rep = NSBitmapImageRep(
    bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .calibratedRGB, bytesPerRow: 0, bitsPerPixel: 0
)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
NSColor.white.set()
NSRect(x: 0, y: 0, width: CGFloat(w), height: CGFloat(h)).fill()
let ctx = NSGraphicsContext.current!.cgContext
ctx.scaleBy(x: scale, y: scale)
page.draw(with: .mediaBox, to: ctx)
NSGraphicsContext.restoreGraphicsState()

let data = rep.representation(using: .png, properties: [:])!
try! data.write(to: URL(fileURLWithPath: "{png_out}"))
print("Rendered crisp Quartz Retina PNG: \\(w)x\\(h) px")
'''

swift_path = "/tmp/render_pdf_retina.swift"
with open(swift_path, "w") as f:
    f.write(swift_code)

r_sw = subprocess.run(["/usr/bin/swift", swift_path], capture_output=True, text=True)
if r_sw.returncode == 0:
    print(r_sw.stdout.strip())
else:
    print("Swift fallback:", r_sw.stderr)
    subprocess.run(["sips", "-s", "format", "png", dst_pdf, "--out", png_out], check=True)

shutil.copyfile(png_out, os.path.join(ART_DIR, "duontk_architecture.png"))
print("Success! Saved crisp PDF + PNG.")
