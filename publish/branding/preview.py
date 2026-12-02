"""Phone-friendly JPG previews of the channel art: avatars as circles at full size and at the 98 px YouTube renders,
and each banner with the 1544x423 safe area (what phones show) outlined.

  "C:/Users/user/Desktop/dev/youtube generator/voice/.venv-voxcpm/Scripts/python.exe" publish/branding/preview.py <png dir> <out dir>
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

src, out = Path(sys.argv[1]), Path(sys.argv[2])
BG = (13, 13, 13)


def circle(img, size):
    im = img.convert("RGB").resize((size, size), Image.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
    tile = Image.new("RGB", (size, size), (40, 40, 40))
    tile.paste(im, (0, 0), mask)
    return tile


names = ["AvatarGrid", "AvatarRay", "AvatarMono"]
avs = [Image.open(next(src.glob(f"{n}_*.png"))) for n in names]
sheet = Image.new("RGB", (3 * 420 + 40, 420 + 160), (40, 40, 40))
for i, a in enumerate(avs):
    x = 20 + i * 420
    sheet.paste(circle(a, 400), (x, 20))
    sheet.paste(circle(a, 98), (x + 150, 440))      # actual on-page size
    ImageDraw.Draw(sheet).text((x, 445), f"{'ABC'[i]}", fill=(220, 220, 220))
sheet.save(out / "avatars_preview.jpg", quality=92)

for n in ["BannerMotifs", "BannerRay"]:
    b = Image.open(next(src.glob(f"{n}_*.png"))).convert("RGB")
    w, h = b.size
    sw, sh = round(1544 * w / 2560), round(423 * h / 1440)
    d = ImageDraw.Draw(b)
    d.rectangle(((w - sw) // 2, (h - sh) // 2, (w + sw) // 2, (h + sh) // 2), outline=(0, 200, 255), width=4)
    b.resize((1280, 720), Image.LANCZOS).save(out / f"{n}_preview.jpg", quality=92)
print("ok", out)
