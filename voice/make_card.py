"""Build a 1280x720 text card PNG for audio previews (phones can't open bare wav/mp3)."""
import sys
from PIL import Image, ImageDraw, ImageFont

out, title, *lines = sys.argv[1:]
img = Image.new("RGB", (1280, 720), "#0d0d0d")
d = ImageDraw.Draw(img)
big = ImageFont.truetype("C:/Windows/Fonts/msjhbd.ttc", 44)
small = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 30)
d.text((70, 60), title, font=big, fill="#ffd23f")
y = 170
for line in lines:
    # wrap at 34 full-width characters
    while line:
        d.text((70, y), line[:34], font=small, fill="#e8e8e8")
        line = line[34:]
        y += 46
    y += 24
img.save(out)
