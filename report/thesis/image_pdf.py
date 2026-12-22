"""Turn a PDF into a PDF of page images (no selectable text), for publication.

Usage: python report/thesis/image_pdf.py in.pdf out.pdf [dpi] [title]"""
import glob
import io
import os
import subprocess
import sys
import tempfile

import img2pdf
import pikepdf


def main(src, dst, dpi=140, title=None):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-r", str(dpi), "-jpeg", "-jpegopt", "quality=72", src, os.path.join(tmp, "p")],
                       check=True)
        pages = sorted(glob.glob(os.path.join(tmp, "p-*.jpg")))
        a4 = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
        pdf = pikepdf.open(io.BytesIO(img2pdf.convert(pages, layout_fun=img2pdf.get_layout_fun(a4))))
    info = pikepdf.open(src).docinfo
    pdf.docinfo["/Title"] = title or str(info.get("/Title", ""))
    pdf.docinfo["/Author"] = "Mahdi Asqarian"
    for k in ("/Producer", "/Creator"):
        if k in pdf.docinfo:
            del pdf.docinfo[k]
    pdf.save(dst, linearize=True)
    print(dst, len(pages), "pages", round(os.path.getsize(dst) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 140,
         sys.argv[4] if len(sys.argv) > 4 else None)
