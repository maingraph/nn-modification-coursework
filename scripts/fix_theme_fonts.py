"""После сохранения в Word: заменить ссылки на шрифты темы (Aptos/Calibri) в тексте на Times New Roman."""
import re, sys, zipfile, shutil, os
src = sys.argv[1]
tmp = src + ".tmp"
TNR = 'w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"'
with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        data = zin.read(it.filename)
        if it.filename == "word/document.xml":
            x = data.decode("utf-8")
            n0 = len(re.findall(r'<w:rFonts [^>]*Theme=', x))
            x = re.sub(r'<w:rFonts [^>]*Theme=[^>]*/>', f'<w:rFonts {TNR}/>', x)
            x = re.sub(r'(<w:pStyle w:val="TOC\d"/>.*?<w:sz w:val=")24("/><w:szCs w:val=")24', r'\g<1>28\g<2>28', x)
            print("theme fonts replaced:", n0)
            data = x.encode("utf-8")
        if it.filename == "word/settings.xml":
            # оглавление уже обновлено в Word — убрать запрос «обновить поля?» при открытии у преподавателя
            data = re.sub(rb'<w:updateFields [^>]*/>', b'', data)
        if it.filename.startswith("word/theme/"):
            data = re.sub(rb'<a:latin typeface="[^"]*"', b'<a:latin typeface="Times New Roman"', data)
        zout.writestr(it, data)
shutil.move(tmp, src)
