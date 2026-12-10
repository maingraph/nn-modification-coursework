"""Обновить оглавление и сохранить PDF через LibreOffice (UNO). Запуск bundled python LibreOffice."""
import sys, time, subprocess, os
import uno
from com.sun.star.beans import PropertyValue

src, pdf = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
docx_out = sys.argv[3] if len(sys.argv) > 3 else None
port = 2003
proc = subprocess.Popen(["/Applications/LibreOffice.app/Contents/MacOS/soffice", "--headless", "--invisible",
                         "--norestore", f"-env:UserInstallation=file:///tmp/lo_kurs_profile",
                         f"--accept=socket,host=localhost,port={port};urp;"])
ctx = None
for _ in range(60):
    try:
        local = uno.getComponentContext()
        resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
        ctx = resolver.resolve(f"uno:socket,host=localhost,port={port};urp;StarOffice.ComponentContext")
        break
    except Exception:
        time.sleep(1)
smgr = ctx.ServiceManager
desktop = smgr.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)

def P(n, v):
    p = PropertyValue(); p.Name = n; p.Value = v; return p

doc = desktop.loadComponentFromURL(uno.systemPathToFileUrl(src), "_blank", 0, (P("Hidden", True),))
for _ in range(2):
    idx = doc.getDocumentIndexes()
    for i in range(idx.getCount()):
        idx.getByIndex(i).update()
    doc.refresh()
doc.storeToURL(uno.systemPathToFileUrl(pdf), (P("FilterName", "writer_pdf_Export"),))
if docx_out:
    doc.storeToURL(uno.systemPathToFileUrl(os.path.abspath(docx_out)), (P("FilterName", "MS Word 2007 XML"),))
doc.close(True)
try:
    desktop.terminate()
except Exception:
    pass
proc.wait(timeout=30)
print("ok", pdf)
