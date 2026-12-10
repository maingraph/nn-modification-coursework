#!/bin/bash
# Сборка DOCX и PDF (LibreOffice, с обновлением оглавления). Запуск из корня проекта.
set -e
N="4к12грБуйневичАА_Курсовая_работа"
PAGES=${1:-??}
.venv/bin/python scripts/build_doc.py --pages "$PAGES" 2>&1 | grep -E "saved|WARN|Error" || true
cp "build/$N.docx" /tmp/kurs.docx; rm -f /tmp/kurs.pdf
/Applications/LibreOffice.app/Contents/MacOS/soffice --headless --invisible -env:UserInstallation=file:///tmp/lo_kurs_profile 'macro:///Standard.Module1.Convert("/tmp/kurs.docx","/tmp/kurs.pdf")' 2>/dev/null
cp /tmp/kurs.pdf "build/$N.pdf"
pdfinfo "build/$N.pdf" | grep Pages
