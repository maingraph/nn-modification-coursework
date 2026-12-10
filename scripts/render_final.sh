#!/bin/bash
# Финальная сборка через Microsoft Word: DOCX → Word (обновить оглавление, сохранить) → замена шрифтов темы → PDF.
# Запуск из корня проекта: scripts/render_final.sh [страниц]
set -e
N="4к12грБуйневичАА_Курсовая_работа"
PAGES=${1:-44}
D=~/Library/Containers/com.microsoft.Word/Data/Documents/nnc
mkdir -p "$D"
.venv/bin/python scripts/build_doc.py --pages "$PAGES" 2>&1 | grep -E "saved|WARN|Error" || true
# уникальное имя: Word (AppleScript close не работает) держит прошлые копии открытыми и иначе отдаёт старую версию
T="k12_$(date +%H%M%S)"
cp "build/$N.docx" "$D/$T.docx"
osascript scripts/render_word.applescript "$D/$T.docx" "$D/$T.pdf" "$T" 2>/dev/null || true
python3 scripts/fix_theme_fonts.py "$D/$T.docx"
cp "$D/$T.docx" "$D/${T}e.docx"
osascript scripts/export_pdf_word.applescript "$D/${T}e.docx" "$D/${T}e.pdf" 2>/dev/null || true
cp "$D/$T.docx" "build/$N.docx"; cp "$D/${T}e.pdf" "build/$N.pdf"
pdfinfo "build/$N.pdf" | grep Pages
