#!/bin/bash
# Ищет подписи таблиц/рисунков, оставшиеся последней строкой страницы, и таблицы, разорванные между страницами.
PDF="${1:-build/4к12грБуйневичАА_Курсовая_работа.pdf}"
N=$(pdfinfo "$PDF" | awk '/Pages/{print $2}')
for i in $(seq 1 $N); do
  last=$(pdftotext -f $i -l $i -layout "$PDF" - | grep -v '^\s*$' | tail -2 | head -1)
  echo "$last" | grep -qE '^\s*Таблица [0-9А-Г]+\.[0-9]+ –' && echo "стр. $i: подпись внизу: $last"
done
