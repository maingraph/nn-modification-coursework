on run argv
	set inPath to item 1 of argv
	set pdfPath to item 2 of argv
	tell application "Microsoft Word"
		open file name inPath
		set d to active document
		save as d file name pdfPath file format format PDF
		close d saving no
	end tell
end run
