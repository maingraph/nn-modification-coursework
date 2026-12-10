on run argv
	set inPath to item 1 of argv
	set pdfPath to item 2 of argv
	set docName to item 3 of argv
	tell application "Microsoft Word"
		open file name inPath
		set d to active document
		if (name of d) does not contain "12" then error "wrong document: " & (name of d)
		try
			update (table of contents 1 of d)
		on error errMsg
			log "toc: " & errMsg
		end try
		save d
		save as d file name pdfPath file format format PDF
		close d saving no
	end tell
end run
