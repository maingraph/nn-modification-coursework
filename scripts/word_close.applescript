on run argv
	set docName to item 1 of argv
	tell application "Microsoft Word"
		repeat with dd in (get documents)
			if name of dd is docName then close dd saving no
		end repeat
	end tell
end run
