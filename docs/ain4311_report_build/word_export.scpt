on run argv
	set docPath to item 1 of argv
	set pdfPath to item 2 of argv
	tell application "Microsoft Word"
		open (POSIX file docPath)
		delay 2
		set d to active document
		repeat 3 times
			update table of contents 1 of d
			update table of figures 1 of d
			update table of figures 2 of d
			delay 1
		end repeat
		save as d file name pdfPath file format format PDF
		save d
		close d saving no
	end tell
	return "done"
end run
