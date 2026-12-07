on run arguments
    set sourcePath to item 1 of arguments
    set outputPath to item 2 of arguments
    tell application "Microsoft PowerPoint"
        open POSIX file sourcePath
        set sourcePresentation to active presentation
        set measurements to ""
        repeat with shapeName in {"Google Shape;90;p13", "Google Shape;94;p13", "Google Shape;95;p13", "Google Shape;99;p13", "Google Shape;101;p13", "Google Shape;112;p13", "Google Shape;113;p13", "Google Shape;116;p13", "Google Shape;118;p13", "Google Shape;120;p13"}
            set targetShape to shape (contents of shapeName) of slide 1 of sourcePresentation
            set targetRange to text range of text frame of targetShape
            set measurements to measurements & (contents of shapeName) & tab & (left position of targetShape) & tab & (top of targetShape) & tab & (width of targetShape) & tab & (height of targetShape) & tab & (left bounds of targetRange) & tab & (top bounds of targetRange) & tab & (bounds width of targetRange) & tab & (bounds height of targetRange) & linefeed
        end repeat
        save sourcePresentation in POSIX file outputPath as save as PDF
        close sourcePresentation saving no
        return measurements
    end tell
end run
