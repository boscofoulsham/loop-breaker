# VHS script for the README GIF: https://github.com/charmbracelet/vhs
# Run from the repo root after `pip install -e .`:   vhs demo.tape
Output demo.gif

Set Shell "bash"
Set FontSize 15
Set Width 1280
Set Height 760
Set Padding 20
Set TypingSpeed 40ms

Type "loop-breaker demo"
Sleep 500ms
Enter
Sleep 4s

Type "clear"
Enter
Type "loop-breaker replay tests/fixtures/claude_stream.jsonl"
Sleep 500ms
Enter
Sleep 6s
