# Rendered by .github/workflows/demo.yml: `vhs docs/demo.tape`
Output docs/demo.gif
Require uv
Set Shell bash
Set FontSize 15
Set Width 1280
Set Height 540
Set Padding 18
Set TypingSpeed 25ms
Set Theme "Catppuccin Mocha"

# onnxruntime prints a hardware-probing warning on CI runners from native code; keep it off the recording.
Hide
Type "exec 2>/dev/null && clear"
Enter
Show

Type "# one SciFact claim, end to end: hybrid retrieval -> switchyard -> llama3.2:3b, checked against the gold label"
Enter
Sleep 1s
Type `uv run ragbench ask "Macrolides protect against myocardial infarction." --llm-base-url http://localhost:8080/v1`
Sleep 500ms
Enter
Wait+Screen@180s /metered/
Sleep 1s
Type "curl -s localhost:8080/metrics | grep -E '^switchyard_(tokens|cost)'"
Sleep 500ms
Enter
Sleep 5s
