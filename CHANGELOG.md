# Changelog

## 0.1.1

- **Fix:** the serve-time guard now validates each call against the original schemas of the tools
  the model was shown. Before, it used the trimmed schemas from the prompt, so constraints that
  trimming drops (a `pattern` next to a `format`, very long patterns in large tools) were not
  checked. Tools cut from the prompt are still never valid choices. Thanks to John6666 for the report.
- `python -m src.evals.score --tools catalog.json` scores against original schemas the same way.
- Re-scoring every published result against the original schemas changed no numbers.

## 0.1.0

- First release: the `mcp_dispatch` package, merged weights and LoRA adapter, the public test set.
