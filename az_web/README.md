# Web AlphaZero

Start `node server.js`, open the local page over HTTP, and select Human vs AI and AlphaZero. The 7×7 model searches 64 times per move. The 9×9 model starts with 64 searches and continues to 128 when playing white if the most-visited move has only one visit. The 11×11 model starts with 64 searches and continues to 128 if the two most-visited moves are within two visits. The 11×11 `fixed128` profile is available for evaluation.

## Static assets

- `models/manifest.json` binds board size, K=2, model identity, SHA-256 and search settings to each ONNX asset.
- `worker.mjs` replays moves with the training rules, then runs policy/value inference and fresh-tree PUCT. The lowest row-major action breaks ties in visit counts, matching the release evaluations.
- `runtime/` contains the WASM-only assets from `onnxruntime-web@1.23.2`. The Worker uses one WASM thread. Paths resolve relative to each module, so the application can be served under a project subpath. [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html)

The runtime is loaded on the first AlphaZero turn. Keep the three `ort*.mjs`/`.wasm` assets at their existing relative paths. Each board size downloads only its own weights. The runtime comes from the pinned npm tarball. `LICENSE` and `ThirdPartyNotices.txt` come from the matching upstream `v1.23.2` tag.

## Export and verify

From the repository root with the local training environment, run the following commands. The exporter reads the three trusted release checkpoints and writes only inference models and their manifest. The optional fixtures stay in the local experiment directory.

```powershell
.\.venv-az\Scripts\python.exe -m pip install onnx==1.20.1
.\.venv-az\Scripts\python.exe -B -m az_web.export_models --fixtures experiments/alphazero/web-release/fixtures
node az_web/check.mjs experiments/alphazero/web-release/fixtures
```

The check compares the six input planes, legal actions, policy logits and value predictions with PyTorch. It also checks model digests, returned move legality, and fixed and adaptive search budgets with the same WASM runtime used in the browser.
