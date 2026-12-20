# Web AlphaZero

Start `node server.js`, open the local page over HTTP, and select Human vs AI and AlphaZero. The 7×7 model searches 64 times per move. The 9×9 model starts with 64 searches and continues to 128 when playing white if the most-visited move has only one visit. The 11×11 model starts with 64 searches and continues to 128 if the two most-visited moves are within two visits. The 11×11 `fixed128` profile is available for evaluation.

Selecting AlphaZero starts a background download and a warm-up evaluation for the selected board size. Black plays a fixed opening move immediately. White can load while the player considers the opening. A new game on the same board can reuse the ready Worker.

## Search on all board sizes

The Worker removes moves whose blocked targets are a strict subset of another move's targets. It tries an exact win/draw/loss search for up to 180 ms when each side has at most 32 legal cells that can still block the opponent. Isolated cells count towards the final balance. Once no moves can block anything, the remaining moves can be played in any legal order.

All sizes target one second per move after initialization. The 860 ms search budget includes the proof attempt. The Worker reports the policy leader first, then updates the candidate every 16 simulations on the three smaller boards and after each elimination round on 13×13. If a WASM call stalls, the page uses the last candidate after 930 ms, falling back to the ordinary AI if necessary.

## 13×13 model

The 13×13 model averages Swing checkpoints R77–84. Up to 16 policy candidates share a budget of 128 simulations. Each round keeps the better half by policy prior and mean return. Tree selection uses PUCT.

The exported model takes the same six planes as the other sizes. Its adapter reconstructs the two legal masks and converts predicted net blocks into win probability minus loss probability. Under the site's K=2 auto-fill rule, a draw requires the mover's legal-count difference plus future net blocks to equal 2 for black or −1 for white. White starts its turn one stone behind. This gives the same winners and draws as the training rule with a one-point black handicap.

## Static assets

- `models/manifest.json` binds board size, K=2, model identity, SHA-256 and search settings to each ONNX asset.
- `worker.mjs` replays the game before each search. On 7×7 through 11×11, the lowest row-major action breaks ties in visit counts, matching the release evaluations.
- `runtime/` contains the WASM-only assets from `onnxruntime-web@1.23.2`. The Worker uses one WASM thread. Paths resolve relative to each module, so the application can be served under a project subpath. [ONNX Runtime Web deployment](https://onnxruntime.ai/docs/tutorials/web/deploy.html)

Keep the three `ort*.mjs`/`.wasm` assets at their existing relative paths. Each board size downloads only its own weights. The runtime comes from the pinned npm tarball. `LICENSE` and `ThirdPartyNotices.txt` come from the matching upstream `v1.23.2` tag.

## Export and verify

The included ONNX assets are ready to play. To rebuild the 7×7 through 11×11 models, run the following commands from the repository root with the local training environment and three trusted checkpoints. Exporting a subset preserves the other entries in the manifest. Optional fixtures stay in the local experiment directory.

```powershell
.\.venv-az\Scripts\python.exe -m pip install onnx==1.20.1
.\.venv-az\Scripts\python.exe -B -m az_web.export_models --fixtures experiments/alphazero/web-release/fixtures
node az_web/check.mjs experiments/alphazero/web-release/fixtures az_web/models 7 9 11
```

Rebuilding 13×13 requires the separate `zlc13` training package and its averaged Swing checkpoint. With the training checkout one directory above this repository, run the following commands in that Python environment.

```powershell
$env:PYTHONPATH = (Resolve-Path ..).Path
python -B -m az_web.export_models --size 13 --swing-checkpoint ../runs/best13/net.pt --fixtures experiments/alphazero/web-release/fixtures
node az_web/check.mjs experiments/alphazero/web-release/fixtures az_web/models 13
node --test server.test.js az_web/search.test.mjs
```

The check compares the six input planes, legal actions, policy logits and value predictions with PyTorch. It also checks model digests, returned move legality, and fixed and adaptive search budgets with the same WASM runtime used in the browser.
