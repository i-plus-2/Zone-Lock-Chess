import { replayMoves } from "../mcts/chess-engine.js";
import { createEvaluator } from "./inference.mjs";
import { chooseMove } from "./search.mjs?v=timed";

const manifestUrl = new URL("./models/manifest.json", import.meta.url);
let manifest;
let loadedModel;
let evaluate;

async function loadModel(size) {
    if (!manifest) {
        const response = await fetch(manifestUrl, { cache: "no-cache" });
        if (!response.ok) throw new Error(`模型清单加载失败（HTTP ${response.status}）`);
        manifest = await response.json();
    }
    if (manifest.formatVersion !== 1 || manifest.threshold !== 2) throw new Error("模型规则版本不匹配");
    const model = manifest.models[size];
    if (!model || model.boardSize !== size) throw new Error(`当前没有 ${size}×${size} 模型`);
    if (loadedModel !== model.id) {
        const evaluator = await createEvaluator(new URL(model.path, manifestUrl).href);
        await evaluator(replayMoves(size, []));
        evaluate = evaluator;
        loadedModel = model.id;
    }
    return model;
}

self.onmessage = async ({ data: message }) => {
    if (message?.type !== "choose" && message?.type !== "prepare") return;
    const { requestId, gameId, boardSize, moves, aiColor, profile } = message;
    try {
        if (message.type === "prepare") {
            await loadModel(boardSize);
            self.postMessage({ type: "ready", requestId, gameId });
            return;
        }
        const env = replayMoves(boardSize, moves);
        if (env.currentPlayer !== aiColor || env.gameOver) throw new Error("当前局面不可搜索");
        const model = await loadModel(boardSize);
        const settings = model.search[profile];
        if (!settings) throw new Error("当前棋盘不支持此搜索档位");
        const report = move => self.postMessage({ type: "candidate", requestId, gameId, ...move });
        const result = await chooseMove(env, evaluate, settings, model.cPuct, report);
        self.postMessage({ type: "result", requestId, gameId, ...result });
    } catch (error) {
        self.postMessage({ type: "error", requestId, gameId, error: error.message });
    }
};
