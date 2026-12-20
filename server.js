const http = require("http");
const fs = require("fs");
const path = require("path");
const { BOARD_SIZES, DEFAULT_BOARD_SIZE, isLegalMove, replayMoves } = require("./rules.js");

const DEFAULT_PORT = 3000;
const ROOM_CODE_LENGTH = 6;

const { randomInt, randomUUID, randomBytes } = require("node:crypto");
const { isIP } = require("node:net");
const { pipeline } = require("node:stream/promises");

function generateRoomCode() {
    const CHARS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
    let code = "";
    for (let i = 0; i < ROOM_CODE_LENGTH; i++) {
        code += CHARS[randomInt(CHARS.length)];
    }
    return code;
}

function createBoard(size) {
    const board = [];
    for (let row = 0; row < size; row++) {
        board[row] = new Array(size).fill(0);
    }
    return board;
}

function createRoom(rooms, boardSize, now) {
    let code = generateRoomCode();
    while (rooms.has(code)) {
        code = generateRoomCode();
    }

    const room = {
        active: now,
        code,
        boardSize,
        players: [],
        hostId: null,
        board: createBoard(boardSize),
        currentPlayer: 1,
        gameOver: false,
        winner: null,
        moveHistory: [],
        rematchVotes: new Set(),
        pendingBoardSize: null,
        boardSizeVotes: new Set(),
        boardSizeProposalBy: null,
        pendingRestart: false,
        restartVotes: new Set(),
        restartProposalBy: null,
        pendingUndo: false,
        undoVotes: new Set(),
        undoProposalBy: null,
        phase: "waiting"
    };

    rooms.set(code, room);
    return room;
}

function resetRoom(room) {
    room.board = createBoard(room.boardSize);
    room.currentPlayer = 1;
    room.gameOver = false;
    room.winner = null;
    room.moveHistory = [];
    room.rematchVotes.clear();
    room.pendingBoardSize = null;
    room.boardSizeVotes.clear();
    room.boardSizeProposalBy = null;
    room.pendingRestart = false;
    room.restartVotes.clear();
    room.restartProposalBy = null;
    room.pendingUndo = false;
    room.undoVotes.clear();
    room.undoProposalBy = null;

    // ==================== 重置颜色选择阶段 ====================
    room.phase = "color_selection";
    room.players.forEach((p) => {
        p.color = null;
        p.selectedColor = null;
    });
}

function undoLastMove(room) {
    if (room.moveHistory.length === 0) return;

    room.rematchVotes.clear();
    room.moveHistory.pop();
    const position = replayMoves(room.boardSize, room.moveHistory);
    room.board = position.board;
    room.currentPlayer = position.currentPlayer;
    room.gameOver = position.gameOver;
    room.winner = position.winner;
}

function getRoomState(room, playerId) {
    const player = room.players.find((entry) => entry.id === playerId);

    return {
        code: room.code,
        boardSize: room.boardSize,
        board: room.board,
        currentPlayer: room.currentPlayer,
        gameOver: room.gameOver,
        winner: room.winner,
        moveHistory: room.moveHistory,
        players: room.players.map((entry) => ({
            id: entry.id,
            color: entry.color,
            selectedColor: entry.selectedColor
        })),
        hostId: room.hostId,
        myColor: player ? player.color : null,
        status: room.phase,
        phase: room.phase,
        rematchVotes: Array.from(room.rematchVotes),
        pendingBoardSize: room.pendingBoardSize,
        boardSizeVotes: Array.from(room.boardSizeVotes),
        boardSizeProposalBy: room.boardSizeProposalBy,
        pendingRestart: room.pendingRestart,
        restartVotes: Array.from(room.restartVotes),
        restartProposalBy: room.restartProposalBy,
        pendingUndo: room.pendingUndo,
        undoVotes: Array.from(room.undoVotes),
        undoProposalBy: room.undoProposalBy
    };
}

class RequestError extends Error {
    constructor(status, message) {
        super(message);
        this.status = status;
    }
}

function check(condition, status = 400, message = "请求参数错误") {
    if (!condition) throw new RequestError(status, message);
}

function negotiate(room, player, route, body) {
    const [pending, owner, votes] = {
        "/restart": ["pendingRestart", "restartProposalBy", "restartVotes"],
        "/undo": ["pendingUndo", "undoProposalBy", "undoVotes"],
        "/change-board-size": ["pendingBoardSize", "boardSizeProposalBy", "boardSizeVotes"]
    }[route];
    const resize = route === "/change-board-size";
    if (resize) check(BOARD_SIZES.includes(body.boardSize));
    if (body.action === "propose") {
        check(!room[pending], 409, "已有待处理的提议");
        if (route === "/undo") {
            check(room.moveHistory.at(-1)?.player === player.color && player.color !== null,
                403, "只有最后落子的一方可以发起悔棋");
        }
        room[pending] = resize ? body.boardSize : true;
        room[owner] = player.id;
        room[votes].add(player.id);
        return;
    }
    check(["approve", "reject"].includes(body.action));
    check(room[pending] && (!resize || room[pending] === body.boardSize), 409, "提议已失效");
    if (body.action === "approve") {
        check(room[owner] !== player.id, 403, "不能批准自己的提议");
        if (route === "/undo") undoLastMove(room);
        else {
            if (resize) room.boardSize = room.pendingBoardSize;
            resetRoom(room);
            return;
        }
    }
    room[pending] = resize ? null : false;
    room[owner] = null;
    room[votes].clear();
}

function play(room, player, route, body) {
    const { color, row, col } = body;
    check(room.players.length === 2, 409, "请等待对手加入");
    switch (route) {
        case "/choose-color":
            check(room.phase === "color_selection" && [1, 2].includes(color));
            check(!room.players.some(p => p !== player && p.selectedColor === color),
                409, "该颜色已被对方选择");
            player.selectedColor = color;
            if (room.players.every(p => p.selectedColor !== null)) {
                for (const p of room.players) p.color = p.selectedColor;
                room.phase = "playing";
            }
            break;
        case "/move":
            check(room.phase === "playing" && !room.gameOver && room.currentPlayer === player.color,
                409, "当前不能落子");
            check(Number.isInteger(row) && Number.isInteger(col) && isLegalMove(room.board, row, col, player.color),
                400, "非法落子");
            room.moveHistory.push({ row, col, player: player.color });
            Object.assign(room, replayMoves(room.boardSize, room.moveHistory));
            // 下一手会使针对上一手的悔棋提议失效。
            room.pendingUndo = false;
            room.undoProposalBy = null;
            room.undoVotes.clear();
            break;
        case "/rematch":
            check(room.gameOver, 409, "对局尚未结束");
            room.rematchVotes.add(player.id);
            if (room.rematchVotes.size === 2) resetRoom(room);
            break;
        case "/cancel-board-size-change":
            check(room.boardSizeProposalBy === player.id, 403, "只能撤销自己的提议");
            negotiate(room, player, "/change-board-size", { action: "reject", boardSize: room.pendingBoardSize });
            break;
        default:
            negotiate(room, player, route, body);
    }
}

const routes = new Set(["/create-room", "/join-room", "/move", "/rematch", "/choose-color",
    "/restart", "/undo", "/change-board-size", "/cancel-board-size-change", "/leave-room"]);

function handleGame(rooms, route, body, authorization, now) {
    if (route === "/create-room") {
        const size = body.boardSize === undefined ? DEFAULT_BOARD_SIZE : body.boardSize;
        check(BOARD_SIZES.includes(size), 400, "非法棋盘大小");
        check(rooms.size < 500, 503, "房间已达上限");
        const room = createRoom(rooms, size, now);
        return { code: room.code, boardSize: size };
    }

    check(typeof body.code === "string" && /^[A-HJ-NP-Z2-9]{6}$/i.test(body.code));
    const room = rooms.get(body.code.toUpperCase());
    check(room, 404, "房间不存在");
    if (route === "/join-room") {
        check(room.players.length < 2, 403, "房间已满");
        const player = { id: randomUUID(), token: randomBytes(32).toString("hex"),
            color: null, selectedColor: null, seen: now };
        room.players.push(player);
        if (room.players.length === 1) room.hostId = player.id;
        else room.phase = "color_selection";
        room.active = now;
        return { playerId: player.id, playerToken: player.token, color: null,
            boardSize: room.boardSize, phase: room.phase };
    }

    const player = room.players.find(p => authorization === "Bearer " + p.token);
    check(player && (route === "/room-state" || body.playerId === player.id), 403, "未授权");
    player.seen = now;
    if (route === "/room-state") return getRoomState(room, player.id);
    if (route === "/leave-room") {
        if (room.hostId === player.id) rooms.delete(room.code);
        else {
            room.players = room.players.filter(p => p !== player);
            resetRoom(room);
            room.phase = "waiting";
            room.active = now;
        }
        return { success: true };
    }
    play(room, player, route, body);
    room.active = now;
    return { success: true, state: getRoomState(room, player.id) };
}

// 仅发布页面及其运行时依赖。请求路径不参与文件系统路径拼接。
const assets = new Map([
    "index.html", "script.js", "rules.js", "style.css", "mcts/chess-engine.js",
    "alphazero/vendor/chess-engine.mjs", "az_web/worker.mjs", "az_web/inference.mjs",
    "az_web/search.mjs", "az_web/endgame.mjs", "az_web/models/manifest.json", "az_web/runtime/ort.wasm.min.mjs",
    "az_web/runtime/ort-wasm-simd-threaded.mjs", "az_web/runtime/ort-wasm-simd-threaded.wasm",
    "az_web/runtime/LICENSE", "az_web/runtime/ThirdPartyNotices.txt",
    ...Object.values(require("./az_web/models/manifest.json").models).map(model => {
        if (!/^[\w-]+\.onnx$/.test(model.path)) throw new Error("Invalid model path");
        return "az_web/models/" + model.path;
    })
].map(file => ["/" + file, path.join(__dirname, file)]));
assets.set("/", assets.get("/index.html"));

const mime = {
    ".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript",
    ".mjs": "text/javascript", ".json": "application/json", ".wasm": "application/wasm"
};

function json(res, status, value) {
    res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" });
    res.end(JSON.stringify(value));
}

async function readBody(req) {
    check(/^application\/json(?:\s*;.*)?$/i.test(req.headers["content-type"]), 415, "需要 JSON");
    const chunks = [];
    let bytes = 0;
    for await (const chunk of req.iterator({ destroyOnReturn: false })) {
        bytes += chunk.length;
        check(bytes <= 8192, 413, "请求过大");
        chunks.push(chunk);
    }
    let body;
    try {
        body = JSON.parse(Buffer.concat(chunks).toString());
    } catch {
        throw new RequestError(400, "JSON 格式错误");
    }
    check(body && typeof body === "object" && !Array.isArray(body));
    return body;
}

const minute = 60_000;
function createServer({ clock = Date.now, origin = process.env.PUBLIC_ORIGIN, proxy = false } = {}) {
    if (origin && (!/^https?:\/\//.test(origin) || new URL(origin).origin !== origin)) {
        throw new Error("PUBLIC_ORIGIN 应为完整来源，不含路径");
    }
    const rooms = new Map();
    const clients = new Map();

    function cleanup() {
        const now = clock();
        for (const [code, room] of rooms) {
            const ttl = [5, 15, 60][room.players.length] * minute;
            const disconnected = room.players.length && room.players.every(p => now - p.seen >= 5 * minute);
            if (disconnected || now - room.active >= ttl) rooms.delete(code);
        }
        for (const [ip, client] of clients) {
            if (now >= client.until) clients.delete(ip);
        }
    }

    function limit(ip, route) {
        let client = clients.get(ip);
        const now = clock();
        if (!client || now >= client.until) {
            check(clients.size < 10000 || client, 429, "服务器繁忙");
            client = { until: now + minute, total: 0, create: 0, join: 0, write: 0 };
            clients.set(ip, client);
        }
        const allowed = ++client.total <= 1800 &&
            (route !== "/create-room" || ++client.create <= 10) &&
            (route !== "/join-room" || ++client.join <= 30) &&
            (!routes.has(route) || ++client.write <= 240);
        check(allowed, 429, "请求频繁，请稍后再试");
    }

    async function respond(req, res) {
        const url = new URL(req.url, "http://localhost");
        const route = url.pathname;
        const ip = proxy ? req.headers["x-real-ip"] : req.socket.remoteAddress;
        check(typeof ip === "string" && isIP(ip));
        limit(ip, route);
        const host = req.headers.host;
        const validHost = origin ? host === new URL(origin).host :
            /^(localhost|127\.0\.0\.1)(:\d+)?$/i.test(host);
        check(validHost, 403, "站点地址错误");
        check(!req.headers.origin || req.headers.origin === (origin || "http://" + host),
            403, "禁止跨域请求");
        check(!req.headers["content-length"] || Number(req.headers["content-length"]) <= 8192, 413, "请求过大");
        if (req.method === "GET") {
            check(!req.headers["transfer-encoding"] && !Number(req.headers["content-length"]));
            const file = assets.get(route);
            if (file) {
                res.setHeader("Content-Type", mime[path.extname(file)] || "application/octet-stream");
                res.setHeader("Cache-Control", "no-cache");
                await pipeline(fs.createReadStream(file), res);
                return;
            }
            if (route === "/health") return json(res, 200, { ok: true });
            check(route === "/room-state", 404, "接口不存在");
            return json(res, 200, handleGame(rooms, route, { code: url.searchParams.get("room") },
                req.headers.authorization, clock()));
        }
        check(req.method === "POST" && routes.has(route), 404, "接口不存在");
        const body = await readBody(req);
        json(res, 200, handleGame(rooms, route, body, req.headers.authorization, clock()));
    }

    const server = http.createServer({
        headersTimeout: 10000, requestTimeout: 15000, connectionsCheckingInterval: 5000,
        keepAliveTimeout: 5000, maxHeaderSize: 8192
    }, (req, res) => {
        res.setHeader("X-Content-Type-Options", "nosniff");
        res.setHeader("Referrer-Policy", "no-referrer");
        res.setHeader("Content-Security-Policy", "frame-ancestors 'none'; base-uri 'none'; object-src 'none'");
        respond(req, res).catch(error => {
            if (res.destroyed || res.headersSent) return res.destroy();
            if (!req.readableEnded) res.setHeader("Connection", "close");
            if (error instanceof RequestError) json(res, error.status, { error: error.message });
            else if (error.code === "ERR_INVALID_URL") json(res, 400, { error: "地址错误" });
            else {
                console.error("Request failed", error.code || error.name);
                json(res, 500, { error: "服务器内部错误" });
            }
        });
    });
    server.maxConnections = 1024;
    const timer = setInterval(cleanup, minute).unref();
    server.on("close", () => clearInterval(timer));
    return { server, cleanup };
}

module.exports = { createServer, publicFiles: [...new Set(assets.values())] };
if (require.main === module) {
    const port = Number(process.env.PORT || DEFAULT_PORT);
    if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error("PORT 无效");
    const { server } = createServer({ proxy: process.env.TRUST_PROXY === "1" });
    server.listen(port, "127.0.0.1", () => console.log("在线对战服务器已启动 http://127.0.0.1:" + port));
}
