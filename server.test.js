const test = require("node:test");
const assert = require("node:assert/strict");
const { createServer } = require("./server");
const { isLegalMove } = require("./rules");

async function setup(t, options = {}) {
    let now = 0;
    const { server, cleanup } = createServer({ origin: "", clock: () => now, ...options });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    t.after(() => {
        server.close();
        server.closeAllConnections();
    });
    const base = "http://127.0.0.1:" + server.address().port;
    async function request(path, body, player, status = 200, headers = {}) {
        const response = await fetch(base + path, {
            method: body === undefined ? "GET" : "POST",
            headers: {
                "Content-Type": "application/json",
                ...(player && { Authorization: "Bearer " + player.playerToken }),
                ...headers
            },
            body: typeof body === "string" ? body : JSON.stringify(body)
        });
        const result = await response.json();
        assert.equal(response.status, status, path + " " + (result.error || ""));
        return result;
    }
    return { base, request, advance(minutes) { now += minutes * 60000; cleanup(); } };
}

async function game(t, boardSize = 7) {
    const { request, advance } = await setup(t);
    const { code } = await request("/create-room", { boardSize });
    const a = await request("/join-room", { code });
    const b = await request("/join-room", { code });
    const post = (route, p, data = {}, status) =>
        request(route, { code, playerId: p.playerId, ...data }, p, status);
    const state = (p, status) => request("/room-state?room=" + code, undefined, p, status);
    await post("/choose-color", a, { color: 1 });
    await post("/choose-color", b, { color: 2 });
    return { a, b, post, state, advance };
}

test("only public state is shared and writes require matching membership", async t => {
    const { a, b, post, state } = await game(t);
    const snapshot = await state(a);
    assert.equal(snapshot.players.length, 2);
    for (const player of [a, b]) {
        assert.equal(JSON.stringify(snapshot).includes(player.playerToken), false);
    }
    await state(null, 403);
    await post("/move", b, { row: 0, col: 0 }, 409);
    await post("/move", a, { row: 0, col: 0 });
    await post("/leave-room", b, { playerId: a.playerId }, 403);
    assert.equal((await state(b)).moveHistory.length, 1);
    await post("/leave-room", b);
    await state(b, 403);
    assert.equal((await state(a)).phase, "waiting");
    await post("/leave-room", a);
    await state(a, 404);
});

test("undo, restart and resize require the other player", async t => {
    for (const path of ["/undo", "/restart", "/change-board-size"]) {
        const { a, b, post } = await game(t);
        await post("/move", a, { row: 0, col: 0 });
        await post(path, a, { action: "propose", boardSize: 9 });
        const approve = { action: "approve", boardSize: 9 };
        await post(path, a, approve, 403);
        const { state } = await post(path, b, approve);
        assert.equal(state.boardSize, path === "/change-board-size" ? 9 : 7);
        assert.equal(state.phase, path === "/undo" ? "playing" : "color_selection");
        assert.deepEqual(state.moveHistory, []);
    }
});

test("13x13 rooms accept the last row and column, undo and negotiated resizing", async t => {
    const { a, b, post, state } = await game(t, 13);
    await post("/move", a, { row: 13, col: 12 }, 400);
    await post("/move", a, { row: 12, col: 12 });
    await post("/move", b, { row: 11, col: 12 }, 400);
    await post("/move", b, { row: 11, col: 11 });
    await post("/undo", b, { action: "propose" });
    await post("/undo", a, { action: "approve" });
    const snapshot = await state(b);
    assert.equal(snapshot.board[12][12], 1);
    assert.equal(snapshot.board[11][11], 0);
    for (const boardSize of [9, 13]) {
        await post("/change-board-size", a, { action: "propose", boardSize });
        const { state } = await post("/change-board-size", b, { action: "approve", boardSize });
        assert.equal(state.boardSize, boardSize);
        assert.equal(state.board.flat().length, boardSize ** 2);
        assert.deepEqual(state.moveHistory, []);
    }
});

test("finish a game and vote for a rematch", async t => {
    const { a, b, post, state } = await game(t);
    let s = await state(a);
    while (!s.gameOver) {
        const cell = s.board.flat().findIndex((_, i) =>
            isLegalMove(s.board, Math.floor(i / 7), i % 7, s.currentPlayer));
        assert.ok(cell >= 0);
        s = (await post("/move", s.currentPlayer === 1 ? a : b,
            { row: Math.floor(cell / 7), col: cell % 7 })).state;
    }
    assert.ok((await post("/rematch", a)).state.gameOver);
    assert.equal((await post("/rematch", b)).state.phase, "color_selection");
});

test("public files include AI dependencies and exclude development files", async t => {
    const { base, request } = await setup(t);
    for (const path of ["/", "/rules.js", "/az_web/worker.mjs", "/mcts/chess-engine.js",
        "/alphazero/vendor/chess-engine.mjs", "/az_web/endgame.mjs", "/az_web/models/manifest.json"]) {
        const res = await fetch(base + path);
        assert.equal(res.status, 200);
        await res.text();
    }
    const model = require("./az_web/models/manifest.json").models[13];
    const weights = await fetch(base + "/az_web/models/" + model.path);
    assert.equal(weights.status, 200);
    assert.equal((await weights.arrayBuffer()).byteLength, model.bytes);
    for (const path of ["/server.js", "/README.md", "/az_web/check.mjs"]) {
        await request(path, undefined, null, 404);
    }
});

test("JSON bounds, origin, quota and waiting room expiry", async t => {
    const { request, advance } = await setup(t);
    await request("/create-room", "{", null, 400);
    await request("/create-room", " ".repeat(8193), null, 413);
    await request("/create-room", {}, null, 403, { Origin: "https://other.invalid" });
    await request("/join-room", { code: 1 }, null, 400);
    const { code } = await request("/create-room", {});
    for (let i = 0; i < 6; i++) await request("/create-room", {});
    await request("/create-room", {}, null, 429);
    advance(6);
    await request("/join-room", { code }, null, 404);
    await request("/create-room", {});
});

test("inactive games expire even when polled", async t => {
    const { a, state, advance } = await game(t);
    for (let i = 0; i < 14; i++) {
        advance(4);
        await state(a);
    }
    advance(4);
    await state(a, 404);
});

test("proxy mode requires a client address and separates quotas", async t => {
    const { request } = await setup(t, { proxy: true });
    await request("/create-room", {}, null, 400);
    const first = { "X-Real-IP": "192.0.2.1" };
    for (let i = 0; i < 10; i++) await request("/create-room", {}, null, 200, first);
    await request("/create-room", {}, null, 429, first);
    await request("/create-room", {}, null, 200, { "X-Real-IP": "192.0.2.2" });
    const direct = await setup(t);
    for (let i = 0; i < 10; i++) await direct.request("/create-room", {});
    await direct.request("/create-room", {}, null, 429, first);
});

test("configured site requires matching Host", async t => {
    const { request } = await setup(t, { origin: "https://chess.example.com" });
    await request("/create-room", {}, null, 403, { Origin: "https://chess.example.com" });
});
