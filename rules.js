(function () {
    const BOARD_SIZES = Object.freeze([7, 9, 11, 13]);
    const DEFAULT_BOARD_SIZE = 9;
    const THRESHOLD = 2;
    const DIRECTIONS = [[-1, 0], [1, 0], [0, -1], [0, 1]];

    function isLegalMove(board, row, col, player) {
        return board[row]?.[col] === 0 && DIRECTIONS.every(([dr, dc]) =>
            board[row + dr]?.[col + dc] !== 3 - player);
    }

    function replayMoves(size, moves) {
        if (!BOARD_SIZES.includes(size) || moves.length > size * size) throw new Error("Invalid game record");
        const board = Array.from({ length: size }, () => Array(size).fill(0));
        let currentPlayer = 1;
        let winner = null;

        for (const { row, col, player } of moves) {
            if (winner !== null || player !== currentPlayer || !Number.isInteger(row) || !Number.isInteger(col)
                || !isLegalMove(board, row, col, player)) throw new Error("Illegal move in game record");
            board[row][col] = player;
            currentPlayer = 3 - player;
            if (hasLegalMove(board, 1) && hasLegalMove(board, 2)) continue;

            // 终局只可能有一方仍可落子，补上己方棋子不会封住己方的其它合法点。
            let difference = 0;
            for (let r = 0; r < size; r++) {
                for (let c = 0; c < size; c++) {
                    if (isLegalMove(board, r, c, 1)) board[r][c] = 1;
                    else if (isLegalMove(board, r, c, 2)) board[r][c] = 2;
                    if (board[r][c] === 1) difference++;
                    if (board[r][c] === 2) difference--;
                }
            }
            winner = difference > THRESHOLD ? 1 : difference < THRESHOLD ? 2 : 0;
        }

        return { board, currentPlayer, winner, gameOver: winner !== null };
    }

    function hasLegalMove(board, player) {
        return board.some((row, r) => row.some((_, c) => isLegalMove(board, r, c, player)));
    }

    const rules = { BOARD_SIZES, DEFAULT_BOARD_SIZE, THRESHOLD, isLegalMove, replayMoves };
    if (typeof module === "object" && module.exports) module.exports = rules;
    else globalThis.ZoneLockRules = rules;
})();
