import * as ort from "./runtime/ort.wasm.min.mjs";

// Static hosts can run this Worker without cross-origin isolation headers.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;

export function encode(env) {
    const cells = env.cellCount;
    const blackToMove = env.currentPlayer === 1;
    const empty = env.boardMask & ~(env.black | env.white);
    const planes = [
        blackToMove ? env.black : env.white,
        blackToMove ? env.white : env.black,
        (blackToMove ? env.adjWhite : env.adjBlack) & empty,
        (blackToMove ? env.adjBlack : env.adjWhite) & empty,
        env.legalMask(),
        blackToMove ? env.boardMask : 0n,
    ];
    const input = new Float32Array(planes.length * cells);
    planes.forEach((mask, channel) => {
        for (let action = 0; action < cells; action++, mask >>= 1n) {
            input[channel * cells + action] = Number(mask & 1n);
        }
    });
    return input;
}

export async function createEvaluator(model) {
    const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    return async env => {
        const input = new ort.Tensor("float32", encode(env), [1, 6, env.size, env.size]);
        const { policy, value } = await session.run({ board: input });
        return { policy: policy.data, value: value.data[0] };
    };
}
