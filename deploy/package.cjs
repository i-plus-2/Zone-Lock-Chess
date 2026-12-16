const { mkdirSync, readFileSync } = require("node:fs");
const { createHash } = require("node:crypto");
const { execFileSync } = require("node:child_process");
const path = require("node:path");
const { publicFiles } = require("../server.js");

const root = path.resolve(__dirname, "..");
const files = ["server.js", ...publicFiles.map(file => path.relative(root, file).split(path.sep).join("/"))];
const output = "deploy/dist/zone-lock-chess.tar.gz";
mkdirSync(path.join(root, "deploy/dist"), { recursive: true });
execFileSync("tar", ["-czf", output, ...files], { cwd: root });
const digest = createHash("sha256").update(readFileSync(path.join(root, output))).digest("hex");
console.log(digest, output);
