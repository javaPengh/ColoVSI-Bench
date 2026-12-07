// Verify generated dashboard grouping without opening a browser.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const path = require("node:path");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const page = execFileSync("python", ["-c", "from tools.update_eval_dashboard import render_dashboard_html; print(render_dashboard_html({'runs': []}))"], {cwd: root, encoding: "utf8", env: {...process.env, PYTHONIOENCODING: "utf-8"}});
let script = page.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
script = script.replace(/\s+initFilters\(\);\s+initDeleteDialog\(\);\s+render\(\);\s*$/, "");
const base = {model: "qwen3vl", data_version: "v1", answer_mode: "restricted", sampling: {strategy: "uniform", max_frames_num: 16}, timestamp: "2026-10-14T10:00:00", run_id: "old"};
const records = [base, {...base, timestamp: "2026-10-14T11:00:00", run_id: "new", role_prompt: false}, {...base, timestamp: "2026-10-14T12:00:00", run_id: "expert", role_prompt: true}];
const elements = new Map([
  ["dashboard-data", {textContent: JSON.stringify({runs: records})}],
  ...["search", "dataVersionFilter", "modelFilter", "samplingFilter", "rolePromptFilter"].map(id => [id, {value: ""}]),
]);
const context = vm.createContext({document: {getElementById: id => elements.get(id)}});
vm.runInContext(script, context);
assert.equal(vm.runInContext("latestPerSeries(runs).length", context), 2);
assert.equal(vm.runInContext("latestPerSeries(runs).find(r => rolePromptKey(r) === 'false').run_id", context), "new");
assert.equal(vm.runInContext("rolePromptKey({role_prompt: 'false'})", context), "false");
assert.equal(vm.runInContext("rolePromptKey({})", context), "false");
assert.ok(vm.runInContext("seriesLabel(runs[0])", context).includes("专家角色"));
assert.ok(vm.runInContext("seriesLabel(runs[1])", context).includes("无角色"));
assert.equal(vm.runInContext("answerModeColor(runs[0]) !== answerModeColor(runs[1])", context), true);
elements.get("rolePromptFilter").value = "true";
assert.equal(vm.runInContext("filteredRuns().length", context), 1);
assert.equal(vm.runInContext("filteredRuns()[0].run_id", context), "expert");
elements.get("rolePromptFilter").value = "false";
assert.equal(vm.runInContext("filteredRuns().length", context), 2);
assert.equal(vm.runInContext("chartUsesModelColors([runs[0], {...runs[1], model: 'internvl'}])", context), false);
console.log("PASS generated dashboard: separate role series, latest records, filters, labels and colors");
