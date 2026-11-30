// models.mjs - the models the app offers to download, pinned as in config/models.json (file, revision,
// size and SHA-256): a download is used only when its SHA-256 matches. tests/node/test_app_logic.mjs
// checks that every entry matches its pin there.
export const MODELS = [
  {
    id: 'qwen3-0.6b-q4_k_m',
    name: 'Qwen3-0.6B (Q4_K_M, 4-bit)',
    family: 'Qwen3-0.6B',
    quant: 'Q4_K_M · 4-bit',
    note: 'smallest download',
    licence: 'Apache-2.0',
    url: 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf',
    size: 396705472,
    sha256: 'ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a',
  },
  {
    id: 'qwen3-0.6b-q8_0',
    name: 'Qwen3-0.6B (Q8_0, 8-bit)',
    family: 'Qwen3-0.6B',
    quant: 'Q8_0 · 8-bit',
    note: 'closest to the original weights',
    licence: 'Apache-2.0',
    url: 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q8_0.gguf',
    size: 639447744,
    sha256: 'e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c',
  },
];
