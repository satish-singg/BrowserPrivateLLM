// models.mjs - the models the app offers to download, pinned as in config/models.json (file, revision,
// size and SHA-256): a download is used only when its SHA-256 matches.
export const MODELS = [
  {
    id: 'qwen3-0.6b-q8_0',
    name: 'Qwen3-0.6B (Q8_0)',
    licence: 'Apache-2.0',
    url: 'https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q8_0.gguf',
    size: 639447744,
    sha256: 'e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c',
  },
];
