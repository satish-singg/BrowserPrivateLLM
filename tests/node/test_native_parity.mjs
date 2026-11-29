// The WebAssembly scalar build must give bit-identical matmul outputs to the native build on the
// same deterministic fixture (written by scripts/04_test_native.sh to build/native_parity.bin).
import fs from 'node:fs';
import { loadSingle, ensure, align, rng, check, finish, bitEqual, ROOT } from './common.mjs';

const PN = 1027, PK = 1024, nb = PK / 32;                       // mirrors tests/native/test_kernels.c
const file = new URL('build/native_parity.bin', ROOT);
if (!fs.existsSync(file)) { console.log('FAIL  build/native_parity.bin missing: run scripts/04_test_native.sh first'); process.exit(1); }
const native = new Float32Array(new Uint8Array(fs.readFileSync(file)).buffer);
check(native.length === PN, `native output has ${PN} rows`);

const { ex, mem } = loadSingle('q8_0_scalar');
const W = align(ex.__heap_base.value), RW = align(W + PN * nb * 34), XQ = align(RW + PN * ex.rows_stride_q8_0(PK)),
  XS = align(XQ + PK), OG = align(XS + nb * 4), OR = align(OG + PN * 4);
const v = ensure(mem, OR + PN * 4 + 65536);
const R = rng(0xB5297A4D);
for (let i = 0; i < PN * nb; i++) {
  const o = W + i * 34;
  v.dv.setUint16(o, 0x1000 + (R.next() % 0x1800), true);
  for (let j = 0; j < 32; j++) v.i8[o + 2 + j] = (R.next() % 255) - 127;
}
for (let k = 0; k < PK; k++) v.i8[XQ + k] = (R.next() % 255) - 127;
for (let b = 0; b < nb; b++) v.dv.setFloat32(XS + b * 4, ex.fp16_to_f32(0x2000 + (R.next() % 0x400)), true);

check(ex.repack_q8_0_rows(W, RW, PN, PK) === 0, 'wasm repack of the parity fixture');
ex.matmul_q8_0_gguf(W, XQ, XS, OG, PK, 0, PN);
ex.matmul_q8_0_rows(RW, XQ, XS, OR, PK, 0, PN);
check(bitEqual(new Float32Array(mem.buffer, OG, PN), native), 'wasm scalar (GGUF layout) bit-identical to native on all rows');
check(bitEqual(new Float32Array(mem.buffer, OR, PN), native), 'wasm scalar (Rows layout) bit-identical to native on all rows');
finish('test_native_parity');
