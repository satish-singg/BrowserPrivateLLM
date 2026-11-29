// Exhaustive fp16 -> f32 check: all 65,536 encodings, every build, against an independent reference.
import { loadSingle, f16ToF32, check, finish, RELAXED_SUPPORTED } from './common.mjs';

const builds = ['q8_0_scalar', 'q8_0_simd', ...(RELAXED_SUPPORTED ? ['q8_0_relaxed'] : [])];
for (const name of builds) {
  const { ex } = loadSingle(name);
  let bad = 0, firstBad = null;
  const tally = { zero: 0, subnormal: 0, normal: 0, inf: 0, nan: 0 };
  for (let h = 0; h < 65536; h++) {
    const e = (h >>> 10) & 0x1f, m = h & 0x3ff;
    const kind = e === 0x1f ? (m ? 'nan' : 'inf') : e === 0 ? (m ? 'subnormal' : 'zero') : 'normal';
    const want = Math.fround(f16ToF32(h)), got = ex.fp16_to_f32(h);
    const ok = kind === 'nan' ? Number.isNaN(got) : Object.is(got, want);   // Object.is keeps the sign of zero
    if (!ok) { bad++; firstBad ??= { h: h.toString(16), want, got }; } else tally[kind]++;
  }
  check(bad === 0, `${name}: fp16_to_f32 exact on all 65,536 encodings ` +
    `(${tally.zero} zeros, ${tally.subnormal} subnormals, ${tally.normal} normals, ${tally.inf} infinities, ${tally.nan} NaNs)` +
    (bad ? ` - ${bad} wrong, first 0x${firstBad.h}: want ${firstBad.want}, got ${firstBad.got}` : ''));
}
finish('test_fp16');
