; Nonpositive argument, same polynomial and order as the reference.
define internal <4 x float> @osir.tile.exp(<4 x float> %arg) alwaysinline {
  %x = call <4 x float> @llvm.maximum.v4f32(<4 x float> %arg, <4 x float> splat (float -8.700000e+01))
  %t = fmul <4 x float> %x, splat (float $LOG)
  %t5 = fadd <4 x float> %t, splat (float 5.000000e-01)
  %n = call <4 x float> @llvm.floor.v4f32(<4 x float> %t5)
  %a = fmul <4 x float> %n, splat (float $HI)
  %b = fmul <4 x float> %n, splat (float $LO)
  %r1 = fsub <4 x float> %x, %a
  %r = fsub <4 x float> %r1, %b
  %p0 = fmul <4 x float> %r, splat (float $C0)
  %p1 = fadd <4 x float> %p0, splat (float $C1)
  %p2 = fmul <4 x float> %p1, %r
  %p3 = fadd <4 x float> %p2, splat (float $C2)
  %p4 = fmul <4 x float> %p3, %r
  %p5 = fadd <4 x float> %p4, splat (float $C3)
  %p6 = fmul <4 x float> %p5, %r
  %p7 = fadd <4 x float> %p6, splat (float $C4)
  %p8 = fmul <4 x float> %p7, %r
  %p9 = fadd <4 x float> %p8, splat (float $C5)
  %rr = fmul <4 x float> %r, %r
  %pa = fmul <4 x float> %p9, %rr
  %pb = fadd <4 x float> %pa, %r
  %pc = fadd <4 x float> %pb, splat (float 1.000000e+00)
  %i = fptosi <4 x float> %n to <4 x i32>
  %ii = add <4 x i32> %i, splat (i32 127)
  %bits = shl <4 x i32> %ii, splat (i32 23)
  %scale = bitcast <4 x i32> %bits to <4 x float>
  %e = fmul <4 x float> %pc, %scale
  ret <4 x float> %e
}
