fn @name_exp<>(x: f32<ieee754>) -> (y: f32<ieee754>)
{
  %xc0 = f32.max<ieee754>(x, -87.0:f32<ieee754>)
  %xc = f32.min<ieee754>(%xc0, 88.0:f32<ieee754>)
  %t = f32.mul<ieee754>(%xc, 1.4426950408889634:f32<ieee754>)
  %t5 = f32.add<ieee754>(%t, 0.5:f32<ieee754>)
  %nf = f32.floor<ieee754>(%t5)
  %r1 = f32.mul<ieee754>(%nf, 0.693359375:f32<ieee754>)
  %r2 = f32.sub<ieee754>(%xc, %r1)
  %r3 = f32.mul<ieee754>(%nf, -0.000212194440:f32<ieee754>)
  %r = f32.sub<ieee754>(%r2, %r3)
  %p0 = f32.mul<ieee754>(0.00019875691500:f32<ieee754>, %r)
  %p1 = f32.add<ieee754>(%p0, 0.0013981999507:f32<ieee754>)
  %p2 = f32.mul<ieee754>(%p1, %r)
  %p3 = f32.add<ieee754>(%p2, 0.0083334519073:f32<ieee754>)
  %p4 = f32.mul<ieee754>(%p3, %r)
  %p5 = f32.add<ieee754>(%p4, 0.041665795894:f32<ieee754>)
  %p6 = f32.mul<ieee754>(%p5, %r)
  %p7 = f32.add<ieee754>(%p6, 0.16666665459:f32<ieee754>)
  %p8 = f32.mul<ieee754>(%p7, %r)
  %p9 = f32.add<ieee754>(%p8, 0.50000001201:f32<ieee754>)
  %rr = f32.mul<ieee754>(%r, %r)
  %pa = f32.mul<ieee754>(%p9, %rr)
  %pb = f32.add<ieee754>(%pa, %r)
  %pc = f32.add<ieee754>(%pb, 1.0:f32<ieee754>)
  ; 2^n sin pasar por un entero con signo: %nf es entero en [-125, 127], así que
  ; %nf + 1,5·2^23 es exacto y sus bits son 0x4B400000 + n. Los mismos bits que el cast
  ; saturante de antes, sin sus comparaciones (unas seis instrucciones menos por vector).
  %mg = f32.add<ieee754>(%nf, 12582912.0:f32<ieee754>)
  %mb = f32.to_bits<wrap>(%mg)
  %nu = u32.sub<wrap>(%mb, 1262485377:u32<wrap>)
  %bits = u32.shl<wrap>(%nu, 23:u32<wrap>)
  %two = f32.from_bits<ieee754>(%bits)
  %y = f32.mul<ieee754>(%pc, %two)
  return (%y)
}
fn @name_positions<RA, RP, RO>(
  a: slice<RA, shr, f32<ieee754>>,
  p: slice<RP, shr, f32<ieee754>>,
  out: slice<RO, mut, f32<ieee754>>,
  l: u64<wrap>,
  s: f32<ieee754>,
  so: st<RO>
) -> (so': st<RO>)
where disjoint(RA, RO), disjoint(RP, RO)
{
  %s1 = par_for<RO>(out = (out, so)) |%e| {
    %row = u64.div<wrap>(%e, @b:u64<wrap>)
    %r = u64.and<wrap>(%e, @mask:u64<wrap>)
    %panel = u64.shr<wrap>(%r, 4:u64<wrap>)
    %lane = u64.and<wrap>(%r, 15:u64<wrap>)
    %h = u64.div<wrap>(%row, l)
    %hl = u64.mul<wrap>(%h, l)
    %i = u64.sub<wrap>(%row, %hl)
    %h64 = u64.mul<wrap>(%h, @d:u64<wrap>)
    %ab0 = u64.mul<wrap>(%i, @w:u64<wrap>)
    %ab = u64.add<wrap>(%ab0, %h64)
    %hp = u64.mul<wrap>(%h, @hd:u64<wrap>)
    %pp = u64.mul<wrap>(%panel, @panel:u64<wrap>)
    %pb0 = u64.add<wrap>(%hp, %pp)
    %pb = u64.add<wrap>(%pb0, %lane)
    %dot = fold<+, f32<reassoc(ulp=4)>>(0..@d:u64<wrap>, init = 0.0:f32<reassoc(ulp=4)>) |%d| {
      %ai = u64.add<wrap>(%ab, %d)
      %d16 = u64.shl<wrap>(%d, 4:u64<wrap>)
      %pi = u64.add<wrap>(%pb, %d16)
      %m = f32.mul<reassoc(ulp=4)>(a[%ai], p[%pi])
      yield %m
    }
    %dv = cast<f32<ieee754>>(%dot)
    %q = f32.div<ieee754>(%dv, s)
    yield %q
  }
  return (%s1)
}
fn @name_context<RQ, RK, RC, RP, RI, RV, RO>(
  q: slice<RQ, shr, f32<ieee754>>,
  ks: slice<RK, shr, f32<ieee754>>,
  c2p: slice<RC, shr, f32<ieee754>>,
  p2c: slice<RP, shr, f32<ieee754>>,
  idx: slice<RI, shr, u32<wrap>>,
  v: slice<RV, shr, f32<ieee754>>,
  ctx: slice<RO, mut, f32<ieee754>>,
  l: u64<wrap>,
  so: st<RO>,
  sw: st<world>
) -> (so': st<RO>, sw': st<world>)
where disjoint(RQ, RO), disjoint(RK, RO), disjoint(RC, RO), disjoint(RP, RO), disjoint(RI, RO), disjoint(RV, RO)
{
  %lm1 = u64.sub<wrap>(l, 1:u64<wrap>)
  %rows = u64.mul<wrap>(l, @h:u64<wrap>)
  %n = u64.mul<wrap>(%rows, l)
  (%s, %ss0) = region.alloc<RS>(%n, f32<ieee754>)
  %ss1 = par_for<RS>(out = (%s, %ss0)) |%e| {
    %row = u64.div<wrap>(%e, l)
    %rl = u64.mul<wrap>(%row, l)
    %j = u64.sub<wrap>(%e, %rl)
    %h = u64.div<wrap>(%row, l)
    %hl = u64.mul<wrap>(%h, l)
    %i = u64.sub<wrap>(%row, %hl)
    %h64 = u64.mul<wrap>(%h, @d:u64<wrap>)
    %qb0 = u64.mul<wrap>(%i, @w:u64<wrap>)
    %qb = u64.add<wrap>(%qb0, %h64)
    %kb0 = u64.mul<wrap>(%j, @w:u64<wrap>)
    %kb = u64.add<wrap>(%kb0, %h64)
    %dot = fold<+, f32<reassoc(ulp=4)>>(0..@d:u64<wrap>, init = 0.0:f32<reassoc(ulp=4)>) |%d| {
      %qi = u64.add<wrap>(%qb, %d)
      %ki = u64.add<wrap>(%kb, %d)
      %pm = f32.mul<reassoc(ulp=4)>(q[%qi], ks[%ki])
      yield %pm
    }
    %dv = cast<f32<ieee754>>(%dot)
    %ilm = u64.add<wrap>(%i, %lm1)
    %di = u64.sub<wrap>(%ilm, %j)
    %r0 = cast<u64<wrap>>(idx[%di])
    %r = u64.and<wrap>(%r0, @mask:u64<wrap>)
    %cr0 = u64.mul<wrap>(%row, @b:u64<wrap>)
    %cr = u64.add<wrap>(%cr0, %r)
    %hj = u64.add<wrap>(%hl, %j)
    %pr0 = u64.mul<wrap>(%hj, @b:u64<wrap>)
    %pr = u64.add<wrap>(%pr0, %r)
    %rel = f32.add<ieee754>(c2p[%cr], p2c[%pr])
    %val = f32.add<ieee754>(%dv, %rel)
    yield %val
  }
  (%sf, %sf0) = region.freeze<RS -> RSF>(%s, %ss1)
  (%m, %sm0) = region.alloc<RM>(%rows, f32<ieee754>)
  %sm1 = par_for<RM>(out = (%m, %sm0)) |%r| {
    %b = u64.mul<wrap>(%r, l)
    %mx = fold<max, f32<reassoc(ulp=4)>>(0..l, init = -100000000000000000000000000000000000000.0:f32<reassoc(ulp=4)>) |%j| {
      %k = u64.add<wrap>(%b, %j)
      %x = cast<f32<reassoc(ulp=4)>>(%sf[%k])
      yield %x
    }
    %mv = cast<f32<ieee754>>(%mx)
    yield %mv
  }
  (%mf, %mf0) = region.freeze<RM -> RMF>(%m, %sm1)
  %ns = slice.len(%sf)
  (%e, %se0) = region.alloc<RE>(%ns, f32<ieee754>)
  (%acc, %sf1, %se1) = theta_seq<RSF, RE>(in = (%sf, %sf0), out = (%e, %se0), segment = (l, %r), init = %mf[%r]) |%k, %mr, %x| {
    %dx = f32.sub<ieee754>(%x, %mr)
    %y = call @name_exp<>(%dx)
    yield (%y, %mr)
  }
  (%ef, %ef0) = region.freeze<RE -> REF>(%e, %se1)
  (%d, %sd0) = region.alloc<RD>(%rows, f32<ieee754>)
  %sd1 = par_for<RD>(out = (%d, %sd0)) |%r| {
    %b = u64.mul<wrap>(%r, l)
    %sum = fold<+, f32<reassoc(ulp=4)>>(0..l, init = 0.0:f32<reassoc(ulp=4)>) |%j| {
      %k = u64.add<wrap>(%b, %j)
      %x = cast<f32<reassoc(ulp=4)>>(%ef[%k])
      yield %x
    }
    %sv = cast<f32<ieee754>>(%sum)
    yield %sv
  }
  (%df, %df0) = region.freeze<RD -> RDF>(%d, %sd1)
  %so1 = par_for<RO>(out = (ctx, so)) |%x| {
    %i = u64.div<wrap>(%x, @w:u64<wrap>)
    %ib = u64.mul<wrap>(%i, @w:u64<wrap>)
    %c = u64.sub<wrap>(%x, %ib)
    %h = u64.div<wrap>(%c, @d:u64<wrap>)
    %hl = u64.mul<wrap>(%h, l)
    %row = u64.add<wrap>(%hl, %i)
    %eb = u64.mul<wrap>(%row, l)
    %dot = fold<+, f32<reassoc(ulp=4)>>(0..l, init = 0.0:f32<reassoc(ulp=4)>) |%j| {
      %ei = u64.add<wrap>(%eb, %j)
      %vj = u64.mul<wrap>(%j, @w:u64<wrap>)
      %vi = u64.add<wrap>(%vj, %c)
      %pm = f32.mul<reassoc(ulp=4)>(%ef[%ei], v[%vi])
      yield %pm
    }
    %dv = cast<f32<ieee754>>(%dot)
    %qv = f32.div<ieee754>(%dv, %df[%row])
    yield %qv
  }
  %w1 = region.escape(RSF -> world, %sf1, sw)
  %w2 = region.escape(RMF -> world, %mf0, %w1)
  %w3 = region.escape(REF -> world, %ef0, %w2)
  %w4 = region.escape(RDF -> world, %df0, %w3)
  return (%so1, %w4)
}
fn @name<RQ,RK,RP,RT,RI,RV,RY>(
  q: slice<RQ, shr, f32<ieee754>>, k: slice<RK, shr, f32<ieee754>>,
  pk: slice<RP, shr, f32<ieee754>>, pq: slice<RT, shr, f32<ieee754>>,
  idx: slice<RI, shr, u32<wrap>>, v: slice<RV, shr, f32<ieee754>>,
  y: slice<RY, mut, f32<ieee754>>, scale: f32<ieee754>, sy: st<RY>, sw: st<world>
) -> (sy': st<RY>, sw': st<world>)
where disjoint(RQ,RY), disjoint(RK,RY), disjoint(RP,RY), disjoint(RT,RY), disjoint(RI,RY), disjoint(RV,RY)
{
  %len = slice.len(q)
  %l = u64.div<wrap>(%len, @w:u64<wrap>)
  %size = u64.mul<trap>(%l, @hb:u64<wrap>)
  (%scaled, %sk) = region.alloc<KS>(%len, f32<ieee754>)
  %sk1 = par_for<KS>(out = (%scaled, %sk)) |%i| {
    %d = f32.div<ieee754>(k[%i], scale)
    yield %d
  }
  (%ks, %sks) = region.freeze<KS -> KF>(%scaled, %sk1)
  (%c, %sc) = region.alloc<C>(%size, f32<ieee754>)
  %sc1 = call @name_positions<RQ,RP,C>(q, pk, %c, %l, scale, %sc)
  (%cf, %scf) = region.freeze<C -> CF>(%c, %sc1)
  (%p, %sp) = region.alloc<P>(%size, f32<ieee754>)
  %sp1 = call @name_positions<RK,RT,P>(k, pq, %p, %l, scale, %sp)
  (%pf, %spf) = region.freeze<P -> PF>(%p, %sp1)
  (%s, %w) = call @name_context<RQ,KF,CF,PF,RI,RV,RY>(q, %ks, %cf, %pf, idx, v, y, %l, sy, sw)
  %w1 = region.escape(KF -> world, %sks, %w)
  %w2 = region.escape(CF -> world, %scf, %w1)
  %w3 = region.escape(PF -> world, %spf, %w2)
  return (%s, %w3)
}
