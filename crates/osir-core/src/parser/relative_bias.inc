fn {name}<RX, RI, RC, RP, RD, RY>(
    x: slice<RX, shr, f32<ieee754>>,
    rows: slice<RI, shr, u32<wrap>>,
    c2p: slice<RC, shr, f32<ieee754>>,
    positions: slice<RP, shr, u32<wrap>>,
    scratch: slice<RD, shr, f32<ieee754>>,
    y: slice<RY, mut, f32<ieee754>>, sd: st<RD>, sy: st<RY>
) -> (sd': st<RD>, sy': st<RY>)
where disjoint(RX, RY), disjoint(RI, RY), disjoint(RC, RY),
      disjoint(RP, RY), disjoint(RD, RY), len(scratch) == len(y)
{{
    %nx = slice.len(x)
    %l = u64.div<wrap>(%nx, {stride}:u64<wrap>)
    %count = slice.len(rows)
    %lm1 = u64.sub<wrap>(%l, 1:u64<wrap>)
    (%acc, %s1, %s2) = theta_seq<RD, RY>(in = (scratch, sd), out = (y, sy), segment = (%l, %row), init = 0:u64<wrap>) |%e, %state, %unused| {{
        %start = u64.mul<wrap>(%row, %l)
        %j = u64.sub<wrap>(%e, %start)
        %head = u64.div<wrap>(%row, %count)
        %base = u64.mul<wrap>(%head, %count)
        %r = u64.sub<wrap>(%row, %base)
        %i = cast<u64<wrap>>(rows[%r])
        %end = u64.add<wrap>(%lm1, %i)
        %idx = u64.sub<wrap>(%end, %j)
        %b = cast<u64<wrap>>(positions[%idx])
        %valid = u64.lt(%b, {buckets}:u64<wrap>)
        %bucket = select(%valid, %b, 18446744073709551615:u64<wrap>)
        %cb = u64.mul<wrap>(%row, {buckets}:u64<wrap>)
        %ci = u64.add<trap>(%cb, %bucket)
        %hb = u64.mul<wrap>(%head, {buckets}:u64<wrap>)
        %p = u64.add<trap>(%hb, %bucket)
        %pb = u64.mul<wrap>(%p, %l)
        %pi = u64.add<wrap>(%pb, %j)
        %bias = f32.add<ieee754>(c2p[%ci], x[%pi])
        %result = f32.mul<ieee754>(%bias, {scale}:f32<ieee754>)
        yield (%result, %state)
    }}
    return (%s1, %s2)
}}
