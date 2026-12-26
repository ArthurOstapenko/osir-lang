fn {name}<RX,RW,RY>(x: slice<RX, shr, i8<wrap>>, w: slice<RW, shr, i8<wrap>>,
                    y: slice<RY, mut, i32<wrap>>, sy: st<RY>) -> (sy': st<RY>)
where disjoint(RX, RY), disjoint(RW, RY) {{
    %s = par_for<RY>(out = (y, sy)) |%e| {{
        %t = u64.div<wrap>(%e, {n}:u64<wrap>)
        %tb = u64.mul<wrap>(%t, {n}:u64<wrap>)
        %o = u64.sub<wrap>(%e, %tb)
        %xb = u64.mul<wrap>(%t, {k}:u64<wrap>)
        %wb = u64.mul<wrap>(%o, {k}:u64<wrap>)
        %dot = fold<+, i32<wrap>>(0..{k}:u64<wrap>, init = 0:i32<wrap>) |%j| {{
            %xi = u64.add<wrap>(%xb, %j)
            %wi = u64.add<wrap>(%wb, %j)
            %xa = cast<i32<wrap>>(x[%xi])
            %wa = cast<i32<wrap>>(w[%wi])
            %p = i32.mul<wrap>(%xa, %wa)
            yield %p
        }}
        yield %dot
    }}
    return (%s)
}}
